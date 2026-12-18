use super::{arithmetic, emit_node, glu_scalar, int64_vector};
use crate::{Attribute, DataType, Graph, Node, RUNTIME_DOMAIN, ValueId};

pub const UPSCALE: &str = "Upscale";
pub const PAD: &str = "Pad";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Nearest,
    Bilinear,
    Bicubic,
}

pub struct Upscale {
    pub mode: Mode,
    pub align_corners: bool,
    pub antialias: bool,
    pub dims: Vec<usize>,
}

impl Upscale {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        let sizes = node
            .attr("sizes")
            .and_then(Attribute::as_ints)
            .ok_or("Upscale requires integer sizes in ONNX axis order")?;
        let dims = sizes
            .iter()
            .map(|&n| usize::try_from(n).map_err(|_| "Upscale sizes must be positive"))
            .collect::<Result<_, _>>()?;
        let dims = arithmetic::validate_shape(dims, "Upscale output")?;
        let mode = match node.attr("mode").and_then(Attribute::as_str) {
            Some("nearest") => Mode::Nearest,
            Some("bilinear") => Mode::Bilinear,
            Some("bicubic") => Mode::Bicubic,
            _ => return Err("Upscale mode must be nearest, bilinear or bicubic".into()),
        };
        if node.attributes.keys().any(|name| {
            !matches!(
                name.as_str(),
                "sizes" | "mode" | "align_corners" | "antialias"
            )
        }) {
            return Err("Upscale accepts only sizes, mode, align_corners and antialias".into());
        }
        let align_corners = flag(node, "align_corners")?;
        let antialias = flag(node, "antialias")?;
        if antialias && mode != Mode::Bilinear {
            return Err("Upscale antialias=1 requires bilinear mode".into());
        }
        Ok(Self {
            mode,
            dims,
            align_corners,
            antialias,
        })
    }

    pub fn output_shape(&self, dtype: DataType, input: &[usize]) -> Result<&[usize], String> {
        if dtype != DataType::Float32 || self.dims.len() != input.len() {
            return Err(
                "Upscale requires FLOAT X and one positive output size per input axis".into(),
            );
        }
        arithmetic::validate_shape(input.to_vec(), "Upscale input")?;
        Ok(&self.dims)
    }

    pub fn scale(&self, axis: usize, input: usize) -> f32 {
        let output = self.dims[axis];
        if self.align_corners && axis + 2 >= self.dims.len() && input > 1 && output > 1 {
            (output - 1) as f32 / (input - 1) as f32
        } else {
            output as f32 / input as f32
        }
    }
}

fn flag(node: &Node, name: &str) -> Result<bool, String> {
    match node.attr(name).map(Attribute::as_int) {
        None | Some(Some(0)) => Ok(false),
        Some(Some(1)) => Ok(true),
        _ => Err(format!("{} {name} must be integer 0 or 1", node.op_type)),
    }
}

fn gather_axes(
    graph: &mut Graph,
    node: &Node,
    input: ValueId,
    output: ValueId,
    dims: &[usize],
    axes: &[usize],
    index: impl Fn(usize, usize) -> i64,
) -> Result<Node, String> {
    let mut data = input;
    for (step, &axis) in axes.iter().enumerate() {
        let mut positions = Vec::new();
        positions.try_reserve_exact(dims[axis]).map_err(|_| {
            format!(
                "cannot allocate {} indices for axis {axis}; reduce the output size",
                node.op_type
            )
        })?;
        positions.extend((0..dims[axis]).map(|i| index(axis, i)));
        let ids = int64_vector(graph, &positions);
        let inputs = vec![Some(data), Some(ids)];
        let axis = Attribute::Int(axis as i64);
        if step + 1 == axes.len() {
            let mut lowered = Node::new(node.id, "Gather", inputs, vec![output]);
            lowered.attributes.insert("axis".into(), axis);
            lowered.version = Some(13);
            lowered.name.clone_from(&node.name);
            return Ok(lowered);
        }
        data = emit_node(
            graph,
            "Gather",
            13,
            inputs,
            DataType::Float32,
            [("axis", axis)],
        );
    }
    Err(format!("{} requires an input axis to gather", node.op_type))
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x)], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!(
            "provide {} one input X and one output",
            node.op_type
        ));
    };
    let input = arithmetic::shape(graph, *x, "geometry input")?;
    let dtype = graph.value(*x).dtype();
    if node.op_type == UPSCALE {
        let spec = Upscale::from_node(node)?;
        let dims = spec.output_shape(dtype, &input)?;
        arithmetic::validate_output(graph, *y, UPSCALE, dtype, dims)?;
        if spec.mode != Mode::Nearest {
            let mut lowered = node.clone();
            lowered.domain = RUNTIME_DOMAIN.into();
            lowered.version = Some(1);
            return Ok(lowered);
        }
        let mut axes: Vec<_> = (0..input.len())
            .filter(|&axis| dims[axis] != input[axis])
            .collect();
        if axes.is_empty() {
            axes.push(input.len() - 1);
        }
        return gather_axes(graph, node, *x, *y, dims, &axes, |axis, i| {
            ((i as f32 / spec.scale(axis, input[axis])) as usize).min(input[axis] - 1) as i64
        });
    }

    if dtype != DataType::Float32
        || node
            .attributes
            .keys()
            .any(|name| name != "pads" && name != "circular")
    {
        return Err("Pad requires FLOAT X, integer pads, and optional circular flag".into());
    }
    let circular = flag(node, "circular")?;
    let pads = node
        .attr("pads")
        .and_then(Attribute::as_ints)
        .filter(|p| p.len() == 2 * input.len() && p.iter().all(|&n| i32::try_from(n).is_ok()))
        .ok_or("Pad requires INT32 pads [begin for each axis, end for each axis]")?;
    let (begin, end) = pads.split_at(input.len());
    let dims = input
        .iter()
        .zip(begin.iter().zip(end))
        .map(|(&n, (&l, &r))| {
            usize::try_from(n as i64 + l + r)
                .map_err(|_| "Pad output sizes must remain positive after cropping")
        })
        .collect::<Result<_, _>>()?;
    let dims = arithmetic::validate_shape(dims, "Pad output")?;
    arithmetic::validate_output(graph, *y, PAD, dtype, &dims)?;
    if circular {
        let mut axes: Vec<_> = (0..input.len())
            .filter(|&axis| begin[axis] != 0 || end[axis] != 0)
            .collect();
        if axes.is_empty() {
            axes.push(input.len() - 1);
        }
        return gather_axes(graph, node, *x, *y, &dims, &axes, |axis, i| {
            (i as i64 - begin[axis]).rem_euclid(input[axis] as i64)
        });
    }

    let cropped_empty = input
        .iter()
        .zip(begin.iter().zip(end))
        .any(|(&n, (&l, &r))| n as i64 + l.min(0) + r.min(0) <= 0);
    let mut lowered = if cropped_empty {
        let zero = glu_scalar(graph, 0.0);
        let shape = int64_vector(graph, &dims.iter().map(|&n| n as i64).collect::<Vec<_>>());
        Node::new(node.id, "Expand", vec![Some(zero), Some(shape)], vec![*y])
    } else {
        let pads = int64_vector(graph, pads);
        Node::new(node.id, "Pad", vec![Some(*x), Some(pads)], vec![*y])
    };
    lowered.version = Some(13);
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}

pub fn cubic_weights(x: f32) -> [f32; 4] {
    let a = -0.75;
    let inner = |x| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let outer = |x| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    [outer(x + 1.0), inner(x), inner(1.0 - x), outer(2.0 - x)]
}
