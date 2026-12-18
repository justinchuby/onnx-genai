use std::sync::{Arc, Mutex};

use nxrt_ep_api::tensor::host_permutation::{Serial, copy_permuted};
use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, Node,
    space_depth::{Direction, Order, SpaceDepth},
};

use super::{Backend, DeviceGraph, diagnostic, region::builder, word_buffer::with_word_buffers};

pub(super) struct FlatTranspose {
    input: Vec<usize>,
    output: Vec<usize>,
    extents: Vec<i32>,
    steps: Vec<i32>,
    elements: i32,
    host_perm: Option<Vec<usize>>,
}

impl FlatTranspose {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "Transpose"
            || opset == 0
            || node.attributes.keys().any(|name| name != "perm")
            || !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let [input] = shapes else { return None };
        let rank = input.len();
        let perm = match node.attr("perm") {
            Some(value) => value
                .as_ints()?
                .iter()
                .map(|&axis| usize::try_from(axis).ok())
                .collect::<Option<Vec<_>>>()?,
            None => (0..rank).rev().collect(),
        };
        if perm.len() != rank {
            return None;
        }
        let output = perm
            .iter()
            .map(|&axis| input.get(axis).copied())
            .collect::<Option<Vec<_>>>()?;
        let mut spec = Self::permutation(input, output, input, &perm)?;
        spec.host_perm = Some(perm);
        Some(spec)
    }

    pub(super) fn space_depth(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let [shape] = shapes else { return None };
        let &[n, c, h, w] = shape.as_slice() else {
            return None;
        };
        if !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "blocksize" | "mode"))
        {
            return None;
        }
        let spec = SpaceDepth::parse(node, opset).ok()?;
        let block = usize::try_from(spec.blocksize()).ok()?;
        let output = spec.output_shape(shape).ok()?;
        let (expanded, perm) = match (spec.direction, spec.order) {
            (Direction::SpaceToDepth, Order::Dcr) => (
                [n, c, output[2], block, output[3], block],
                [0, 3, 5, 1, 2, 4],
            ),
            (Direction::SpaceToDepth, Order::Crd) => (
                [n, c, output[2], block, output[3], block],
                [0, 1, 3, 5, 2, 4],
            ),
            (Direction::DepthToSpace, Order::Dcr) => {
                ([n, block, block, output[1], h, w], [0, 3, 4, 1, 5, 2])
            }
            (Direction::DepthToSpace, Order::Crd) => {
                ([n, output[1], block, block, h, w], [0, 1, 4, 2, 5, 3])
            }
        };
        Self::permutation(shape, output.to_vec(), &expanded, &perm)
    }

    fn permutation(
        input: &[usize],
        output: Vec<usize>,
        expanded: &[usize],
        perm: &[usize],
    ) -> Option<Self> {
        let mut seen = vec![false; expanded.len()];
        for &axis in perm {
            if std::mem::replace(seen.get_mut(axis)?, true) {
                return None;
            }
        }
        if expanded.contains(&0) {
            return Some(Self {
                input: input.to_vec(),
                output,
                extents: Vec::new(),
                steps: Vec::new(),
                elements: 0,
                host_perm: None,
            });
        }
        let expanded = super::checked_dims(expanded)?;
        let rank = expanded.len();
        let mut input_steps = vec![1; rank];
        for axis in (1..rank).rev() {
            input_steps[axis - 1] = input_steps[axis] * expanded[axis];
        }
        let elements = expanded.first().map_or(1, |extent| input_steps[0] * extent);
        let mut extents = Vec::new();
        let mut steps = Vec::new();
        for &axis in perm {
            let extent = *expanded.get(axis)?;
            if extent > 1 {
                extents.push(extent);
                steps.push(input_steps[axis]);
            }
        }
        Some(Self {
            input: input.to_vec(),
            output,
            extents,
            steps,
            elements,
            host_perm: None,
        })
    }

    fn storage_bytes(&self, dtype: DataType) -> Option<usize> {
        if matches!(dtype, DataType::Complex64 | DataType::Complex128) {
            return None;
        }
        let width = SpaceDepth::element_bytes(dtype).ok()?;
        let bytes = (self.elements as usize).checked_mul(width)?;
        (bytes.div_ceil(4) <= (i32::MAX - 3) as usize).then_some(bytes)
    }

    pub(super) fn admits(&self, dtypes: &[DataType]) -> bool {
        let [dtype] = dtypes else { return false };
        self.storage_bytes(*dtype).is_some()
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(WordPermutation {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }

    fn compile_handle(
        &self,
        backend: &Backend,
        width: i32,
    ) -> Result<crate::drift::HostExecutable> {
        use std::fmt::Write;

        let invalid =
            |detail: &str| EpError::KernelFailed(format!("ML Drift word permutation: {detail}"));
        if self.extents.len() != self.steps.len()
            || self.extents.len() > 30
            || !matches!(width, 1 | 2 | 4 | 8)
        {
            return Err(invalid(
                "expected at most 30 axes and an element width of 1, 2, 4 or 8 bytes",
            ));
        }
        let mut layout: Vec<_> = self
            .steps
            .iter()
            .copied()
            .zip(self.extents.iter().copied())
            .collect();
        layout.sort_unstable();
        let mut span = 1i64;
        for (step, extent) in layout {
            if i64::from(step) != span
                || extent <= 1
                || span * i64::from(extent) > i64::from(self.elements)
            {
                return Err(invalid("axes must describe a dense permutation"));
            }
            span *= i64::from(extent);
        }
        if span != i64::from(self.elements) {
            return Err(invalid("axes disagree with the element count"));
        }
        let words = (self.elements as usize * width as usize).div_ceil(4);
        let grid = builder::word_grid(words);
        let [x, y, _] = grid;
        let mut shader = PERMUTATION_HEAD.to_owned();
        for (axis, (&extent, &step)) in self.extents.iter().zip(&self.steps).enumerate().rev() {
            let _ = writeln!(
                shader,
                "      source_index += (remaining % {extent}) * {step};"
            );
            if axis != 0 {
                let _ = writeln!(shader, "      remaining /= {extent};");
            }
        }
        shader.push_str(if width < 4 {
            PERMUTATION_PACKED
        } else {
            PERMUTATION_WIDE
        });
        shader.push_str(PERMUTATION_END);
        let shader = shader
            .replace("GRID_X", &x.to_string())
            .replace("GRID_Y", &y.to_string())
            .replace("ELEMENT_COUNT", &self.elements.to_string())
            .replace("WORDS_PER_ELEMENT", &(width / 4).max(1).to_string())
            .replace("PARTS", &(4 / width).max(1).to_string())
            .replace("ELEMENT_BITS", &(8 * width).to_string());
        let shape = [1, 1, 1, words as i32];
        builder::word_shader_grid(
            &backend.builder_api,
            [(c"src", shape)],
            shape,
            Some(grid),
            &shader,
        )
    }
}

struct WordPermutation {
    spec: FlatTranspose,
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for WordPermutation {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift word permutation requires one input and output".into(),
            ));
        };
        let bytes = self.spec.storage_bytes(input.dtype).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift word permutation cannot move {:?} with shape {:?}",
                input.dtype, input.shape
            ))
        })?;
        if input.is_absent()
            || output.is_absent()
            || input.shape != self.spec.input
            || output.shape != self.spec.output
            || output.dtype != input.dtype
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift word permutation needs dense host-accessible tensors of one dtype and shapes {:?} to {:?}",
                self.spec.input, self.spec.output
            )));
        }
        input.validate()?;
        output.validate()?;
        if bytes == 0 {
            return Ok(());
        }
        if bytes <= super::MAX_HOST_LAYOUT_BYTES
            && let Some(perm) = &self.spec.host_perm
        {
            // SAFETY: The kernel caller supplies live backing for both
            // Host views, with readable input and writable output.
            return unsafe { copy_permuted(input, output, perm, &Serial) };
        }
        let width = input.dtype.byte_size() as i32;
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift word permutation graph cache was poisoned".into())
        })?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == width => graph,
            _ => {
                &cache
                    .insert((
                        width,
                        DeviceGraph {
                            handle: self.spec.compile_handle(&self.backend, width)?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut error = [0; 1024];
        // SAFETY: validated shapes and widths give disjoint dense input/output buffers
        // spanning the same logical byte count. The backend run is synchronous.
        unsafe {
            let source = std::slice::from_raw_parts(input.data_ptr::<u8>(), bytes);
            with_word_buffers(source, output.data_ptr_mut::<u8>(), bytes, |src, dst| {
                let status = graph.handle.run(&[src.cast()], &[dst.cast()], &mut error);
                if status == 0 {
                    Ok(())
                } else {
                    Err(diagnostic(
                        "execute GPU word permutation permutation",
                        &error,
                    ))
                }
            })
        }
    }
}

const PERMUTATION_HEAD: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= GRID_X || gy >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;
  int4 words = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = 4 * slice + lane;
    if (word >= args.output.Channels()) continue;
    uint bits = 0u;
    for (int part = 0; part < PARTS; ++part) {
      int remaining = word / WORDS_PER_ELEMENT * PARTS + part;
      if (remaining >= ELEMENT_COUNT) continue;
      int source_index = 0;
"#;

const PERMUTATION_PACKED: &str = r#"
      int source_word = source_index / PARTS;
      int source_bits = args.src.Read(0, 0, source_word / 4)[source_word % 4];
      uint width = ucl::Convert<uint>(ELEMENT_BITS);
      uint shift = ucl::Convert<uint>(source_index % PARTS) * width;
      uint mask = (1u << width) - 1u;
      uint value = (ucl::Reinterpret<int, uint>(source_bits) >> shift) & mask;
      bits |= value << (ucl::Convert<uint>(part) * width);
"#;

const PERMUTATION_WIDE: &str = r#"
      int source_word = source_index * WORDS_PER_ELEMENT + word % WORDS_PER_ELEMENT;
      int source_bits = args.src.Read(0, 0, source_word / 4)[source_word % 4];
      bits = ucl::Reinterpret<int, uint>(source_bits);
"#;

const PERMUTATION_END: &str = r#"
    }
    words[lane] = ucl::Reinterpret<uint, int>(bits);
  }
  args.output.Write(words, 0, 0, slice);
}
"#;
