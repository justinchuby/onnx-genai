//! Routed GPU projections over the original group weight bank.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    packed_routed::{GroupLayout, fail, group_layout, validate},
};
use onnx_runtime_ir::{DataType, Node, Shape, packed_routed::Op};

use super::{
    Backend, DeviceGraph, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "GroupedMatMul"
}

fn operation(node: &Node, opset: u64) -> Result<Op> {
    if opset < 29
        || !matches!(
            node.inputs.as_slice(),
            [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), _]
        )
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || node.attributes.keys().any(|key| key != "transB")
    {
        return Err(EpError::KernelFailed(
            "ML Drift GroupedMatMul: use opset 29 or later, with X, weights, group_indices, optional bias and one output".into()
        ));
    }
    Op::from_node(node).map_err(EpError::KernelFailed)
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let op = operation(node, opset)?;
    op.validate_dtypes(dtypes).map_err(EpError::KernelFailed)?;
    if dtypes.first().copied().and_then(storage).is_none() {
        return Err(fail(
            op,
            "bind FP32, FP16 or BF16 inputs for the Drift GPU projection",
        ));
    }
    for (index, (name, rank)) in [("X", 2), ("weights", 3), ("group_indices", 2), ("bias", 2)]
        .into_iter()
        .enumerate()
    {
        if node.inputs.get(index).is_some_and(Option::is_some)
            && shapes.get(index).is_none_or(|shape| shape.len() != rank)
        {
            return Err(fail(op, format_args!("{name} must have rank {rank}")));
        }
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(GroupedMatMul {
        op: operation(node, opset)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;

struct GroupedMatMul {
    op: Op,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 8], DeviceGraph)>>,
}

pub(super) fn input_bytes<'a>(op: Op, input: &'a TensorView, name: &str) -> Result<&'a [u8]> {
    if !input.is_contiguous() || !input.device.is_host_accessible() {
        return Err(fail(
            op,
            format_args!("bind {name} as a dense host-accessible tensor"),
        ));
    }
    let count = input.validate()?;
    if count == 0 {
        return Ok(&[]);
    }
    if count > MAX_ELEMENTS || input.byte_size() > isize::MAX as usize {
        return Err(fail(
            op,
            format_args!("{name} exceeds signed GPU indexing limits"),
        ));
    }
    // SAFETY: tensor validation and the dense host layout cover all the borrowed bytes.
    Ok(unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) })
}

pub(super) fn routes(
    op: Op,
    input: &TensorView,
    layout: GroupLayout,
    skip: bool,
) -> Result<Vec<i32>> {
    let bytes = input_bytes(op, input, "group_indices")?;
    let mut routes = Vec::new();
    if layout.lanes != 0 {
        routes.try_reserve_exact(layout.routes).map_err(|error| {
            fail(
                op,
                format_args!("cannot allocate group index buffer: {error}"),
            )
        })?;
    }
    for (index, word) in bytes.chunks_exact(input.dtype.byte_size()).enumerate() {
        let route = match input.dtype {
            DataType::Int32 => i64::from(i32::from_ne_bytes(word.try_into().expect("one INT32"))),
            DataType::Int64 => i64::from_ne_bytes(word.try_into().expect("one INT64")),
            _ => return Err(fail(op, "group_indices must be INT32 or INT64")),
        };
        if skip && route == -1 {
            if layout.lanes != 0 {
                routes.push(-1);
            }
            continue;
        }
        let valid = usize::try_from(route)
            .ok()
            .filter(|&route| route < layout.groups)
            .ok_or_else(|| {
                fail(
                    op,
                    format_args!(
                        "group_indices[{index}] is {route}; select a group in [0, {}){}",
                        layout.groups,
                        if skip {
                            " or use -1 to skip this route"
                        } else {
                            ""
                        },
                    ),
                )
            })?;
        if layout.lanes != 0 {
            // The descriptor checks that all admissible groups fit i32.
            routes.push(valid as i32);
        }
    }
    Ok(routes)
}

impl GroupedMatMul {
    fn geometry(&self, layout: GroupLayout, storage: i32) -> Result<[i32; 8]> {
        let geometry = [
            layout.k,
            layout.n,
            layout.groups,
            layout.selections,
            layout.routes,
        ];
        if layout.lanes > MAX_ELEMENTS || geometry.iter().any(|&dim| dim > MAX_ELEMENTS) {
            return Err(fail(
                self.op,
                "projection dimensions exceed signed GPU indexing limits",
            ));
        }
        Ok([
            layout.k as i32,
            layout.n as i32,
            layout.groups as i32,
            layout.selections as i32,
            layout.routes as i32,
            i32::from(layout.transposed),
            i32::from(layout.bias),
            storage,
        ])
    }
}

impl Kernel for GroupedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        validate(self.op, inputs, outputs)?;
        let [output] = outputs else {
            return Err(fail(self.op, "bind one output"));
        };
        let layout = group_layout(self.op, inputs, output)?;
        if layout.lanes == 0 {
            // Even an empty projection can have nonempty routing indices.
            routes(self.op, &inputs[2], layout, false)?;
            return Ok(());
        }
        let storage = storage(inputs[0].dtype)
            .ok_or_else(|| fail(self.op, "use FP32, FP16 or BF16 for Drift GPU execution"))?;
        let descriptor = self.geometry(layout, storage)?;
        let routes = routes(self.op, &inputs[2], layout, false)?;
        if !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(fail(self.op, "bind a dense host-accessible output"));
        }
        output.validate()?;
        let mut sources = Vec::with_capacity(3);
        if layout.k != 0 {
            sources.push(WordInput::new(input_bytes(self.op, &inputs[0], "X")?));
            sources.push(WordInput::new(input_bytes(self.op, &inputs[1], "weights")?));
        }
        if layout.bias {
            sources.push(WordInput::new(input_bytes(self.op, &inputs[3], "bias")?));
        }
        let pointers: Vec<_> = std::iter::once(routes.as_ptr().cast())
            .chain(sources.iter().map(|input| input.as_ptr().cast()))
            .collect();
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            fail(
                self.op,
                "compiled GPU graph lock is poisoned; recreate the Session",
            )
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, descriptor)?;
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: source buffers span the compiled ports and output is exclusively writable.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = graph
                        .handle
                        .run(&pointers, &[destination.cast()], &mut error);
                    if status != 0 {
                        return Err(diagnostic("execute GroupedMatMul", &error));
                    }
                    Ok(())
                },
            )
        }
    }
}

fn compile(
    api: &Api,
    [
        reduction,
        width,
        groups,
        selections,
        routes,
        transposed,
        bias,
        storage,
    ]: [i32; 8],
) -> Result<crate::drift::HostExecutable> {
    let count = |dims: &[i32]| {
        dims.iter()
            .try_fold(1i32, |n, &d| n.checked_mul(d))
            .filter(|&n| (1..=i32::MAX - 3).contains(&n))
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift GroupedMatMul tensor exceeds GPU indexing limits".into(),
                )
            })
    };
    let format = match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    };
    let mut builder = Builder::new(api)?;
    let indices = builder.word_input([1, 1, 1, routes])?;
    let lanes = count(&[routes, width])?;
    let shape = [1, 1, 1, lanes];
    let grid = word_grid(lanes as usize);
    let mut inputs = vec![(c"indices", indices)];
    let mut code = flat_program(grid, &[START]);
    if reduction != 0 {
        inputs.push((
            c"x",
            builder.flat_float_input(count(&[routes / selections, reduction])?, format)?,
        ));
        inputs.push((
            c"weights",
            builder.flat_float_input(count(&[groups, reduction, width])?, format)?,
        ));
        code.push_str(DOT_START);
        code.push_str(if transposed != 0 {
            "      int w_index = weight_base + column * args.reduction + k;\n"
        } else {
            "      int w_index = weight_base + k * args.width + column;\n"
        });
        code.push_str(DOT_END);
    }
    code.push_str("  args.output.Write(value, 0, 0, slice);\n}\n");
    let code = code
        .replace("args.width", &width.to_string())
        .replace("args.selections", &selections.to_string())
        .replace("args.reduction", &reduction.to_string());
    let mut output = builder.named_shader_grid(&inputs, shape, Some(grid), &code)?;
    if bias != 0 {
        let bias = builder.flat_float_input(count(&[groups, width])?, format)?;
        if let Some(format) = format
            && reduction != 0
        {
            // Preserve the MatMul rounding point before the optional ONNX Add.
            let packed = builder.cast_float16_words(output, lanes, format, false)?;
            output = builder.cast_float16_words(packed, lanes, format, true)?;
        }
        let code = flat_program(grid, &[BIAS]).replace("args.width", &width.to_string());
        output = builder.named_shader_grid(
            [(c"x", output), (c"indices", indices), (c"bias", bias)],
            shape,
            Some(grid),
            &code,
        )?;
    }
    builder.finish_flat_float(output, lanes, format)
}

const START: &str = r#"
  float4 value = ucl::Init<float4>(0.0f);
"#;

const DOT_START: &str = r#"
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int route = index / args.width;
    int column = index % args.width;
    int token = route / args.selections;
    int group = args.indices.Read(0, 0, route / 4)[route % 4];
    int weight_base = group * args.width * args.reduction;
    float sum = 0.0f;
    for (int k = 0; k < args.reduction; ++k) {
      int x_index = token * args.reduction + k;
"#;

const DOT_END: &str = r#"
      float x = args.x.Read(0, 0, x_index / 4)[x_index % 4];
      float w = args.weights.Read(0, 0, w_index / 4)[w_index % 4];
      sum += x * w;
    }
    value[lane] = sum;
  }
"#;

const BIAS: &str = r#"
  float4 result = args.x.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int route = index / args.width;
    int group = args.indices.Read(0, 0, route / 4)[route % 4];
    int b = group * args.width + index % args.width;
    result[lane] += args.bias.Read(0, 0, b / 4)[b % 4];
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
