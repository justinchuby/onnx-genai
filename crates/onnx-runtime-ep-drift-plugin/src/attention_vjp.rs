use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape, attention_vjp::AttentionVjp, onnax::ExportedAttentionOptions,
};

use super::{
    Backend, DeviceGraph,
    attention::lowering::{self, Bias, ScoreOptions},
    diagnostic,
    lowering_binary::ElementwiseOperation,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, ReductionPrimitive, Value, word_grid},
    word_buffer::WordInput,
};

pub(super) fn config(node: &Node, opset: u64) -> Option<AttentionVjp> {
    (opset == 1)
        .then(|| AttentionVjp::from_node(node))
        .flatten()
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift AttentionVJP: {reason}"))
}

fn exported_options(node: &Node) -> Option<ExportedAttentionOptions> {
    ExportedAttentionOptions::from_plugin_tag(node.verified_function_specialization()?.get())
}

pub(super) fn admit(
    config: &AttentionVjp,
    node: &Node,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> Result<()> {
    let Some((mask, tensors)) = shapes.split_last() else {
        return Err(failure("missing mask input"));
    };
    let mask_dtype = if config.mask == 2 {
        DataType::Float32
    } else {
        DataType::Bool
    };
    if shapes.len() != config.inputs()
        || dtypes.len() != config.inputs()
        || dtypes.last() != Some(&mask_dtype)
        || dtypes[..dtypes.len() - 1]
            .iter()
            .any(|&dtype| dtype != DataType::Float32)
        || !(1..=4).contains(&mask.len())
    {
        return Err(failure(
            "expected FP32 Q/K/V/Y/G and a rank-1..4 mask of the encoded type",
        ));
    }
    if let Some(rank) = exported_options(node).and_then(|options| options.mask_rank)
        && mask.len() != usize::from(rank)
    {
        return Err(failure(format_args!(
            "mask rank {} differs from the exported function's fixed Pad rank {rank}",
            mask.len()
        )));
    }
    for (slot, shape) in tensors.iter().enumerate() {
        let heads = if matches!(slot, 1 | 2) {
            config.key_heads
        } else {
            config.query_heads
        };
        let width = config.head_width;
        let eq = |i: usize, size| {
            shape
                .get(i)
                .is_some_and(|dim| dim.as_static().is_none_or(|n| n == size))
        };
        if shape.len() != config.rank
            || (config.rank == 3 && !eq(2, heads * width))
            || (config.rank == 4 && (!eq(1, heads) || !eq(3, width)))
        {
            return Err(failure(format_args!(
                "input {slot} rank or head geometry differs from the function name"
            )));
        }
    }
    Ok(())
}

pub(super) fn prepare(config: AttentionVjp, node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    let exporter = exported_options(node);
    Box::new(Pullback {
        config,
        exporter,
        backend,
        cached: Mutex::new(None),
    })
}

struct Pullback {
    config: AttentionVjp,
    exporter: Option<ExportedAttentionOptions>,
    backend: Arc<Backend>,
    cached: Mutex<Option<([i32; 16], DeviceGraph)>>,
}

fn bounded(shape: &[usize]) -> bool {
    shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .is_some_and(|size| size <= (i32::MAX - 3) as usize)
}

impl Kernel for Pullback {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let c = &self.config;
        let Some((mask, tensors)) = inputs.split_last() else {
            return Err(failure("missing mask input"));
        };
        let mask_dtype = if c.mask == 2 {
            DataType::Float32
        } else {
            DataType::Bool
        };
        if inputs.len() != c.inputs()
            || outputs.len() != c.outputs.len()
            || mask.dtype != mask_dtype
            || tensors.iter().any(|v| v.dtype != DataType::Float32)
        {
            return Err(failure(
                "runtime bindings do not match the function's input/output contract",
            ));
        }
        for input in inputs {
            if input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible() {
                return Err(failure("expected dense, host-accessible input buffers"));
            }
            input.validate()?;
        }
        let token_axis = c.rank - 2;
        let q = inputs[0].shape;
        let k = inputs[1].shape;
        let (Some(&batch), Some(&sq), Some(&sk)) =
            (q.first(), q.get(token_axis), k.get(token_axis))
        else {
            return Err(failure("Q and K ranks must match the function contract"));
        };
        let expected = |heads, time| {
            if c.rank == 3 {
                vec![batch, time, heads * c.head_width]
            } else {
                vec![batch, heads, time, c.head_width]
            }
        };
        let qs = expected(c.query_heads, sq);
        let ks = expected(c.key_heads, sk);
        for (slot, tensor) in tensors.iter().enumerate() {
            let shape = if matches!(slot, 1 | 2) { &ks } else { &qs };
            if tensor.shape != shape {
                return Err(failure(format_args!(
                    "input {slot} has shape {:?}, expected {shape:?}",
                    tensor.shape
                )));
            }
        }
        for (output, &slot) in outputs.iter().zip(&c.outputs) {
            if output.is_absent()
                || output.dtype != DataType::Float32
                || output.shape != inputs[slot].shape
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(failure(format_args!(
                    "gradient output {slot} does not match its primal shape and FP32 storage"
                )));
            }
            output.validate()?;
        }
        if !(1..=4).contains(&mask.shape.len()) {
            return Err(failure("mask must have rank 1..4"));
        }
        if let Some(rank) = self.exporter.and_then(|options| options.mask_rank)
            && mask.shape.len() != usize::from(rank)
        {
            return Err(failure(format_args!(
                "runtime mask rank {} differs from the exported function's fixed Pad rank {rank}",
                mask.shape.len()
            )));
        }
        let mut aligned = [1; 4];
        aligned[4 - mask.shape.len()..].copy_from_slice(mask.shape);
        if c.mask != 0
            && (aligned[..3]
                .iter()
                .copied()
                .zip([batch, c.query_heads, sq])
                .any(|(actual, target)| actual != 1 && actual != target)
                || ((self.exporter.is_none() || c.recompute) && aligned[3] != 1 && aligned[3] > sk))
        {
            return Err(failure(
                "mask does not broadcast to [batch,query_heads,queries,keys]",
            ));
        }
        let empty_mask = c.mask != 0 && aligned[3] == 0;
        if batch == 0 || sq == 0 || sk == 0 || (self.exporter.is_none() && empty_mask) {
            for output in outputs {
                let bytes = output.byte_size();
                if bytes == 0 {
                    continue;
                }
                // SAFETY: output was validated as dense writable FP32 storage.
                unsafe { output.data_ptr_mut::<u8>().write_bytes(0, bytes) };
            }
            return Ok(());
        }
        if !bounded(&qs)
            || !bounded(&ks)
            || !bounded(&[batch, c.query_heads, sq, sk])
            || (c.mask != 0 && !bounded(&aligned))
        {
            return Err(failure(
                "attention scores or tensor geometry exceed supported GPU indexing",
            ));
        }
        // The exporter casts the head width to FP32 before Sqrt and
        // Reciprocal. The name's nominal scale instead comes from Python f64.
        let scale_bits = if self.exporter.is_some_and(|options| options.implicit_scale) {
            (c.head_width as f32).sqrt().recip().to_bits()
        } else {
            c.scale_bits
        };
        let key = [
            batch as i32,
            sq as i32,
            sk as i32,
            c.query_heads as i32,
            c.key_heads as i32,
            c.head_width as i32,
            c.rank as i32,
            i32::from(c.recompute),
            i32::from(c.causal) | (i32::from(self.exporter.is_some()) << 1),
            c.mask as i32,
            c.outputs.iter().fold(0, |mask, &slot| mask | (1 << slot)),
            scale_bits as i32,
            aligned[0] as i32,
            aligned[1] as i32,
            aligned[2] as i32,
            aligned[3] as i32,
        ];
        let mut cache = self
            .cached
            .lock()
            .map_err(|_| failure("compiled graph lock was poisoned"))?;
        let mut error = [0; 1024];
        let handle = match cache.as_ref() {
            Some((compiled, handle)) if *compiled == key => handle,
            _ => {
                let handle = compile(&self.backend.builder_api, key)?;
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle,
                        },
                    ))
                    .1
            }
        };
        let mask_bytes = if c.mask == 1 && !empty_mask {
            // SAFETY: positive verified mask geometry and dense host bool storage.
            Some(WordInput::new(unsafe {
                std::slice::from_raw_parts(mask.data_ptr::<u8>(), mask.byte_size())
            }))
        } else {
            None
        };
        let mut sources = tensors
            .iter()
            .map(|input| input.data_ptr::<f32>().cast::<c_void>())
            .collect::<Vec<_>>();
        if c.mask == 2 && !empty_mask {
            sources.push(mask.data_ptr::<f32>().cast());
        } else if let Some(words) = &mask_bytes {
            sources.push(words.as_ptr().cast());
        }
        let targets = outputs
            .iter_mut()
            .map(|output| output.data_ptr_mut::<f32>().cast::<c_void>())
            .collect::<Vec<_>>();
        if sources.iter().any(|&ptr| !ptr.cast::<u32>().is_aligned())
            || targets.iter().any(|&ptr| !ptr.cast::<u32>().is_aligned())
        {
            return Err(failure("GPU port storage must have word alignment"));
        }
        // SAFETY: buffers match the native graph's declared ports and outlive its synchronous execution.
        let status = unsafe {
            (handle.backend.run)(
                handle.handle.as_ptr(),
                sources.as_ptr(),
                targets.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(diagnostic("execute AttentionVJP", &error))
        }
    }
}

const BOOL_MASK: &str = r#"
  int4 words = args.bits.Read(0, 0, slice / 4);
  uint mask_word = ucl::Reinterpret<int, uint>(words[slice % 4]);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    if (((mask_word >> ucl::Convert<uint>(lane * 8)) & 255u) == 0u) {
      result[lane] = ucl::Reinterpret<uint, float>(0xff800000u);
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const DELTA: &str = r#"
MAIN_FUNCTION($0) {
  int pos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (pos >= args.output.Width() || head >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 prob = args.p.Read(pos, head, slice);
  float4 result = ucl::Init<float4>(0.0f);
  float delta = args.delta.Read(pos, head, 0).x;
  int kh = head / args.groups;
  for (int lane = 0; lane < 4; ++lane) {
    int key = slice * 4 + lane;
    if (key >= args.output.Channels() || prob[lane] == 0.0f) continue;
    float dp = 0.0f;
    for (int d = 0; d < args.g.Slices(); ++d) {
      dp += dot(args.g.Read(pos, head, d), args.v.Read(key, kh, d));
    }
    result[lane] = args.scale * (prob[lane] * (dp - delta));
  }
  args.output.Write(result, pos, head, slice);
}
"#;

const KEY_START: &str = r#"
MAIN_FUNCTION($0) {
  int pos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (pos >= args.output.Width() || head >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int group = 0; group < args.groups; ++group) {
    int qh = head * args.groups + group;
"#;

const KEY_EXPORT_START: &str = r#"
    float4 group_result = ucl::Init<float4>(0.0f);
    for (int q = 0; q < args.rows.Width(); ++q) {
      float weight = args.weights.Read(q, qh, pos / 4)[pos % 4];
      float4 value = args.rows.Read(q, qh, slice);
"#;

const KEY_EXPORT_END: &str = r#"
      group_result += weight * value;
    }
"#;

const KEY_BASIC: &str = r#"
    for (int q = 0; q < args.rows.Width(); ++q) {
      float weight = args.weights.Read(q, qh, pos / 4)[pos % 4];
      if (weight != 0.0f) result += weight * args.rows.Read(q, qh, slice);
    }
"#;

const KEY_END: &str = r#"
  }
  args.output.Write(result, pos, head, slice);
}
"#;

const CENTERED: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      ucl::GetGlobalId<2>() != 0) return;
  int pivot = 0;
  float maximum = args.p.Read(x, y, 0, 0).x;
  for (int slice = 0; slice < args.output.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.output.Channels() && p[lane] > maximum) {
        maximum = p[lane];
        pivot = key;
      }
    }
  }
  float pivot_dp = args.dp.Read(x, y, pivot / 4, 0)[pivot % 4];
  float center = 0.0f;
  for (int slice = 0; slice < args.output.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    float4 dp = args.dp.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.output.Channels()) {
        float diff = key == pivot ? 0.0f : dp[lane] - pivot_dp;
        center += p[lane] * diff;
      }
    }
  }
  float remainder = 0.0f;
  for (int slice = 0; slice < args.output.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    float4 dp = args.dp.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.output.Channels() && key != pivot) {
        remainder += p[lane] * ((dp[lane] - pivot_dp) - center);
      }
    }
  }
  for (int slice = 0; slice < args.output.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    float4 dp = args.dp.Read(x, y, slice, 0);
    float4 result = args.output::zero_value;
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.output.Channels()) {
        result[lane] = key == pivot ? -remainder : p[lane] * ((dp[lane] - pivot_dp) - center);
      }
    }
    args.output.Write(result, x, y, slice, 0);
  }
}
"#;

fn compile(api: &Api, dims: [i32; 16]) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let [
        batch,
        sq,
        sk,
        qh,
        kh,
        depth,
        rank,
        recompute,
        mode,
        mask_type,
        requested,
        scale,
        mb,
        mh,
        mq,
        mk,
    ] = dims;
    let causal = mode & 1 != 0;
    let exporter = mode & 2 != 0;
    let scale = f32::from_bits(scale as u32);
    let mut builder = Builder::new(api)?;
    let bind = |builder: &mut Builder<'_>, heads, time| {
        if rank == 4 {
            builder.float_input([1, batch * heads, time, depth])
        } else {
            let input = builder.float_input([1, batch, time, heads * depth])?;
            lowering::transpose_sequence(builder, input, batch, time, heads, depth)
        }
    };
    let q = bind(&mut builder, qh, sq)?;
    let k = bind(&mut builder, kh, sk)?;
    let v = bind(&mut builder, kh, sk)?;
    let y = (recompute == 0)
        .then(|| bind(&mut builder, qh, sq))
        .transpose()?;
    let g = bind(&mut builder, qh, sq)?;
    let empty_mask = mask_type != 0 && mk == 0;
    let mask = if mask_type != 0 && !empty_mask {
        let shape = [1, mb * mh, mq, mk];
        let tensor = if mask_type == 2 {
            builder.float_input(shape)?
        } else {
            let count = mb * mh * mq * mk;
            let bits = builder.word_input([1, 1, 1, (count - 1) / 4 + 1])?;
            let grid = word_grid(count as usize);
            let shader = flat_program(grid, &[BOOL_MASK]);
            let flat = builder.named_shader_grid(
                [(c"bits", bits)],
                [1, 1, 1, count],
                Some(grid),
                &shader,
            )?;
            builder.reshape(flat, shape)?
        };
        Some(Bias {
            tensor,
            batches: mb,
            heads: mh,
            scalar: mk == 1,
        })
    } else {
        None
    };
    let options = ScoreOptions {
        query_heads: qh,
        lengths: None,
        mask,
        causal,
        causal_offset: 0,
        scale,
        softcap: 0.0,
        split_scale: true,
        window: -1,
        padding: None,
        finite_causal_fill: false,
        bfloat: false,
        exporter_bias: exporter,
        empty_external_bias: empty_mask,
    };
    let raw = lowering::scores(&mut builder, q, k, options)?;
    let p = lowering::softmax(&mut builder, raw, None, exporter)?;
    let ds = if requested & 3 == 0 {
        None
    } else if exporter {
        let options = ScoreOptions {
            query_heads: qh,
            lengths: None,
            mask: None,
            causal: false,
            causal_offset: 0,
            scale: 1.0,
            softcap: 0.0,
            split_scale: false,
            window: -1,
            padding: None,
            finite_causal_fill: false,
            bfloat: false,
            exporter_bias: false,
            empty_external_bias: false,
        };
        let dp = lowering::scores(&mut builder, g, v, options)?;
        let shape @ [_, h, q, _] = p.shape();
        Some(builder.named_shader_grid(
            [(c"p", p), (c"dp", dp)],
            shape,
            Some([q, h, 1]),
            CENTERED,
        )?)
    } else {
        let y = if let Some(saved) = y {
            saved
        } else {
            lowering::values(&mut builder, p, v, false, None)?
        };
        let product = builder.elementwise(ElementwiseOperation::Mul, y, g, y.shape())?;
        let delta = builder.reduce(product, ReductionPrimitive::Sum, 8)?;
        let shader = DELTA
            .replace("args.groups", &(qh / kh).to_string())
            .replace("args.scale", &literal(scale));
        Some(builder.named_shader(
            [(c"p", p), (c"g", g), (c"v", v), (c"delta", delta)],
            p.shape(),
            &shader,
        )?)
    };
    let present = |builder: &mut Builder<'_>, value, heads, time| {
        if rank == 3 {
            let value = builder.reshape(value, [batch, heads, time, depth])?;
            let value = builder.transpose(value, [0, 2, 1, 3], [batch, time, heads, depth])?;
            builder.reshape(value, [1, batch, time, heads * depth])
        } else {
            Ok(value)
        }
    };
    let root = exporter.then(|| scale.sqrt());
    let mut output = Vec::with_capacity(3);
    if let Some(ds) = ds {
        if requested & 1 != 0 {
            let dq = lowering::values(&mut builder, ds, k, false, root)?;
            output.push(present(&mut builder, dq, qh, sq)?);
        }
        if requested & 2 != 0 {
            let dk = key_gradient(&mut builder, ds, q, k.shape(), qh / kh, exporter, root)?;
            output.push(present(&mut builder, dk, kh, sk)?);
        }
    }
    if requested & 4 != 0 {
        let dv = key_gradient(&mut builder, p, g, v.shape(), qh / kh, exporter, None)?;
        output.push(present(&mut builder, dv, kh, sk)?);
    }
    builder.finish(&output)
}

fn literal(value: f32) -> String {
    format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", value.to_bits())
}

fn key_gradient(
    builder: &mut Builder<'_>,
    weights: Value,
    rows: Value,
    shape: [i32; 4],
    groups: i32,
    exporter: bool,
    root: Option<f32>,
) -> Result<Value> {
    let mut code = String::from(KEY_START);
    if exporter {
        code.push_str(KEY_EXPORT_START);
        if root.is_some() {
            code.push_str("value *= args.pullback_root;\n");
        }
        code.push_str(KEY_EXPORT_END);
        if root.is_some() {
            code.push_str("group_result *= args.pullback_root;\n");
        }
        code.push_str("result += group_result;\n");
    } else {
        code.push_str(KEY_BASIC);
    }
    code.push_str(KEY_END);
    let code = code
        .replace("args.groups", &groups.to_string())
        .replace("args.pullback_root", &literal(root.unwrap_or(1.0)));
    builder.named_shader([(c"weights", weights), (c"rows", rows)], shape, &code)
}
