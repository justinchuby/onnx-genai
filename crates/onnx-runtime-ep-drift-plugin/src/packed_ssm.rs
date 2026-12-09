use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape,
    packed_ssm::{self, GATED_DELTA, GatedDelta, VARLEN_CONV, VarlenConv, activation_storage},
};

use super::{
    Backend, DeviceGraph, diagnostic,
    linear_attention::stage_outputs,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, Value, WordFormat, word_grid},
    word_buffer::WordInput,
};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    packed_ssm::matches(node, opset, VARLEN_CONV) || packed_ssm::matches(node, opset, GATED_DELTA)
}

#[derive(Clone, Copy)]
enum Spec {
    Conv(VarlenConv),
    Delta(GatedDelta),
}

impl Spec {
    fn parse(node: &Node) -> Result<Self> {
        (if node.op_type == VARLEN_CONV {
            VarlenConv::parse(node).map(Self::Conv)
        } else {
            GatedDelta::parse(node).map(Self::Delta)
        })
        .map_err(|detail| error(&node.op_type, detail))
    }

    fn operation(self) -> &'static str {
        match self {
            Self::Conv(_) => VARLEN_CONV,
            Self::Delta(_) => GATED_DELTA,
        }
    }
}

fn error(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {op}: {detail}"))
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let spec = Spec::parse(node)?;
    let invalid = || {
        error(
            spec.operation(),
            "incompatible ranks or storage types for packed inputs",
        )
    };
    let dtype = dtypes.first().copied().ok_or_else(invalid)?;
    if activation_storage(dtype).is_none() {
        return Err(invalid());
    }
    let expected = |slot: usize, rank, allowed: &[DataType]| {
        node.inputs.get(slot).copied().flatten().is_none()
            || (shapes.get(slot).is_some_and(|s| s.len() == rank)
                && dtypes.get(slot).is_some_and(|d| allowed.contains(d)))
    };
    let ok = expected(0, 2, &[dtype])
        && match spec {
            Spec::Conv(_) => {
                expected(1, 3, &[dtype])
                    && expected(2, 1, &[DataType::Int32])
                    && expected(3, 1, &[dtype])
                    && expected(4, 3, &[dtype])
                    && expected(5, 1, &[DataType::Int32])
            }
            Spec::Delta(_) => {
                expected(3, 1, &[DataType::Int32])
                    && [4, 5]
                        .iter()
                        .all(|&slot| expected(slot, 2, &[dtype, DataType::Float32]))
                    && expected(6, 4, &[DataType::Float32])
                    && [7, 8]
                        .iter()
                        .all(|&slot| expected(slot, 1, &[DataType::Float32]))
                    && [9, 10]
                        .iter()
                        .all(|&slot| expected(slot, 1, &[DataType::Int32]))
            }
        };
    if ok { Ok(()) } else { Err(invalid()) }
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PackedSsm {
        spec: Spec::parse(node)?,
        backend,
        cache: Mutex::new(None),
    }))
}

type Descriptor = [i32; 12];

struct PackedSsm {
    spec: Spec,
    backend: Arc<Backend>,
    cache: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

type Inputs<'a, 'b> = Vec<&'a TensorView<'b>>;

struct Launch<'a, 'b> {
    descriptor: Descriptor,
    sources: Inputs<'a, 'b>,
    state: &'a TensorView<'b>,
    scale: f32,
}

fn valid_tensor(shape: &[usize]) -> bool {
    shape.iter().all(|&d| d < i32::MAX as usize)
        && onnx_runtime_ir::checked_numel(shape).is_some_and(|n| n <= (i32::MAX - 3) as usize)
}

fn input(view: &TensorView, shape: &[usize], dtype: DataType) -> Result<()> {
    if view.is_absent()
        || view.dtype != dtype
        || view.shape != shape
        || !valid_tensor(shape)
        || !view.is_contiguous()
        || !view.device.is_host_accessible()
    {
        return Err(EpError::KernelFailed(format!(
            "packed SSM wants dense host {dtype:?} {shape:?}"
        )));
    }
    view.validate()?;
    Ok(())
}

fn output(view: &TensorMut, shape: &[usize], dtype: DataType) -> Result<()> {
    if view.is_absent()
        || view.dtype != dtype
        || view.shape != shape
        || !valid_tensor(shape)
        || !view.is_contiguous()
        || !view.device.is_host_accessible()
    {
        return Err(EpError::KernelFailed(format!(
            "packed SSM wants writable dense host {dtype:?} {shape:?}"
        )));
    }
    view.validate()?;
    Ok(())
}

fn validate_offsets(offsets: &TensorView, batch: usize, tokens: usize) -> Result<()> {
    input(offsets, &[batch + 1], DataType::Int32)?;
    let mut previous = 0i32;
    for i in 0..=batch {
        // SAFETY: the validated contiguous INT32 array covers all batch boundaries.
        let here = unsafe { offsets.data_ptr::<i32>().add(i).read_unaligned() };
        if here < previous || (i == 0 && here != 0) || (i == batch && here != tokens as i32) {
            return Err(EpError::KernelFailed(
                "packed SSM offsets must be monotone, start at zero and end at the token count"
                    .into(),
            ));
        }
        previous = here;
    }
    Ok(())
}

fn load_conv<'a, 'b>(
    spec: VarlenConv,
    inputs: &'a [TensorView<'b>],
    outputs: &[TensorMut],
) -> Result<Launch<'a, 'b>> {
    let invalid = || error(VARLEN_CONV, "incompatible packed tensor geometry");
    let [x, w, offsets, bias, past, rest @ ..] = inputs else {
        return Err(invalid());
    };
    let [y, state, capture @ ..] = outputs else {
        return Err(invalid());
    };
    let &[tokens, channels] = x.shape else {
        return Err(invalid());
    };
    let &[batch, _, _] = past.shape else {
        return Err(invalid());
    };
    let &[_, _, kernel] = w.shape else {
        return Err(invalid());
    };
    let history = spec
        .dilation
        .history_usize(kernel)
        .map_err(|e| error(VARLEN_CONV, e))?;
    let dtype = x.dtype;
    let storage = activation_storage(dtype).ok_or_else(invalid)?;
    if channels == 0
        || history
            .checked_add(tokens)
            .is_none_or(|n| n >= i32::MAX as usize)
    {
        return Err(invalid());
    }
    input(x, x.shape, dtype)?;
    input(w, &[channels, 1, kernel], dtype)?;
    input(past, &[batch, channels, history], dtype)?;
    validate_offsets(offsets, batch, tokens)?;
    output(y, x.shape, dtype)?;
    output(state, past.shape, dtype)?;
    let mut sources = vec![x, w, offsets];
    if spec.bias {
        input(bias, &[channels], dtype)?;
        sources.push(bias);
    }
    if history != 0 {
        sources.push(past);
    }
    if spec.capacity != 0 {
        let count = rest.first().ok_or_else(invalid)?;
        input(count, &[batch], DataType::Int32)?;
        output(
            capture.first().ok_or_else(invalid)?,
            &[batch, spec.capacity, channels],
            dtype,
        )?;
        sources.push(count);
    }
    Ok(Launch {
        descriptor: [
            tokens as i32,
            batch as i32,
            channels as i32,
            kernel as i32,
            history as i32,
            spec.dilation.value() as i32,
            storage,
            spec.capacity as i32,
            i32::from(spec.bias),
            i32::from(spec.silu),
            0,
            0,
        ],
        sources,
        state: past,
        scale: 0.0,
    })
}

fn load_delta<'a, 'b>(
    spec: GatedDelta,
    inputs: &'a [TensorView<'b>],
    outputs: &[TensorMut],
) -> Result<Launch<'a, 'b>> {
    let invalid = || error(GATED_DELTA, "incompatible packed tensor geometry");
    let [x, _, _, offsets, decay, beta, past, ..] = inputs else {
        return Err(invalid());
    };
    let &[tokens, packed] = x.shape else {
        return Err(invalid());
    };
    let &[batch, heads, value, key] = past.shape else {
        return Err(invalid());
    };
    let (query_heads, capsule) = spec
        .head_geometry(packed, heads, value, key)
        .ok_or_else(invalid)?;
    let storage = activation_storage(x.dtype).ok_or_else(invalid)?;
    input(x, x.shape, x.dtype)?;
    input(past, past.shape, DataType::Float32)?;
    validate_offsets(offsets, batch, tokens)?;
    output(
        outputs.first().ok_or_else(invalid)?,
        &[tokens, heads, value],
        x.dtype,
    )?;
    if spec.state_output {
        output(
            outputs.get(1).ok_or_else(invalid)?,
            past.shape,
            DataType::Float32,
        )?;
    }
    let mut sources = vec![x, offsets, past];
    let gate = |view: &TensorView| {
        if view.dtype != x.dtype && view.dtype != DataType::Float32 {
            return Err(invalid());
        }
        input(view, &[tokens, heads], view.dtype)?;
        activation_storage(view.dtype).ok_or_else(invalid)
    };
    let mut flags = i32::from(spec.retrieve)
        | (i32::from(spec.norm) << 1)
        | (i32::from(spec.sigmoid) << 2)
        | (i32::from(spec.softplus) << 3)
        | (i32::from(spec.state_output) << 4)
        | (i32::from(spec.active) << 5);
    if spec.decay {
        flags |= (gate(decay)? + 1) << 6;
        sources.push(decay);
    }
    if spec.beta {
        flags |= (gate(beta)? + 1) << 8;
        sources.push(beta);
    }
    if spec.decay && spec.softplus {
        for slot in [7, 8] {
            let view = inputs.get(slot).ok_or_else(invalid)?;
            input(view, &[heads], DataType::Float32)?;
            sources.push(view);
        }
    }
    if spec.capacity != 0 {
        let count = inputs.get(9).ok_or_else(invalid)?;
        input(count, &[batch], DataType::Int32)?;
        sources.push(count);
        if spec.active {
            let active = inputs.get(10).ok_or_else(invalid)?;
            input(active, &[1], DataType::Int32)?;
            sources.push(active);
        }
        output(
            outputs.get(2).ok_or_else(invalid)?,
            &[batch, capsule],
            DataType::Float32,
        )?;
    }
    Ok(Launch {
        descriptor: [
            tokens as i32,
            batch as i32,
            heads as i32,
            query_heads as i32,
            value as i32,
            key as i32,
            packed as i32,
            storage,
            spec.capacity as i32,
            flags,
            capsule as i32,
            0,
        ],
        sources,
        state: past,
        scale: if spec.scale == 0.0 {
            1.0 / (key as f32).sqrt()
        } else {
            spec.scale
        },
    })
}

impl Kernel for PackedSsm {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let launch = match self.spec {
            Spec::Conv(spec) => load_conv(spec, inputs, outputs)?,
            Spec::Delta(spec) => load_delta(spec, inputs, outputs)?,
        };
        let op = self.spec.operation();
        if launch.descriptor[0] == 0 {
            if let Some(state) = outputs
                .get_mut(1)
                .filter(|out| !out.is_absent() && out.byte_size() > 0)
            {
                // SAFETY: the validated input and output state tensors have the same extents.
                unsafe {
                    std::ptr::copy(
                        launch.state.data_ptr::<u8>(),
                        state.data_ptr_mut::<u8>(),
                        state.byte_size(),
                    )
                };
            }
            if let Some(capsule) = outputs
                .get_mut(2)
                .filter(|out| !out.is_absent() && out.byte_size() > 0)
            {
                // SAFETY: the output capsule was validated and zero tokens generate no updates.
                unsafe {
                    std::ptr::write_bytes(capsule.data_ptr_mut::<u8>(), 0, capsule.byte_size())
                };
            }
            return Ok(());
        }
        let mut diagnostics = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| error(op, "compiled graph lock poisoned"))?;
        if !cache
            .as_ref()
            .is_some_and(|(key, _)| key == &launch.descriptor)
        {
            let handle = match self.spec {
                Spec::Conv(_) => compile_conv(&self.backend.builder_api, launch.descriptor)?,
                Spec::Delta(_) => {
                    compile_delta(&self.backend.builder_api, launch.descriptor, launch.scale)?
                }
            };
            *cache = Some((
                launch.descriptor,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache
            .as_ref()
            .ok_or_else(|| error(op, "missing compiled graph"))?;
        let sources = launch
            .sources
            .iter()
            .map(|input| {
                // SAFETY: the dense validated host sources are nonempty for GPU work.
                WordInput::new(unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                })
            })
            .collect::<Vec<_>>();
        let source_ptrs = sources
            .iter()
            .map(|word| word.as_ptr().cast())
            .collect::<Vec<_>>();
        let destinations = outputs
            .iter_mut()
            .filter(|out| !out.is_absent() && out.byte_size() != 0)
            .map(|out| (out.data_ptr_mut::<u8>(), out.byte_size()))
            .collect::<Vec<_>>();
        stage_outputs(
            &destinations,
            &mut Vec::with_capacity(destinations.len()),
            &mut |targets| {
                // SAFETY: the ABI bindings are exact and live until the synchronous call completes.
                let status = unsafe {
                    (graph.backend.run)(
                        graph.handle.as_ptr(),
                        source_ptrs.as_ptr(),
                        targets.as_ptr(),
                        diagnostics.as_mut_ptr(),
                        diagnostics.len(),
                    )
                };
                if status == 0 {
                    Ok(())
                } else {
                    Err(diagnostic(op, &diagnostics))
                }
            },
        )
    }
}

fn flat(count: i32) -> [i32; 4] {
    [1, 1, 1, count]
}

fn packed_format(storage: i32) -> Option<WordFormat> {
    match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    }
}

fn bind_float(
    builder: &mut Builder<'_>,
    count: i32,
    format: Option<WordFormat>,
) -> Result<(Value, Value)> {
    if let Some(format) = format {
        let raw = builder.word_input(flat((count + 1) / 2))?;
        let float = builder.cast_float16_words(raw, count, format, true)?;
        Ok((raw, float))
    } else {
        let value = builder.float_input(flat(count))?;
        Ok((value, value))
    }
}

fn compile_conv(api: &Api, d: [i32; 12]) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let [
        tokens,
        batch,
        channels,
        taps,
        history,
        dilation,
        storage,
        capacity,
        bias,
        silu,
        _,
        _,
    ] = d;
    let format = packed_format(storage);
    let mut builder = Builder::new(api)?;
    let count = tokens * channels;
    let (raw_x, x) = bind_float(&mut builder, count, format)?;
    let w = builder.flat_float_input(channels * taps, format)?;
    let offsets = builder.word_input(flat(batch + 1))?;
    let mut inputs = vec![(c"x", x), (c"w", w), (c"offsets", offsets)];
    if bias != 0 {
        inputs.push((c"bias", builder.flat_float_input(channels, format)?));
    }
    let past = if history != 0 {
        let (raw, expanded) = bind_float(&mut builder, batch * channels * history, format)?;
        inputs.push((c"past", expanded));
        Some(raw)
    } else {
        None
    };
    let counts = if capacity != 0 {
        Some(builder.word_input(flat(batch))?)
    } else {
        None
    };
    let initial = if bias != 0 {
        "args.bias.Read(0, 0, channel / 4)[channel % 4]"
    } else {
        "0.0f"
    };
    let grid = word_grid(count as usize);
    let source = flat_program(
        grid,
        &[
            CONV_START,
            if past.is_some() { CONV_PAST } else { "" },
            CONV_ACCUMULATE,
            if silu != 0 {
                "sum = sum / (1.0f + exp(-sum));\n"
            } else {
                ""
            },
            "result[lane] = sum;\n}\nargs.output.Write(result, 0, 0, slice);\n}\n",
        ],
    )
    .replace("INITIAL_BIAS", initial)
    .replace("BATCH_COUNT", &batch.to_string())
    .replace("CHANNEL_COUNT", &channels.to_string())
    .replace("TAP_COUNT", &taps.to_string())
    .replace("DILATION", &dilation.to_string())
    .replace("HISTORY", &history.to_string());
    let y = builder.named_shader_grid(&inputs, flat(count), Some(grid), &source)?;
    let y = if let Some(format) = format {
        builder.cast_float16_words(y, count, format, false)?
    } else {
        y
    };
    let mut outputs = vec![y];
    for (extent, capture, source) in [(history, false, past), (capacity, true, counts)] {
        let Some(source) = source else { continue };
        let auxiliary = if capture { c"counts" } else { c"past" };
        let inputs = [(c"x", raw_x), (c"offsets", offsets), (auxiliary, source)];
        let elements = batch * channels * extent;
        let packed = format.is_some();
        let words = if packed { (elements + 1) / 2 } else { elements };
        let grid = word_grid(words as usize);
        let read = |name, index| {
            if packed {
                format!(
                    "((ucl::Reinterpret<int, uint>(args.{name}.Read(0, 0, ({index} / 2) / 4)[({index} / 2) % 4]) >> ucl::Convert<uint>(16 * ({index} % 2))) & 65535u)"
                )
            } else {
                format!("args.{name}.Read(0, 0, {index} / 4)[{index} % 4]")
            }
        };
        let selection = if capture {
            CAPTURE_STATE
        } else {
            HISTORY_STATE
        };
        let selection = selection
            .replace("READ_X", &read("x", "x_index"))
            .replace("READ_PAST", &read("past", "past_index"));
        let shader = flat_program(grid, &[
            if packed { "int4 result = ucl::Init<int4>(0);\n" } else { "float4 result = ucl::Init<float4>(0.0f);\n" },
            "for (int lane = 0; lane < 4; ++lane) { int word = slice * 4 + lane;\n",
            if packed { "uint combined = 0u; for (int part = 0; part < 2; ++part) { int index = 2 * word + part;\n" } else { "int index = word;\n" },
            STATE_INDEX,
            if packed { "uint item = 0u;\n" } else { "float item = 0.0f;\n" },
            &selection,
            if packed { "combined |= item << ucl::Convert<uint>(16 * part); } result[lane] = ucl::Reinterpret<uint, int>(combined);\n" } else { "result[lane] = item;\n" },
            "}\nargs.output.Write(result, 0, 0, slice);\n}\n",
        ])
        .replace("ELEMENT_COUNT", &elements.to_string())
        .replace("CHANNEL_COUNT", &channels.to_string())
        .replace("EXTENT", &extent.to_string());
        outputs.push(if packed {
            builder.named_word_shader(inputs, flat(words), Some(grid), &shader)?
        } else {
            builder.named_shader_grid(inputs, flat(words), Some(grid), &shader)?
        });
    }
    builder.finish(&outputs)
}

const CONV_START: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int token = index / CHANNEL_COUNT;
    int channel = index % CHANNEL_COUNT;
    int first = 0;
    int last = BATCH_COUNT;
    while (first < last) {
      int mid = first + (last - first) / 2;
      int next = mid + 1;
      if (args.offsets.Read(0, 0, next / 4)[next % 4] <= token) first = mid + 1;
      else last = mid;
    }
    int start = args.offsets.Read(0, 0, first / 4)[first % 4];
    float sum = INITIAL_BIAS;
    for (int tap = 0; tap < TAP_COUNT; ++tap) {
      int relative = token - start + tap * DILATION;
      float value = 0.0f;
      if (relative >= HISTORY) {
        int x_index = (start + relative - HISTORY) * CHANNEL_COUNT + channel;
        value = args.x.Read(0, 0, x_index / 4)[x_index % 4];
      }
"#;

const CONV_PAST: &str = r#"
      else {
        int past_index = (first * CHANNEL_COUNT + channel) * HISTORY + relative;
        value = args.past.Read(0, 0, past_index / 4)[past_index % 4];
      }
"#;

const CONV_ACCUMULATE: &str = r#"
      int w_index = channel * TAP_COUNT + tap;
      sum += value * args.w.Read(0, 0, w_index / 4)[w_index % 4];
    }
"#;

const STATE_INDEX: &str = r#"
      if (index >= ELEMENT_COUNT) continue;
      int batch_index = index / (CHANNEL_COUNT * EXTENT);
      int end_index = batch_index + 1;
      int start = args.offsets.Read(0, 0, batch_index / 4)[batch_index % 4];
      int end = args.offsets.Read(0, 0, end_index / 4)[end_index % 4];
"#;

const CAPTURE_STATE: &str = r#"
      int token = index / CHANNEL_COUNT % EXTENT;
      int channel = index % CHANNEL_COUNT;
      int limit = min(end - start, args.counts.Read(0, 0, batch_index / 4)[batch_index % 4]);
      if (token < limit) {
        int x_index = (start + token) * CHANNEL_COUNT + channel;
        item = READ_X;
      }
"#;

const HISTORY_STATE: &str = r#"
      int channel = index / EXTENT % CHANNEL_COUNT;
      int relative = end - start - EXTENT + index % EXTENT;
      if (relative >= 0) {
        int x_index = (start + relative) * CHANNEL_COUNT + channel;
        item = READ_X;
      } else {
        int past_index = (batch_index * CHANNEL_COUNT + channel) * EXTENT + EXTENT + relative;
        item = READ_PAST;
      }
"#;

const QK_START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.grid) return;
  int at = ucl::GetGlobalId<1>() * args.grid + x;
  if (at >= args.work) return;
  int token = at / args.heads;
  int head = at % args.heads;
  int q_start = token * args.width + head * args.keys;
  int k_start = q_start + args.heads * args.keys;
  float q_scale = 1.0f;
  float k_scale = 1.0f;
"#;

const QK_NORM: &str = r#"
  float q_square = 0.0f;
  float k_square = 0.0f;
  for (int i = 0; i < args.keys; ++i) {
    float query = args.packed_qkv.Read(0, 0, (q_start + i) / 4)[(q_start + i) % 4];
    float key = args.packed_qkv.Read(0, 0, (k_start + i) / 4)[(k_start + i) % 4];
    q_square += query * query;
    k_square += key * key;
  }
  q_scale = 1.0f / sqrt(q_square + 1.0e-12f);
  k_scale = 1.0f / sqrt(k_square + 1.0e-12f);
"#;

const QK_END: &str = r#"
  for (int slice = 0; slice < args.q.Slices(); ++slice) {
    float4 queries = ucl::Init<float4>(0.0f);
    float4 keys = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {
      int i = slice * 4 + lane;
      if (i < args.keys) {
        queries[lane] = q_scale * args.packed_qkv.Read(0, 0, (q_start + i) / 4)[(q_start + i) % 4];
        keys[lane] = k_scale * args.packed_qkv.Read(0, 0, (k_start + i) / 4)[(k_start + i) % 4];
      }
    }
    args.q.Write(queries, head, token, slice);
    args.k.Write(keys, head, token, slice);
  }
}
"#;

const DELTA_START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / KEY_STEP;
  int start_key = linear % KEY_STEP;
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.grid || slice >= args.output.Slices()) return;
  int row = ucl::GetGlobalId<1>() * args.grid + x;
  if (row >= args.rows) return;
  int batch_index = row / args.heads;
  int head = row % args.heads;
  int key_head = head / args.repeat;
  int end_index = batch_index + 1;
  int start = args.offsets.Read(0, 0, (batch_index) / 4)[(batch_index) % 4];
  int end = args.offsets.Read(0, 0, (end_index) / 4)[(end_index) % 4];
  float4 state[STATE_WORDS];
  for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
    state[i / KEY_STEP] = args.initial.Read(i, row, slice);
  }
  for (int token = start; token < end; ++token) {
    float4 rates = args.rates.Read(0, 0, token * args.heads + head);
    float4 fetched = ucl::Init<float4>(0.0f);
    for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
      state[i / KEY_STEP] *= rates.x;
"#;

const DELTA_UPDATE: &str = r#"
    float4 change = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {
      int value = slice * 4 + lane;
      if (value < args.values) {
        int packed_index = token * args.width + args.value_start + head * args.values + value;
        change[lane] = (args.packed_qkv.Read(0, 0, (packed_index) / 4)[(packed_index) % 4] - fetched[lane]) * rates.y;
      }
    }
    float4 readout = ucl::Init<float4>(0.0f);
    for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
      state[i / KEY_STEP] += change * args.k.Read(key_head, token, i / 4)[i % 4];
      readout += state[i / KEY_STEP] * args.q.Read(key_head, token, i / 4)[i % 4];
    }
"#;

const DELTA_FINAL: &str = r#"
  for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
    args.final_state.Write(state[i / KEY_STEP], i, row, slice);
  }
"#;

const CAPSULE_START: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
"#;

const CAPSULE_ENABLED: &str = r#"
  if (args.enabled.Read(0, 0, 0).x == 0) {
    args.output.Write(result, 0, 0, slice);
    return;
  }
"#;

const CAPSULE_COPY: &str = r#"
  for (int lane = 0; lane < 4; ++lane) {
    int at = slice * 4 + lane;
    if (at >= args.output.Channels()) continue;
    int batch_index = at / args.capsule;
    int column = at % args.capsule;
    int end_index = batch_index + 1;
    int start = args.offsets.Read(0, 0, (batch_index) / 4)[(batch_index) % 4];
    int end = args.offsets.Read(0, 0, (end_index) / 4)[(end_index) % 4];
    int captured = min(end - start, args.counts.Read(0, 0, (batch_index) / 4)[(batch_index) % 4]);
    int gate_limit = args.capacity * args.heads;
    int key_limit = gate_limit + args.capacity * args.key_span;
    if (column < gate_limit) {
      int slot = column / args.heads;
      if (slot < captured) {
        int head = column % args.heads;
        result[lane] = args.rates.Read(0, 0, (start + slot) * args.heads + head).x;
      }
    } else if (column < key_limit) {
      int slot = (column - gate_limit) / args.key_span;
      if (slot < captured) {
        int key = (column - gate_limit) % args.key_span;
        int feature = key % args.keys;
        result[lane] = args.k.Read(key / args.keys, start + slot, feature / 4)[feature % 4];
      }
    } else {
      int slot = (column - key_limit) / args.value_span;
      if (slot < captured) {
        int value = (column - key_limit) % args.value_span;
        int feature = value % args.values;
        result[lane] = args.changes.Read(value / args.values, start + slot, feature / 4)[feature % 4];
      }
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

fn compile_delta(
    api: &Api,
    d: [i32; 12],
    scale: f32,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let [
        tokens,
        batch,
        heads,
        query_heads,
        values,
        keys,
        width,
        storage,
        capacity,
        flags,
        capsule_width,
        _,
    ] = d;
    let decay_storage = ((flags >> 6) & 3) - 1;
    let beta_storage = ((flags >> 8) & 3) - 1;
    let retrieve = flags & 1 != 0;
    let norm = flags & 2 != 0;
    let sigmoid = flags & 4 != 0;
    let softplus = flags & 8 != 0 && decay_storage >= 0;
    let save_state = flags & 16 != 0;
    let active_input = flags & 32 != 0;
    let gate_words = tokens
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= i32::MAX - 3)
        .ok_or_else(|| {
            error(
                GATED_DELTA,
                "gate workspace exceeds the signed GPU index range",
            )
        })?;
    let format = packed_format(storage);
    let mut builder = Builder::new(api)?;
    let packed = builder.flat_float_input(tokens * width, format)?;
    let offsets = builder.word_input(flat(batch + 1))?;
    let rows = batch * heads;
    let initial_shape = [1, rows, values, keys];
    let key_major = [1, rows, keys, values];
    let initial = builder.float_input(initial_shape)?;
    let initial = builder.transpose(initial, [0, 1, 3, 2], key_major)?;
    let mut gate_inputs = Vec::new();
    for (name, storage) in [(c"decay", decay_storage), (c"beta", beta_storage)] {
        if storage >= 0 {
            gate_inputs.push((
                name,
                builder.flat_float_input(tokens * heads, packed_format(storage))?,
            ));
        }
    }
    if softplus {
        gate_inputs.push((c"a_log", builder.float_input(flat(heads))?));
        gate_inputs.push((c"dt_bias", builder.float_input(flat(heads))?));
    }
    let counts = if capacity > 0 {
        Some(builder.word_input(flat(batch))?)
    } else {
        None
    };
    let active = if active_input {
        Some(builder.word_input(flat(1))?)
    } else {
        None
    };

    let descriptor =
        |name: &'static std::ffi::CStr, bhwc| mldrift_sys::v3::NxrtDriftShaderOutputV1 {
            name: name.as_ptr(),
            tensor: mldrift_sys::v3::NxrtDriftTensorDesc {
                bhwc,
                scalar: mldrift_sys::v3::NXRT_DRIFT_FFI_F32,
            },
        };
    let qk_shape = [1, tokens, query_heads, keys];
    let qk_work = tokens * query_heads;
    let qk_grid = qk_work.min(1024);
    let qk_code = specialize(
        [QK_START, if norm { QK_NORM } else { "" }, QK_END].concat(),
        &[
            ("grid", qk_grid),
            ("work", qk_work),
            ("heads", query_heads),
            ("keys", keys),
            ("width", width),
        ],
    );
    let qk = builder.shader(
        &[(c"packed_qkv", packed)],
        &[descriptor(c"q", qk_shape), descriptor(c"k", qk_shape)],
        Some([qk_grid, (qk_work - 1) / qk_grid + 1, 1]),
        [0; 3],
        &qk_code,
    )?;
    let [q, k] = qk.as_slice() else {
        return Err(error(
            GATED_DELTA,
            "expected query and key outputs from the QK shader",
        ));
    };
    if gate_inputs.is_empty() {
        gate_inputs.push((c"packed_qkv", packed));
    }
    let gate_grid = word_grid(gate_words as usize);
    let gate_code = flat_program(
        gate_grid,
        &[
            "float4 result = ucl::Init<float4>(1.0f);\n",
            if decay_storage >= 0 {
                "float log_decay = args.decay.Read(0, 0, slice / 4)[slice % 4];\n"
            } else {
                ""
            },
            if softplus { GATE_SOFTPLUS } else { "" },
            if decay_storage >= 0 {
                "result.x = exp(log_decay);\n"
            } else {
                ""
            },
            if beta_storage >= 0 {
                "float rate = args.beta.Read(0, 0, slice / 4)[slice % 4];\n"
            } else {
                ""
            },
            if beta_storage < 0 {
                ""
            } else if sigmoid {
                "result.y = 1.0f / (1.0f + exp(-rate));\n"
            } else {
                "result.y = rate;\n"
            },
            "args.output.Write(result, 0, 0, slice);\n}\n",
        ],
    )
    .replace("args.heads", &heads.to_string());
    let rates =
        builder.named_shader_grid(&gate_inputs, flat(gate_words), Some(gate_grid), &gate_code)?;

    let subgroup = api.supports_subgroup()
        && norm
        && (decay_storage < 0 || softplus)
        && (beta_storage < 0 || sigmoid)
        && keys >= 32
        && tokens / batch >= 32;
    let key_step = if subgroup { 32 } else { 1 };
    let grid_x = rows.min(1024);
    let grid = [
        grid_x * key_step,
        (rows - 1) / grid_x + 1,
        (values - 1) / 4 + 1,
    ];
    let result_shape = [1, tokens, heads, values];
    let mut outputs = vec![descriptor(c"output", result_shape)];
    if save_state {
        outputs.push(descriptor(c"final_state", key_major));
    }
    if capacity > 0 {
        outputs.push(descriptor(c"changes", result_shape));
    }
    let mut code = String::from(DELTA_START);
    if retrieve {
        code.push_str(
            "fetched += state[i / KEY_STEP] * args.k.Read(key_head, token, i / 4)[i % 4];\n",
        );
    }
    code.push_str("}\n");
    if subgroup && retrieve {
        subgroup_sum(&mut code, "fetched");
    }
    code.push_str(DELTA_UPDATE);
    if subgroup {
        subgroup_sum(&mut code, "readout");
        code.push_str("if (start_key == 0) {\n");
    }
    code.push_str("args.output.Write(readout * args.scale, head, token, slice);\n");
    if capacity > 0 {
        code.push_str("args.changes.Write(change, head, token, slice);\n");
    }
    if subgroup {
        code.push_str("}\n");
    }
    code.push_str("}\n");
    if save_state {
        code.push_str(DELTA_FINAL);
    }
    code.push_str("}\n");
    let code = specialize(
        code,
        &[
            ("grid", grid_x),
            ("rows", rows),
            ("heads", heads),
            ("repeat", heads / query_heads),
            ("width", width),
            ("value_start", 2 * query_heads * keys),
            ("values", values),
        ],
    )
    .replace("KEY_STEP", &key_step.to_string())
    .replace("STATE_WORDS", &((keys - 1) / key_step + 1).to_string())
    .replace(
        "args.scale",
        &format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", scale.to_bits()),
    );
    let out = builder.shader(
        &[
            (c"q", *q),
            (c"k", *k),
            (c"packed_qkv", packed),
            (c"initial", initial),
            (c"offsets", offsets),
            (c"rates", rates),
        ],
        &outputs,
        Some(grid),
        if subgroup { [128, 1, 1] } else { [0; 3] },
        &code,
    )?;
    let mut out = out.into_iter();
    let y = out
        .next()
        .ok_or_else(|| error(GATED_DELTA, "missing activation output"))?;
    let y = if let Some(format) = format {
        let count = tokens * heads * values;
        let flat_y = builder.reshape(y, flat(count))?;
        builder.cast_float16_words(flat_y, count, format, false)?
    } else {
        y
    };
    let mut results = vec![y];
    if save_state {
        let final_state = out
            .next()
            .ok_or_else(|| error(GATED_DELTA, "missing final state"))?;
        results.push(builder.transpose(final_state, [0, 1, 3, 2], initial_shape)?);
    }
    if let Some(counts) = counts {
        let changes = out
            .next()
            .ok_or_else(|| error(GATED_DELTA, "missing captured changes"))?;
        let mut inputs = vec![
            (c"offsets", offsets),
            (c"counts", counts),
            (c"rates", rates),
            (c"k", *k),
            (c"changes", changes),
        ];
        if let Some(active) = active {
            inputs.push((c"enabled", active));
        }
        let count = batch * capsule_width;
        let grid = word_grid(count as usize);
        let source = flat_program(
            grid,
            &[
                CAPSULE_START,
                if active.is_some() {
                    CAPSULE_ENABLED
                } else {
                    ""
                },
                CAPSULE_COPY,
            ],
        );
        let source = specialize(
            source,
            &[
                ("capacity", capacity),
                ("capsule", capsule_width),
                ("heads", heads),
                ("key_span", query_heads * keys),
                ("value_span", heads * values),
                ("keys", keys),
                ("values", values),
            ],
        );
        results.push(builder.named_shader_grid(inputs, flat(count), Some(grid), &source)?);
    }
    builder.finish(&results)
}

fn specialize(mut source: String, constants: &[(&str, i32)]) -> String {
    for &(name, value) in constants {
        source = source.replace(&format!("args.{name}"), &value.to_string());
    }
    source
}

fn subgroup_sum(code: &mut String, name: &str) {
    use std::fmt::Write;
    for lane in ['x', 'y', 'z', 'w'] {
        writeln!(
            code,
            "{name}.{lane} = ucl::SubGroupReduceAdd({name}.{lane});"
        )
        .unwrap();
    }
}

const GATE_SOFTPLUS: &str = r#"
  int head = slice % args.heads;
  log_decay += args.dt_bias.Read(0, 0, head / 4)[head % 4];
  float tail = exp(-fabs(log_decay));
  float activated = tail;
  if (tail >= 0.0001f) { activated = log(1.0f + tail); }
  log_decay = -exp(args.a_log.Read(0, 0, head / 4)[head % 4]) * (max(log_decay, 0.0f) + activated);
"#;
