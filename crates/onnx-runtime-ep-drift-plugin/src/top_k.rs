use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, squeeze::normalize_axes};

use mldrift_sys::v3 as ffi;

use super::{
    Backend, DeviceGraph, bhwc, diagnostic,
    region::builder::{Api, Builder, Value, word_grid},
    word_buffer::with_word_buffers,
};

enum KSource {
    Attribute(usize),
    Input,
}

pub(super) struct TopK {
    axis: usize,
    largest: bool,
    k: KSource,
    elements: usize,
}

impl TopK {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "TopK"
            || !node.is_default_domain()
            || opset == 0
            || !matches!(node.outputs.as_slice(), [Some(_), Some(_)])
        {
            return None;
        }
        let data = match (opset < 10, shapes, node.inputs.as_slice()) {
            (true, [data], [Some(_)]) => data,
            (false, [data, k], [Some(_), Some(_)]) if k == &[1] => data,
            _ => return None,
        };
        if !(1..=4).contains(&data.len())
            || data.iter().any(|&extent| extent > i32::MAX as usize)
            || (!data.contains(&0) && bhwc(data).is_none())
        {
            return None;
        }
        let mut axis = -1;
        let mut largest = true;
        let mut k_attr = None;
        for (name, attr) in &node.attributes {
            let value = attr.as_int()?;
            match name.as_str() {
                "axis" => axis = value,
                "k" if opset < 10 => k_attr = usize::try_from(value).ok(),
                "largest" if opset >= 11 && matches!(value, 0 | 1) => largest = value == 1,
                "sorted" if opset >= 11 && matches!(value, 0 | 1) => {}
                _ => return None,
            }
        }
        let axis = normalize_axes(&[axis], data.len()).ok()?[0];
        let extent = data[axis];
        if extent == 0 {
            return None;
        }
        let k = if opset < 10 {
            KSource::Attribute(k_attr.filter(|k| (1..=extent).contains(k))?)
        } else {
            KSource::Input
        };
        let elements = if data.contains(&0) {
            0
        } else {
            data.iter().product()
        };
        Some(Self {
            axis,
            largest,
            k,
            elements,
        })
    }

    pub(super) fn supports(&self, node: &Node, opset: u64, dtypes: &[DataType]) -> bool {
        let Some((&data, trailing)) = dtypes.split_first() else {
            return false;
        };
        Self::storage(data).is_some()
            && (!data.is_int() || opset >= 11)
            && self
                .elements
                .checked_mul(data.byte_size())
                .is_some_and(|bytes| bytes.div_ceil(4) <= (i32::MAX - 3) as usize)
            && onnx_runtime_ir::topk::validate_bfloat16_opset(node, opset, data).is_ok()
            && match self.k {
                KSource::Input => trailing == [DataType::Int64],
                KSource::Attribute(_) => trailing.is_empty(),
            }
    }

    fn storage(dtype: DataType) -> Option<i32> {
        Some(match dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            DataType::BFloat16 => 2,
            DataType::Int32 => 3,
            DataType::Uint32 => 4,
            DataType::Int64 => 5,
            DataType::Uint64 => 6,
            DataType::Int16 => 7,
            DataType::Uint16 => 8,
            DataType::Int8 => 9,
            DataType::Uint8 => 10,
            DataType::Float64 => 11,
            _ => return None,
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>, shape: &[usize]) -> Box<dyn Kernel> {
        Box::new(TopKKernel {
            backend,
            spec: self,
            input: shape.to_vec(),
            graph: Mutex::new(None),
        })
    }
}

struct TopKKernel {
    backend: Arc<Backend>,
    spec: TopK,
    input: Vec<usize>,
    graph: Mutex<Option<((usize, i32), DeviceGraph)>>,
}

impl Kernel for TopKKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let malformed = || {
            EpError::KernelFailed(
                "ML Drift TopK needs matching dense host floating-point or integer data and values, INT64 indices, and a one-element INT64 K for opset 10 or newer".into()
            )
        };
        let [values, indices] = outputs else {
            return Err(malformed());
        };
        let dense = |view: &TensorView| {
            view.device.is_host_accessible() && view.is_contiguous() && !view.is_absent()
        };
        let (input, requested) = match (&self.spec.k, inputs) {
            (KSource::Attribute(k), [input]) => (input, *k as i64),
            (KSource::Input, [input, k]) => {
                if k.dtype != DataType::Int64 || k.shape != [1] || !dense(k) {
                    return Err(malformed());
                }
                k.validate()?;
                // SAFETY: the validated K view contains one live INT64 element.
                (input, unsafe { k.data_ptr::<i64>().read_unaligned() })
            }
            _ => return Err(malformed()),
        };
        let storage = TopK::storage(input.dtype).ok_or_else(malformed)?;
        if input.shape != self.input || !dense(input) {
            return Err(malformed());
        }
        let extent = self.input[self.spec.axis];
        let k = usize::try_from(requested)
            .ok()
            .filter(|&k| (1..=extent).contains(&k))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift TopK requires K in 1..={extent}, got {requested}"
                ))
            })?;
        let mut shape = self.input.clone();
        shape[self.spec.axis] = k;
        let index_ptr = indices.data_ptr_mut::<i64>();
        if values.shape != shape
            || indices.shape != shape
            || values.dtype != input.dtype
            || indices.dtype != DataType::Int64
            || !values.device.is_host_accessible()
            || !indices.device.is_host_accessible()
            || !values.is_contiguous()
            || !indices.is_contiguous()
            || values.is_absent()
            || indices.is_absent()
            || !index_ptr.is_aligned()
        {
            return Err(malformed());
        }
        input.validate()?;
        values.validate()?;
        indices.validate()?;
        if shape.contains(&0) {
            return Ok(());
        }

        let key = (k, storage);
        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift TopK compiled graph lock is poisoned".into())
        })?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let dims = bhwc(&self.input).ok_or_else(malformed)?;
                let handle = compile(
                    &self.backend.builder_api,
                    dims,
                    4 - self.input.len() + self.spec.axis,
                    k as i32,
                    self.spec.largest,
                    input.dtype,
                )?;
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };

        let mut wire_indices = vec![0i32; shape.iter().product()];
        let mut error = [0; 1024];
        // SAFETY: validation established the live, disjoint dense ports and lengths.
        // Word staging pads the final odd FP16/BF16 element without changing its bits.
        unsafe {
            let source = std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size());
            with_word_buffers(
                source,
                values.data_ptr_mut::<u8>(),
                values.byte_size(),
                |src, dst| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [src.cast()].as_ptr(),
                        [dst.cast(), wire_indices.as_mut_ptr().cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute TopK", &error))
                    }
                },
            )?;
            let indices = std::slice::from_raw_parts_mut(index_ptr, wire_indices.len());
            for (slot, index) in indices.iter_mut().zip(wire_indices) {
                *slot = i64::from(index);
            }
        }
        Ok(())
    }
}

const PACK_START: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.output.Slices()) return;
  int4 result = args.output::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
"#;

const UNPACK: &str = r#"
    int word = index / args.per_word;
    uint bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint mask = (1u << ucl::Convert<uint>(args.value_bits)) - 1u;
    uint shift = ucl::Convert<uint>(args.value_bits * (index % args.per_word));
    result[lane] = ucl::Convert<int>((bits >> shift) & mask);
"#;

const PACK: &str = r#"
    uint bits = 0u;
    for (int part = 0; part < args.per_word; ++part) {
      int element = index * args.per_word + part;
      if (element < args.elements) {
        int payload = args.src.Read(0, 0, element / 4)[element % 4];
        bits |= ucl::Convert<uint>(payload) << ucl::Convert<uint>(args.value_bits * part);
      }
    }
    result[lane] = ucl::Reinterpret<uint, int>(bits);
"#;

const PACK_FINISH: &str = r#"
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const SELECT_START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / args.src.Batch();
  int b = linear % args.src.Batch();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.src.Width() || y >= args.src.Height()) return;
  uint previous_key = 0u;
  uint previous_low = 0u;
  int previous_index = -1;
  for (int out_slice = 0; out_slice < args.values.Slices(); ++out_slice) {
    args.values::type values = args.values::zero_value;
    args.indices::type indices;
"#;

const SELECT_LANES: &str = r#"
    for (int lane = 0; lane < 4; ++lane) {
      indices[lane] = 0;
      if (out_slice * 4 + lane < args.values.Channels()) {
        uint best_key = 0u;
        uint best_low = 0u;
        int best_index = -1;
        uint best_payload = 0u;
"#;

const SELECT_READ: &str = r#"
        for (int in_slice = 0; in_slice < args.src.Slices(); ++in_slice) {
          args.src::type source_lanes = args.src.Read(x, y, in_slice, b);
"#;

const SELECT_CANDIDATE: &str = r#"
          for (int in_lane = 0; in_lane < 4; ++in_lane) {
            int index = in_slice * 4 + in_lane;
            if (index < args.src.Channels()) {
"#;

const WIDE_KEY: &str = r#"
              uint upper_payload = ucl::Reinterpret<int, uint>(source_upper[in_lane]);
              uint key = upper_payload;
              uint low = payload;
"#;

const DOUBLE_KEY: &str = r#"
              uint magnitude = upper_payload & 0x7fffffffu;
              uint infinity = ucl::Convert<uint>(args.infinity_payload);
              bool nan = magnitude > infinity || (magnitude == infinity && payload != 0u);
              bool zero = magnitude == 0u && payload == 0u;
              bool negative = !zero && (upper_payload & 0x80000000u) != 0u;
              key = negative ? ~upper_payload : magnitude ^ 0x80000000u;
              if (negative) low = ~low;
"#;

const NARROW_FLOAT_KEY: &str = r#"
              uint magnitude = payload & 32767u;
              uint order_bits = magnitude == 0u ? 0u : payload << 16u;
"#;

const FLOAT_ORDER: &str = r#"
              key = order_bits ^ 0x80000000u;
              if ((order_bits & 0x80000000u) != 0u) key = ~order_bits;
"#;

const SELECT_WINNER: &str = r#"
              bool after_previous = previous_index < 0 || key < previous_key ||
                  (key == previous_key && (low < previous_low ||
                      (low == previous_low && index > previous_index)));
              bool beats_best = best_index < 0 || key > best_key ||
                  (key == best_key && low > best_low);
              if (after_previous && beats_best) {
                best_key = key;
                best_low = low;
                best_index = index;
                best_payload = payload;
"#;

const SELECT_COMMIT: &str = r#"
              }
            }
          }
        }
        previous_key = best_key;
        previous_low = best_low;
        previous_index = best_index;
"#;

const SELECT_FINISH: &str = r#"
        indices[lane] = best_index;
      }
    }
    args.values.Write(values, x, y, out_slice, b);
    args.indices.Write(indices, x, y, out_slice, b);
"#;

fn compile(
    api: &Api,
    shape: [i32; 4],
    axis: usize,
    k: i32,
    largest: bool,
    dtype: DataType,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let mut builder = Builder::new(api)?;
    let width = dtype.byte_size();
    let elements = shape.iter().product::<i32>();
    let output_elements = elements / shape[axis] * k;
    let scalar = if dtype == DataType::Float32 {
        ffi::NXRT_DRIFT_FFI_F32
    } else {
        ffi::NXRT_DRIFT_FFI_I32
    };
    let (input, upper) = match width {
        1 | 2 => {
            let words = (elements as usize * width).div_ceil(4) as i32;
            let input = builder.word_input([1, 1, 1, words])?;
            let unpacked = payloads(&mut builder, input, elements, width, true)?;
            (builder.reshape(unpacked, shape)?, None)
        }
        8 => {
            let input = builder.word_input([1, 1, 1, elements * 2])?;
            let pairs = builder.reshape(input, [1, 1, elements, 2])?;
            let mut word = |lane| {
                let half =
                    builder.slice_value(pairs, [1, 1, elements, 1], [0, 0, 0, lane, 1, 1, 1, 1])?;
                builder.reshape(half, shape)
            };
            (word(0)?, Some(word(1)?))
        }
        _ if scalar == ffi::NXRT_DRIFT_FFI_F32 => (builder.float_input(shape)?, None),
        _ => (builder.word_input(shape)?, None),
    };
    let mut perm = [0, 1, 2, 3];
    perm.swap(axis, 3);
    let transpose = |builder: &mut Builder<'_>, value: Value| {
        if axis == 3 {
            Ok(value)
        } else {
            let shape = value.shape();
            builder.transpose(value, perm, perm.map(|dim| shape[dim as usize]))
        }
    };
    let source = transpose(&mut builder, input)?;
    let [b, h, w, _] = source.shape();
    let selected = [b, h, w, k];
    let descriptor = |name: &'static std::ffi::CStr, scalar| ffi::NxrtDriftShaderOutputV1 {
        name: name.as_ptr(),
        tensor: ffi::NxrtDriftTensorDesc {
            bhwc: selected,
            scalar,
        },
    };
    let mut inputs = vec![(c"src", source)];
    let mut outputs = vec![
        descriptor(c"values", scalar),
        descriptor(c"indices", ffi::NXRT_DRIFT_FFI_I32),
    ];
    if let Some(upper) = upper {
        inputs.push((c"src_upper", transpose(&mut builder, upper)?));
        outputs.push(descriptor(c"upper", ffi::NXRT_DRIFT_FFI_I32));
    }
    let shader = selection_source(dtype, largest);
    let result = builder.shader(&inputs, &outputs, Some([w * b, h, 1]), [0; 3], &shader)?;
    let [values, indices, rest @ ..] = result.as_slice() else {
        return Err(EpError::KernelFailed(
            "ML Drift TopK shader must emit values and indices".into(),
        ));
    };
    let values = transpose(&mut builder, *values)?;
    let indices = transpose(&mut builder, *indices)?;
    let values = if width < 4 {
        let flat = builder.reshape(values, [1, 1, 1, output_elements])?;
        payloads(&mut builder, flat, output_elements, width, false)?
    } else if let [upper] = rest {
        let upper = transpose(&mut builder, *upper)?;
        let low = builder.reshape(values, [1, 1, output_elements, 1])?;
        let high = builder.reshape(upper, [1, 1, output_elements, 1])?;
        let words = builder.concat(&[low, high], [1, 1, output_elements, 2], 3)?;
        builder.reshape(words, [1, 1, 1, output_elements * 2])?
    } else {
        values
    };
    builder.finish(&[values, indices])
}

fn payloads(
    builder: &mut Builder<'_>,
    input: Value,
    elements: i32,
    bytes: usize,
    expand: bool,
) -> Result<Value> {
    let per_word = 4 / bytes;
    let lanes = if expand {
        elements
    } else {
        (elements as usize).div_ceil(per_word) as i32
    };
    let grid = word_grid(lanes as usize);
    let source = [PACK_START, if expand { UNPACK } else { PACK }, PACK_FINISH]
        .concat()
        .replace("args.grid_x", &grid[0].to_string())
        .replace("args.grid_y", &grid[1].to_string())
        .replace("args.per_word", &per_word.to_string())
        .replace("args.elements", &elements.to_string())
        .replace("args.value_bits", &(bytes * 8).to_string());
    builder.named_word_shader([(c"src", input)], [1, 1, 1, lanes], Some(grid), &source)
}

fn selection_source(dtype: DataType, largest: bool) -> String {
    let bytes = dtype.byte_size();
    let wide = bytes == 8;
    let fp32 = dtype == DataType::Float32;
    let fp64 = dtype == DataType::Float64;
    let infinity = match dtype {
        DataType::Float16 => 0x7c00,
        DataType::BFloat16 => 0x7f80,
        DataType::Float64 => 0x7ff00000,
        _ => 0,
    };
    let signed = matches!(
        dtype,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
    );
    let mut code = String::from(SELECT_START);
    let wide_part = |code: &mut String, part| {
        if wide {
            code.push_str(part);
        }
    };
    wide_part(&mut code, "int4 upper_values = args.upper::zero_value;\n");
    code.push_str(SELECT_LANES);
    wide_part(&mut code, "uint best_upper_payload = 0u;\n");
    code.push_str(SELECT_READ);
    wide_part(
        &mut code,
        "int4 source_upper = args.src_upper.Read(x, y, in_slice, b);\n",
    );
    code.push_str(SELECT_CANDIDATE);
    code.push_str(if fp32 {
        "uint payload = ucl::Reinterpret<float, uint>(source_lanes[in_lane]);\n"
    } else {
        "uint payload = ucl::Reinterpret<int, uint>(source_lanes[in_lane]);\n"
    });
    code.push_str(if wide {
        WIDE_KEY
    } else {
        "uint key = payload;\nuint low = 0u;\n"
    });
    if fp64 {
        code.push_str(DOUBLE_KEY);
    } else if infinity != 0 {
        code.push_str(NARROW_FLOAT_KEY);
    } else if fp32 {
        code.push_str("uint order_bits = payload;\n");
    }
    if !fp64 && (fp32 || infinity != 0) {
        code.push_str(FLOAT_ORDER);
    } else if signed {
        let sign_mask = 1u32 << (bytes.min(4) * 8 - 1);
        code.push_str(&format!("key ^= 0x{sign_mask:08x}u;\n"));
    }
    if !largest {
        code.push_str("key = ~key;\n");
        wide_part(&mut code, "low = ~low;\n");
    }
    if fp64 {
        code.push_str("if (nan) { key = 0u; low = 0u; }\n");
    } else if infinity != 0 {
        code.push_str("if (magnitude > ucl::Convert<uint>(args.infinity_payload)) key = 0u;\n");
    }
    code.push_str(SELECT_WINNER);
    wide_part(&mut code, "best_upper_payload = upper_payload;\n");
    code.push_str(SELECT_COMMIT);
    code.push_str(if fp32 {
        "values[lane] = ucl::Reinterpret<uint, float>(best_payload);\n"
    } else {
        "values[lane] = ucl::Reinterpret<uint, int>(best_payload);\n"
    });
    wide_part(
        &mut code,
        "upper_values[lane] = ucl::Reinterpret<uint, int>(best_upper_payload);\n",
    );
    code.push_str(SELECT_FINISH);
    wide_part(
        &mut code,
        "args.upper.Write(upper_values, x, y, out_slice, b);\n",
    );
    code.push_str("  }\n}\n");
    code.replace("args.infinity_payload", &infinity.to_string())
}
