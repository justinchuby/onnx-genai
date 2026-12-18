use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node, Shape, squeeze::normalize_axes};

use mldrift_sys::v5 as ffi;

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
    rank: usize,
}

impl TopK {
    pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Option<Self> {
        if node.op_type != "TopK"
            || !node.is_default_domain()
            || opset == 0
            || !(1..=4).contains(&rank)
            || !matches!(node.outputs(), [Some(_), Some(_)])
            || !matches!(
                (opset < 10, node.inputs()),
                (true, [Some(_)]) | (false, [Some(_), Some(_)])
            )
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
        let axis = normalize_axes(&[axis], rank).ok()?[0];
        let k = if opset < 10 {
            KSource::Attribute(k_attr.filter(|&k| k != 0)?)
        } else {
            KSource::Input
        };
        Some(Self {
            axis,
            largest,
            k,
            rank,
        })
    }

    pub(super) fn supports(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> bool {
        let ([shape, tail @ ..], [data, trailing @ ..]) = (shapes, dtypes) else {
            return false;
        };
        if shape.len() != self.rank
            || Self::storage(*data).is_none()
            || (data.is_int() && opset < 11)
            || nxrt_ir::topk::validate_bfloat16_opset(node, opset, *data).is_err()
        {
            return false;
        }
        match self.k {
            KSource::Input => {
                trailing == [DataType::Int64]
                    && matches!(tail, [k] if k.len() == 1 && k[0].as_static().is_none_or(|size| size == 1))
            }
            KSource::Attribute(k) => {
                tail.is_empty()
                    && trailing.is_empty()
                    && shape[self.axis]
                        .as_static()
                        .is_none_or(|extent| k <= extent)
            }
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

    pub(crate) fn graph_k(&self, k: Option<i64>, channels: Option<usize>) -> Result<usize> {
        let requested = match self.k {
            KSource::Attribute(k) => Some(k),
            KSource::Input => k.and_then(|k| usize::try_from(k).ok()),
        };
        requested
            .filter(|&k| {
                self.axis + 1 == self.rank
                    && (1..=i32::MAX as usize / 2).contains(&k)
                    && channels.is_none_or(|channels| k <= channels)
            })
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "whole-graph TopK requires the last axis and positive constant K within its channel and paired-index limits"
                        .into(),
                )
            })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        input: &crate::drift::builder::Value,
        shape: &[usize],
        k: Option<i64>,
        expected: &[usize],
        constant_tail_start: Option<usize>,
        subgroup: bool,
    ) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
        use crate::drift::builder::{Scalar, Tensor};
        let [b, h, w, channels] = input.shape();
        let requested = self.graph_k(k, Some(channels as usize))?;
        if shape.len() != self.rank {
            return Err(EpError::KernelFailed(
                "whole-graph TopK input rank differs from its parsed rank".into(),
            ));
        }
        let mut result_shape = shape.to_vec();
        result_shape[self.axis] = requested;
        if result_shape != expected {
            return Err(EpError::KernelFailed(
                "whole-graph TopK output must match the input shape with the last extent replaced by K".into(),
            ));
        }
        let k = requested as i32;
        let values = Tensor::new([b, h, w, k], Scalar::F32)?;
        let indices = Tensor::new([b, h, w, k * 2], Scalar::I32)?;
        if subgroup
            && [b, h, w] == [1; 3]
            && channels == 256
            && requested <= 16
            && constant_tail_start.is_none()
            && builder.supports_x_workgroup(32)?
        {
            let source = subgroup_selection_source(self.largest, k);
            // SAFETY: one 32-lane subgroup covers all 256 channels. Lane 0
            // writes each bounded slice, with the same i64 layout as below.
            let pair = unsafe {
                builder.shader(
                    &source,
                    &[(c"src", input)],
                    &[(c"values", values), (c"indices", indices)],
                    Some([32, 1, 1]),
                    Some([32, 1, 1]),
                )
            }?;
            return Ok((pair[0].clone(), pair[1].clone()));
        }
        const SORT_THREADS: u32 = 128;
        let eff_channels = constant_tail_start.map_or(channels, |start| {
            (start as i32).saturating_add(k).min(channels)
        });
        if subgroup
            && b == 1
            && h == 1
            && w <= 16
            && eff_channels >= 4096
            && (4..=1024).contains(&requested)
            && k % 4 == 0
            && constant_tail_start.is_none_or(|start| start >= 64)
            && builder.supports_x_workgroup(SORT_THREADS)?
        {
            let slot_k = (k as u32).next_power_of_two().max(64);
            let max_splits = (eff_channels as u32) / (slot_k * 2);
            let target_splits = if w == 1 {
                if eff_channels >= 65_536 { 128 } else { 64 }
            } else {
                16
            };
            let splits = target_splits.min(max_splits);
            if splits >= 2
                && (w as u32)
                    .checked_mul(splits)
                    .is_some_and(|wg| wg <= u32::MAX / SORT_THREADS)
            {
                let (stage1, stage2_opt, stage_final) = if w == 1 && splits >= 32 {
                    // 3-stage tree reduction (splits -> mid_splits -> 1) cuts
                    // single-workgroup sequential merges by ~4-6x at 768K..1M.
                    let mid_splits = 8u32;
                    let (s1, smid, sfin) = workgroup_tree_topk_sources(
                        self.largest,
                        k,
                        eff_channels,
                        slot_k,
                        splits,
                        mid_splits,
                        SORT_THREADS,
                    );
                    (s1, Some((mid_splits, smid)), sfin)
                } else {
                    let (s1, s2) = workgroup_split_topk_sources(
                        self.largest,
                        k,
                        eff_channels,
                        slot_k,
                        splits,
                        SORT_THREADS,
                    );
                    (s1, None, s2)
                };
                let part_desc = Tensor::new([1, splits as i32, w, slot_k as i32], Scalar::I32)?;
                // SAFETY: each (row, split) workgroup owns a disjoint 4-aligned slice
                // of `src` and writes its sorted top-`slot_k` ordered keys and global indices.
                let partials = unsafe {
                    builder.shader(
                        &stage1,
                        &[(c"src", input)],
                        &[(c"part_keys", part_desc), (c"part_idx", part_desc)],
                        Some([w as u32 * splits * SORT_THREADS, 1, 1]),
                        Some([SORT_THREADS, 1, 1]),
                    )
                }?;
                let (final_keys, final_idx) = if let Some((mid_splits, smid)) = stage2_opt {
                    let mid_desc =
                        Tensor::new([1, mid_splits as i32, w, slot_k as i32], Scalar::I32)?;
                    // SAFETY: each mid-level workgroup merges a disjoint group of
                    // `splits / mid_splits` pre-sorted Stage-1 candidate blocks.
                    let mids = unsafe {
                        builder.shader(
                            &smid,
                            &[(c"part_keys", &partials[0]), (c"part_idx", &partials[1])],
                            &[(c"mid_keys", mid_desc), (c"mid_idx", mid_desc)],
                            Some([w as u32 * mid_splits * SORT_THREADS, 1, 1]),
                            Some([SORT_THREADS, 1, 1]),
                        )
                    }?;
                    (mids[0].clone(), mids[1].clone())
                } else {
                    (partials[0].clone(), partials[1].clone())
                };
                // SAFETY: one workgroup per row merges the pre-sorted candidate
                // blocks and writes exact tie-broken (values, indices).
                let pair = unsafe {
                    builder.shader(
                        &stage_final,
                        &[
                            (c"src", input),
                            (c"part_keys", &final_keys),
                            (c"part_idx", &final_idx),
                        ],
                        &[(c"values", values), (c"indices", indices)],
                        Some([w as u32 * SORT_THREADS, 1, 1]),
                        Some([SORT_THREADS, 1, 1]),
                    )
                }?;
                return Ok((pair[0].clone(), pair[1].clone()));
            }
        }
        if subgroup
            && b == 1
            && channels >= 512
            && (w as u32) <= u32::MAX / SORT_THREADS
            && requested >= 64
            && (channels <= 2048 || requested <= 1024)
            && constant_tail_start.is_none_or(|start| start >= 64)
            && builder.supports_x_workgroup(SORT_THREADS)?
        {
            let source = if channels <= 2048 {
                workgroup_selection_source(
                    self.largest,
                    k,
                    channels,
                    SORT_THREADS,
                    constant_tail_start,
                )
            } else {
                workgroup_rolling_selection_source(
                    self.largest,
                    k,
                    channels,
                    SORT_THREADS,
                    constant_tail_start,
                )
            };
            // SAFETY: a group owns one output row. Pairing makes each sort
            // stage disjoint, and barriers separate read/write stages.
            let pair = unsafe {
                builder.shader(
                    &source,
                    &[(c"src", input)],
                    &[(c"values", values), (c"indices", indices)],
                    Some([w as u32 * SORT_THREADS, h as u32, 1]),
                    Some([SORT_THREADS, 1, 1]),
                )
            }?;
            return Ok((pair[0].clone(), pair[1].clone()));
        }
        // The selection shader computes i32 indices in registers. Write each
        // pair with a zero upper word to match the graph's INT64 storage.
        let mut source = selection_source(DataType::Float32, self.largest);
        if let Some(start) = constant_tail_start {
            // A constant suffix contributes at most one contender per rank.
            // Its earliest eligible index has the same key as the remaining
            // suffix and wins every tie against those later indices.
            source = source
                .replace(
                    "in_slice < args.src.Slices()",
                    &format!("in_slice <= {start} / 4"),
                )
                .replace(
                    "if (index < args.src.Channels()) {",
                    &format!(
                        "bool eligible = index <= {start};\n\
                         if (index == {start}) index = max(index, previous_index + 1);\n\
                         if (eligible && index < args.src.Channels()) {{"
                    ),
                );
        }
        let source = source.replace(
            "args.indices.Write(indices, x, y, out_slice, b);",
            r#"int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    low.x = indices.x;
    low.z = indices.y;
    high.x = indices.z;
    high.z = indices.w;
    args.indices.Write(low, x, y, out_slice * 2, b);
    if (out_slice * 2 + 1 < args.indices.Slices()) {
      args.indices.Write(high, x, y, out_slice * 2 + 1, b);
    }"#,
        );
        // SAFETY: the selection loops are bounded by the checked input and
        // output channel counts. Every thread owns one row in both outputs.
        let pair = unsafe {
            builder.shader(
                &source,
                &[(c"src", input)],
                &[(c"values", values), (c"indices", indices)],
                Some([w as u32 * b as u32, h as u32, 1]),
                None,
            )
        }?;
        Ok((pair[0].clone(), pair[1].clone()))
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(TopKKernel {
            backend,
            spec: self,
            graph: Mutex::new(None),
        })
    }
}

type CompiledTopK = ((usize, i32, [i32; 4]), DeviceGraph);

struct TopKKernel {
    backend: Arc<Backend>,
    spec: TopK,
    graph: Mutex<Option<CompiledTopK>>,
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
        if input.shape.len() != self.spec.rank || !dense(input) {
            return Err(malformed());
        }
        let extent = input.shape[self.spec.axis];
        let k = usize::try_from(requested)
            .ok()
            .filter(|&k| (1..=extent).contains(&k))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift TopK requires K in 1..={extent}, got {requested}"
                ))
            })?;
        let mut shape = input.shape.to_vec();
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

        let dims = bhwc(input.shape).ok_or_else(malformed)?;
        let key = (k, storage, dims);
        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift TopK compiled graph lock is poisoned".into())
        })?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let handle = compile(
                    &self.backend.builder_api,
                    dims,
                    4 - self.spec.rank + self.spec.axis,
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
                    let status = graph.handle.run(
                        &[src.cast()],
                        &[dst.cast(), wire_indices.as_mut_ptr().cast()],
                        &mut error,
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
) -> Result<crate::drift::HostExecutable> {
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

fn subgroup_selection_source(largest: bool, k: i32) -> String {
    let invert = if largest { "" } else { "key = ~key;" };
    let mut reduce = String::new();
    for distance in [16, 8, 4, 2, 1] {
        reduce.push_str(&format!(
            r#"
      uint other_key_{distance} = ucl::SubGroupShuffleDown(best_key, {distance}u);
      int other_index_{distance} = ucl::SubGroupShuffleDown(best_index, {distance}u);
      if (lane + {distance} < 32 &&
          (other_key_{distance} > best_key ||
           (other_key_{distance} == best_key && other_index_{distance} < best_index))) {{
        best_key = other_key_{distance};
        best_index = other_index_{distance};
      }}
"#
        ));
    }
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  uint keys[8];
  for (int group = 0; group < 2; ++group) {{
    float4 source = args.src.Read(0, 0, lane + group * 32);
    for (int part = 0; part < 4; ++part) {{
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(source[part]);
      {FLOAT_ORDER}
      {invert}
      keys[group * 4 + part] = key;
    }}
  }}
  uint previous_key = 0u;
  int previous_index = -1;
  for (int slice = 0; slice < args.values.Slices(); ++slice) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int out_lane = 0; out_lane < 4; ++out_lane) {{
      if (slice * 4 + out_lane >= {k}) break;
      uint best_key = 0u;
      int best_index = 256;
      for (int part = 0; part < 8; ++part) {{
        uint key = keys[part];
        int index = lane * 4 + part % 4 + part / 4 * 128;
        bool after_previous = previous_index < 0 || key < previous_key ||
            (key == previous_key && index > previous_index);
        if (after_previous && (key > best_key || (key == best_key && index < best_index))) {{
          best_key = key;
          best_index = index;
        }}
      }}
      {reduce}
      previous_key = ucl::SubGroupBroadcast(best_key, 0u);
      previous_index = ucl::SubGroupBroadcast(best_index, 0u);
      if (lane == 0) {{
        values[out_lane] = args.src.Read(0, 0, previous_index / 4)[previous_index % 4];
        if (out_lane < 2) low[out_lane * 2] = previous_index;
        else high[(out_lane - 2) * 2] = previous_index;
      }}
    }}
    if (lane == 0) {{
      args.values.Write(values, 0, 0, slice);
      args.indices.Write(low, 0, 0, slice * 2);
      if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, 0, 0, slice * 2 + 1);
    }}
  }}
}}
"#
    )
}

fn workgroup_rolling_selection_source(
    largest: bool,
    k: i32,
    channels: i32,
    threads: u32,
    constant_tail_start: Option<usize>,
) -> String {
    let slot_k = (k as u32).next_power_of_two().max(64);
    let buf_slots = slot_k * 2;
    let invert = if largest { "" } else { "key = ~key;" };
    let (prefix_setup, find_tail, read_index) = if let Some(tail) = constant_tail_start {
        let setup = format!(
            r#"
  threadgroup int ends[{threads}];
  uint tail_payload = ucl::Reinterpret<float, uint>(args.src.Read(x, y, {tail} / 4)[{tail} % 4]);
  int prefix_end = 0;
  for (int slice = local; slice < args.src.Slices(); slice += {threads}) {{
    float4 payload = args.src.Read(x, y, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = slice * 4 + lane;
      if (index < {channels} && ucl::Reinterpret<float, uint>(payload[lane]) != tail_payload) {{
        prefix_end = max(prefix_end, index + 1);
      }}
    }}
  }}
  ends[local] = prefix_end;
  ucl::SyncThreads<WorkGroup, Local>();
  for (int stride = {threads} / 2; stride > 0; stride /= 2) {{
    if (local < stride) ends[local] = max(ends[local], ends[local + stride]);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int limit = ends[0];
"#
        );
        let find = format!(
            r#"
  uint key;
  uint order_bits = tail_payload;
  {FLOAT_ORDER}
  {invert}
  int kept = min(limit, {slot_k});
  int before_tail = 0;
  int end = kept;
  while (before_tail < end) {{
    int mid = (before_tail + end) / 2;
    if (keys[mid] >= key) before_tail = mid + 1;
    else end = mid;
  }}
"#
        );
        let read = format!(
            r#"
      int index;
      if (rank < before_tail) index = indices[rank];
      else if (rank < before_tail + {channels} - limit) index = limit + rank - before_tail;
      else index = indices[rank - ({channels} - limit)];
"#
        );
        (setup, find, read)
    } else {
        (
            format!("  int limit = {channels};\n"),
            String::new(),
            "int index = indices[rank];".to_owned(),
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  int local = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<0>() / {threads};
  int y = ucl::GetGlobalId<1>();
  if (x >= args.src.Width() || y >= args.src.Height()) return;
  {prefix_setup}
  // Load chunk 0 ([0..slot_k]) and bitonic-sort descending.
  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    float4 payload = (slice * 4 < limit) ? args.src.Read(x, y, slice) : ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = slice * 4 + lane;
      bool valid = index < limit;
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
      {FLOAT_ORDER}
      {invert}
      keys[index] = valid ? key : 0u;
      indices[index] = valid ? index : {channels};
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (limit > 1) {{
    for (int width = 2; width <= {slot_k}; width *= 2) {{
      for (int stride = width / 2; stride > 0; stride /= 2) {{
        for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
          int left = pair + (pair / stride) * stride;
          int right = left + stride;
          uint a = keys[left];
          uint b = keys[right];
          int ia = indices[left];
          int ib = indices[right];
          bool right_wins = b > a || (b == a && ib < ia);
          bool descending = (left & width) == 0;
          if (right_wins == descending) {{
            keys[left] = b;
            keys[right] = a;
            indices[left] = ib;
            indices[right] = ia;
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
    }}
  }}
  // Stream each remaining slot_k chunk: sort ascending into [slot_k..2*slot_k],
  // then bitonic-merge top slot_k back into [0..slot_k] descending.
  threadgroup int tg_hit[4];
  int sg = local >> 5;
  int sg_lane = local & 31;
  for (int base = {slot_k}; base < limit; base += {slot_k}) {{
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    int hit = 0;
    int base_slice = base / 4;
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int idx0 = base + slice * 4;
      float4 payload = (idx0 < limit) ? args.src.Read(x, y, base_slice + slice) : ucl::Init<float4>(0.0f);
      for (int lane = 0; lane < 4; ++lane) {{
        int index = idx0 + lane;
        bool valid = index < limit;
        uint key;
        uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
        {FLOAT_ORDER}
        {invert}
        int dst = {slot_k} + slice * 4 + lane;
        keys[dst] = valid ? key : 0u;
        indices[dst] = valid ? index : {channels};
        if (valid && (key > thresh_k || (key == thresh_k && index < thresh_i))) hit = 1;
      }}
    }}
    int sg_h = simd_max(hit);
    if (sg_lane == 0) tg_hit[sg] = sg_h;
    ucl::SyncThreads<WorkGroup, Local>();
    if ((tg_hit[0] | tg_hit[1] | tg_hit[2] | tg_hit[3]) == 0) {{
      ucl::SyncThreads<WorkGroup, Local>();
      continue;
    }}
    for (int width = 2; width <= {slot_k}; width *= 2) {{
      for (int stride = width / 2; stride > 0; stride /= 2) {{
        for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
          int lp = pair + (pair / stride) * stride;
          int left = {slot_k} + lp;
          int right = left + stride;
          uint a = keys[left];
          uint b = keys[right];
          int ia = indices[left];
          int ib = indices[right];
          bool right_wins = b > a || (b == a && ib < ia);
          bool descending = (lp & width) != 0;
          if (right_wins == descending) {{
            keys[left] = b;
            keys[right] = a;
            indices[left] = ib;
            indices[right] = ia;
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
    }}
    // Bitonic merge step 1 (stride = slot_k): keep winners in [0..slot_k].
    for (int j = local; j < {slot_k}; j += {threads}) {{
      uint a = keys[j];
      uint b = keys[{slot_k} + j];
      int ia = indices[j];
      int ib = indices[{slot_k} + j];
      if (b > a || (b == a && ib < ia)) {{
        keys[j] = b;
        indices[j] = ib;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    // Bitonic merge step 2: restore [0..slot_k] to descending order.
    for (int stride = {slot_k} / 2; stride > 0; stride /= 2) {{
      for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
        int left = pair + (pair / stride) * stride;
        int right = left + stride;
        uint a = keys[left];
        uint b = keys[right];
        int ia = indices[left];
        int ib = indices[right];
        if (b > a || (b == a && ib < ia)) {{
          keys[left] = b;
          keys[right] = a;
          indices[left] = ib;
          indices[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  {find_tail}
  for (int slice = local; slice < args.values.Slices(); slice += {threads}) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      if (rank >= {k}) break;
      {read_index}
      values[lane] = args.src.Read(x, y, index / 4)[index % 4];
      if (lane < 2) low[lane * 2] = index;
      else high[(lane - 2) * 2] = index;
    }}
    args.values.Write(values, x, y, slice);
    args.indices.Write(low, x, y, slice * 2);
    if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, x, y, slice * 2 + 1);
  }}
}}
"#
    )
}

/// Two-stage parallel Split-TopK for large channel extents (`4K..262K`):
/// Stage 1 distributes `splits` workgroups per row across GPU cores, each
/// producing its sorted top-`slot_k` ordered keys and global indices.
/// Stage 2 merges the `splits` pre-sorted blocks with O(1) whole-block
/// threshold pruning and zero inner sorts.
fn workgroup_split_topk_sources(
    largest: bool,
    k: i32,
    channels: i32,
    slot_k: u32,
    splits: u32,
    threads: u32,
) -> (String, String) {
    let buf_slots = slot_k * 2;
    let invert = if largest { "" } else { "key = ~key;" };
    let total_slices = (channels + 3) / 4;
    let slices_per_split = (total_slices + splits as i32 - 1) / splits as i32;

    let stage1 = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  threadgroup int tg_hit[4];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int sg_lane = local & 31;
  int wg = ucl::GetGlobalId<0>() / {threads};
  int x = wg / {splits};
  int sp = wg % {splits};
  if (x >= args.src.Width()) return;

  int s_start = sp * {slices_per_split};
  int s_end = min(s_start + {slices_per_split}, {total_slices});
  int c_start = s_start * 4;
  int c_end = min(s_end * 4, {channels});
  int len = max(0, c_end - c_start);

  // Load first slot_k elements from [c_start..c_end) and bitonic-sort descending.
  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int idx0 = c_start + slice * 4;
    float4 payload = (idx0 < c_end) ? args.src.Read(x, 0, s_start + slice) : ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = idx0 + lane;
      bool valid = index < c_end;
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
      {FLOAT_ORDER}
      {invert}
      int dst = slice * 4 + lane;
      keys[dst] = valid ? key : 0u;
      indices[dst] = valid ? index : {channels};
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (len > 1) {{
    for (int width = 2; width <= {slot_k}; width *= 2) {{
      for (int stride = width / 2; stride > 0; stride /= 2) {{
        for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
          int left = pair + (pair / stride) * stride;
          int right = left + stride;
          uint a = keys[left];
          uint b = keys[right];
          int ia = indices[left];
          int ib = indices[right];
          bool right_wins = b > a || (b == a && ib < ia);
          bool descending = (left & width) == 0;
          if (right_wins == descending) {{
            keys[left] = b;
            keys[right] = a;
            indices[left] = ib;
            indices[right] = ia;
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
    }}
  }}

  // Stream remaining slot_k chunks within [c_start..c_end).
  for (int base = c_start + {slot_k}; base < c_end; base += {slot_k}) {{
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    int hit = 0;
    int base_slice = base / 4;
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int idx0 = base + slice * 4;
      float4 payload = (idx0 < c_end) ? args.src.Read(x, 0, base_slice + slice) : ucl::Init<float4>(0.0f);
      for (int lane = 0; lane < 4; ++lane) {{
        int index = idx0 + lane;
        bool valid = index < c_end;
        uint key;
        uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
        {FLOAT_ORDER}
        {invert}
        int dst = {slot_k} + slice * 4 + lane;
        keys[dst] = valid ? key : 0u;
        indices[dst] = valid ? index : {channels};
        if (valid && (key > thresh_k || (key == thresh_k && index < thresh_i))) hit = 1;
      }}
    }}
    int sg_h = simd_max(hit);
    if (sg_lane == 0) tg_hit[sg] = sg_h;
    ucl::SyncThreads<WorkGroup, Local>();
    if ((tg_hit[0] | tg_hit[1] | tg_hit[2] | tg_hit[3]) == 0) {{
      ucl::SyncThreads<WorkGroup, Local>();
      continue;
    }}
    for (int width = 2; width <= {slot_k}; width *= 2) {{
      for (int stride = width / 2; stride > 0; stride /= 2) {{
        for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
          int lp = pair + (pair / stride) * stride;
          int left = {slot_k} + lp;
          int right = left + stride;
          uint a = keys[left];
          uint b = keys[right];
          int ia = indices[left];
          int ib = indices[right];
          bool right_wins = b > a || (b == a && ib < ia);
          bool descending = (lp & width) != 0;
          if (right_wins == descending) {{
            keys[left] = b;
            keys[right] = a;
            indices[left] = ib;
            indices[right] = ia;
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
    }}
    for (int j = local; j < {slot_k}; j += {threads}) {{
      uint a = keys[j];
      uint b = keys[{slot_k} + j];
      int ia = indices[j];
      int ib = indices[{slot_k} + j];
      if (b > a || (b == a && ib < ia)) {{
        keys[j] = b;
        indices[j] = ib;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    for (int stride = {slot_k} / 2; stride > 0; stride /= 2) {{
      for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
        int left = pair + (pair / stride) * stride;
        int right = left + stride;
        uint a = keys[left];
        uint b = keys[right];
        int ia = indices[left];
        int ib = indices[right];
        if (b > a || (b == a && ib < ia)) {{
          keys[left] = b;
          keys[right] = a;
          indices[left] = ib;
          indices[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}

  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv, iv;
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      kv[lane] = ucl::Reinterpret<uint, int>(keys[rank]);
      iv[lane] = indices[rank];
    }}
    args.part_keys.Write(kv, x, sp, slice);
    args.part_idx.Write(iv, x, sp, slice);
  }}
}}
"#
    );

    let stage2 = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  int local = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<0>() / {threads};
  if (x >= args.src.Width()) return;

  // Load split 0 (already sorted descending) into [0..slot_k].
  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv = args.part_keys.Read(x, 0, slice);
    int4 iv = args.part_idx.Read(x, 0, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      keys[rank] = ucl::Reinterpret<int, uint>(kv[lane]);
      indices[rank] = iv[lane];
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  for (int sp = 1; sp < {splits}; ++sp) {{
    // O(1) whole-block threshold check: split `sp` is pre-sorted descending,
    // so if its best element (rank 0) cannot beat our k-th element, skip it!
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    uint best_k = ucl::Reinterpret<int, uint>(args.part_keys.Read(x, sp, 0).x);
    int best_i = args.part_idx.Read(x, sp, 0).x;
    if (best_i >= {channels} || !(best_k > thresh_k || (best_k == thresh_k && best_i < thresh_i))) {{
      continue;
    }}
    // Load split `sp` reversed into [slot_k..2*slot_k] so it is ascending,
    // forming a valid bitonic sequence with descending [0..slot_k].
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int4 kv = args.part_keys.Read(x, sp, slice);
      int4 iv = args.part_idx.Read(x, sp, slice);
      for (int lane = 0; lane < 4; ++lane) {{
        int rank = slice * 4 + lane;
        int dst = {slot_k} + ({slot_k} - 1 - rank);
        keys[dst] = ucl::Reinterpret<int, uint>(kv[lane]);
        indices[dst] = iv[lane];
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    // Bitonic merge step 1 (stride = slot_k): keep winners in [0..slot_k].
    for (int j = local; j < {slot_k}; j += {threads}) {{
      uint a = keys[j];
      uint b = keys[{slot_k} + j];
      int ia = indices[j];
      int ib = indices[{slot_k} + j];
      if (b > a || (b == a && ib < ia)) {{
        keys[j] = b;
        indices[j] = ib;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    // Bitonic merge step 2: restore [0..slot_k] to descending order.
    for (int stride = {slot_k} / 2; stride > 0; stride /= 2) {{
      for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
        int left = pair + (pair / stride) * stride;
        int right = left + stride;
        uint a = keys[left];
        uint b = keys[right];
        int ia = indices[left];
        int ib = indices[right];
        if (b > a || (b == a && ib < ia)) {{
          keys[left] = b;
          keys[right] = a;
          indices[left] = ib;
          indices[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}

  for (int slice = local; slice < args.values.Slices(); slice += {threads}) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      if (rank >= {k}) break;
      int index = indices[rank];
      values[lane] = args.src.Read(x, 0, index / 4)[index % 4];
      if (lane < 2) low[lane * 2] = index;
      else high[(lane - 2) * 2] = index;
    }}
    args.values.Write(values, x, 0, slice);
    args.indices.Write(low, x, 0, slice * 2);
    if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, x, 0, slice * 2 + 1);
  }}
}}
"#
    );

    (stage1, stage2)
}

/// Three-stage tree Split-TopK (`splits -> mid_splits -> 1`) for ultra-long
/// single-query decode (`768K..1M`): Stage 1 uses up to 128 parallel workgroups,
/// Stage 2a reduces into `mid_splits` (8) sorted blocks in parallel, and
/// Stage 2b merges only `mid_splits` blocks into the final output.
fn workgroup_tree_topk_sources(
    largest: bool,
    k: i32,
    channels: i32,
    slot_k: u32,
    splits: u32,
    mid_splits: u32,
    threads: u32,
) -> (String, String, String) {
    let (stage1, _) = workgroup_split_topk_sources(largest, k, channels, slot_k, splits, threads);
    let (_, stage_final) =
        workgroup_split_topk_sources(largest, k, channels, slot_k, mid_splits, threads);
    let buf_slots = slot_k * 2;
    let per_mid = splits.div_ceil(mid_splits);
    let stage_mid = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  int local = ucl::GetLocalId<0>();
  int wg = ucl::GetGlobalId<0>() / {threads};
  int x = wg / {mid_splits};
  int m = wg % {mid_splits};
  int sp_start = m * {per_mid};
  int sp_end = min(sp_start + {per_mid}, {splits});

  if (sp_start >= sp_end) {{
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      args.mid_keys.Write(ucl::Init<int4>(0), x, m, slice);
      args.mid_idx.Write(ucl::Init<int4>({channels}), x, m, slice);
    }}
    return;
  }}

  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv = args.part_keys.Read(x, sp_start, slice);
    int4 iv = args.part_idx.Read(x, sp_start, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      keys[rank] = ucl::Reinterpret<int, uint>(kv[lane]);
      indices[rank] = iv[lane];
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  for (int sp = sp_start + 1; sp < sp_end; ++sp) {{
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    uint best_k = ucl::Reinterpret<int, uint>(args.part_keys.Read(x, sp, 0).x);
    int best_i = args.part_idx.Read(x, sp, 0).x;
    if (best_i >= {channels} || !(best_k > thresh_k || (best_k == thresh_k && best_i < thresh_i))) {{
      continue;
    }}
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int4 kv = args.part_keys.Read(x, sp, slice);
      int4 iv = args.part_idx.Read(x, sp, slice);
      for (int lane = 0; lane < 4; ++lane) {{
        int rank = slice * 4 + lane;
        int dst = {slot_k} + ({slot_k} - 1 - rank);
        keys[dst] = ucl::Reinterpret<int, uint>(kv[lane]);
        indices[dst] = iv[lane];
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    for (int j = local; j < {slot_k}; j += {threads}) {{
      uint a = keys[j];
      uint b = keys[{slot_k} + j];
      int ia = indices[j];
      int ib = indices[{slot_k} + j];
      if (b > a || (b == a && ib < ia)) {{
        keys[j] = b;
        indices[j] = ib;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    for (int stride = {slot_k} / 2; stride > 0; stride /= 2) {{
      for (int pair = local; pair < {slot_k} / 2; pair += {threads}) {{
        int left = pair + (pair / stride) * stride;
        int right = left + stride;
        uint a = keys[left];
        uint b = keys[right];
        int ia = indices[left];
        int ib = indices[right];
        if (b > a || (b == a && ib < ia)) {{
          keys[left] = b;
          keys[right] = a;
          indices[left] = ib;
          indices[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}

  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv, iv;
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      kv[lane] = ucl::Reinterpret<uint, int>(keys[rank]);
      iv[lane] = indices[rank];
    }}
    args.mid_keys.Write(kv, x, m, slice);
    args.mid_idx.Write(iv, x, m, slice);
  }}
}}
"#
    );
    (stage1, stage_mid, stage_final)
}

fn workgroup_selection_source(
    largest: bool,
    k: i32,
    channels: i32,
    threads: u32,
    constant_tail_start: Option<usize>,
) -> String {
    let slots = (channels as u32).next_power_of_two();
    let invert = if largest { "" } else { "key = ~key;" };
    // Padded scores have a proven constant suffix. Compare raw bits to
    // discover whether the runtime mask extends that suffix into the prefix.
    let (load_suffix, track_prefix, merge_suffix, read_index) =
        if let Some(tail) = constant_tail_start {
            let load = format!(
                r#"
  threadgroup int ends[{threads}];
  uint tail_payload = ucl::Reinterpret<float, uint>(args.src.Read(x, y, {tail} / 4)[{tail} % 4]);
  int prefix_end = 0;
"#
            );
            let track =
                "if (valid && order_bits != tail_payload) prefix_end = max(prefix_end, index + 1);";
            let merge = format!(
                r#"
  ends[local] = prefix_end;
  ucl::SyncThreads<WorkGroup, Local>();
  for (int stride = {threads} / 2; stride > 0; stride /= 2) {{
    if (local < stride) ends[local] = max(ends[local], ends[local + stride]);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int prefix = ends[0];
  int sort_slots = 1;
  while (sort_slots < prefix) sort_slots *= 2;
  for (int index = prefix + local; index < sort_slots; index += {threads}) {{
    keys[index] = 0u;
    indices[index] = {channels};
  }}
  ucl::SyncThreads<WorkGroup, Local>();
"#
            );
            let read = format!(
                r#"
      int index;
      if (rank < before_tail) index = indices[rank];
      else if (rank < before_tail + {channels} - prefix) index = prefix + rank - before_tail;
      else index = indices[rank - ({channels} - prefix)];
"#
            );
            (load, track, merge, read)
        } else {
            (
                String::new(),
                "",
                format!("int sort_slots = {slots};"),
                "int index = indices[rank];".to_owned(),
            )
        };
    // Every suffix index follows every prefix index on ties. Merge the
    // constant run at the first strictly worse key in the sorted prefix.
    let find_tail = if constant_tail_start.is_some() {
        format!(
            r#"
  uint key;
  uint order_bits = tail_payload;
  {FLOAT_ORDER}
  {invert}
  int before_tail = 0;
  int end = prefix;
  while (before_tail < end) {{
    int mid = (before_tail + end) / 2;
    if (keys[mid] >= key) before_tail = mid + 1;
    else end = mid;
  }}
"#
        )
    } else {
        String::new()
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{slots}];
  threadgroup int indices[{slots}];
  int local = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<0>() / {threads};
  int y = ucl::GetGlobalId<1>();
  if (x >= args.src.Width() || y >= args.src.Height()) return;
  {load_suffix}
  for (int slice = local; slice < {slots} / 4; slice += {threads}) {{
    float4 payload = ucl::Init<float4>(0.0f);
    if (slice < args.src.Slices()) payload = args.src.Read(x, y, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = slice * 4 + lane;
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
      {FLOAT_ORDER}
      {invert}
      bool valid = index < {channels};
      {track_prefix}
      keys[index] = valid ? key : 0u;
      indices[index] = valid ? index : {channels};
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  {merge_suffix}
  for (int width = 2; width <= sort_slots; width *= 2) {{
    for (int stride = width / 2; stride > 0; stride /= 2) {{
      for (int pair = local; pair < sort_slots / 2; pair += {threads}) {{
        int left = pair + pair / stride * stride;
        int right = left + stride;
        uint a = keys[left];
        uint b = keys[right];
        int ia = indices[left];
        int ib = indices[right];
        bool right_wins = b > a || (b == a && ib < ia);
        bool descending = (left & width) == 0;
        if (right_wins == descending) {{
          keys[left] = b;
          keys[right] = a;
          indices[left] = ib;
          indices[right] = ia;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}
  {find_tail}
  for (int slice = local; slice < args.values.Slices(); slice += {threads}) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      if (rank >= {k}) break;
      {read_index}
      values[lane] = args.src.Read(x, y, index / 4)[index % 4];
      if (lane < 2) low[lane * 2] = index;
      else high[(lane - 2) * 2] = index;
    }}
    args.values.Write(values, x, y, slice);
    args.indices.Write(low, x, y, slice * 2);
    if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, x, y, slice * 2 + 1);
  }}
}}
"#
    )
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

pub(crate) const FLOAT_ORDER_SNIPPET: &str = FLOAT_ORDER;

/// Evaluate the private Softmax/TopK/normalization chain with one SIMD group per row.
pub(crate) fn emit_router(
    builder: &mut crate::drift::builder::Builder,
    scores: &crate::drift::builder::Value,
    channels: usize,
    k: usize,
    floor: f32,
) -> Result<Vec<crate::drift::builder::Value>> {
    use crate::drift::builder::{Scalar, Tensor};
    let [batch, height, rows, width] = scores.shape();
    if batch != 1 || height != 1 || rows <= 0 || width != channels as i32 {
        return Err(EpError::KernelFailed(
            "Drift router requires dense FP32 rows of expert scores".into(),
        ));
    }
    let groups = channels / 128;
    let parts = groups * 4;
    let floor = floor.to_bits();
    let decode_row = if rows == 1 {
        "int row_id = 0;"
    } else {
        "int row_id = ucl::GetGlobalId<1>(); if (row_id >= args.src.Width()) return;"
    };
    let code = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  {decode_row}
  float4 probs[{groups}];
  float largest = -INFINITY;
  for (int j = 0; j < {groups}; ++j) {{
    float4 x = args.src.Read(row_id, 0, lane + 32 * j);
    probs[j] = x;
    largest = max(largest, max(max(x.x, x.y), max(x.z, x.w)));
  }}
  largest = simd_max(largest);
  float sum = 0.0f;
  for (int j = 0; j < {groups}; ++j) {{
    probs[j] = exp(probs[j] - largest);
    sum += dot(probs[j], ucl::Init<float4>(1.0f));
  }}
  float inv = 1.0f / ucl::SubGroupReduceAdd(sum);
  for (int j = 0; j < {groups}; ++j) probs[j] *= inv;
  float chosen[{k}];
  int indices[{k}];
  int previous = -1;
  uint previous_key = 0u;
  for (int rank = 0; rank < {k}; ++rank) {{
    uint best = 0u;
    int id = {channels};
    for (int part = 0; part < {parts}; ++part) {{
      int index = (part / 4 * 32 + lane) * 4 + part % 4;
      float prob = probs[part / 4][part % 4];
      uint order_bits = ucl::Reinterpret<float, uint>(prob);
      uint key;
      {FLOAT_ORDER}
      if ((previous < 0 || key < previous_key || (key == previous_key && index > previous))
          && (key > best || (key == best && index < id))) {{
        best = key;
        id = index;
      }}
    }}
    uint group_best = simd_max(best);
    int winner = simd_min(best == group_best ? id : {channels});
    previous = winner;
    previous_key = group_best;
    uint bits = (group_best & 0x80000000u) != 0u ? group_best ^ 0x80000000u : ~group_best;
    chosen[rank] = ucl::Reinterpret<uint, float>(bits);
    indices[rank] = winner;
  }}
  if (lane == 0) {{
    float total = 0.0f;
    for (int j = 0; j < {k}; j += 4) {{
      float4 row = ucl::Init<float4>(chosen[j], chosen[j + 1], chosen[j + 2], chosen[j + 3]);
      total += dot(row, ucl::Init<float4>(1.0f));
    }}
    float denom = max(total, ucl::Reinterpret<uint, float>({floor}u));
    for (int j = 0; j < {k}; j += 4) {{
      float4 row = ucl::Init<float4>(chosen[j], chosen[j + 1], chosen[j + 2], chosen[j + 3]);
      float4 weights = row / denom;
      int4 low = ucl::Init<int4>(indices[j], 0, indices[j + 1], 0);
      int4 high = ucl::Init<int4>(indices[j + 2], 0, indices[j + 3], 0);
      args.weights.Write(weights, row_id, 0, j / 4);
      args.indices.Write(low, row_id, 0, j / 2);
      args.indices.Write(high, row_id, 0, j / 2 + 1);
    }}
  }}
}}
"#
    );
    // SAFETY: each subgroup covers one checked score row and writes only
    // that row. The indices use the existing INT64 wire layout.
    unsafe {
        builder.shader(
            &code,
            &[(c"src", scores)],
            &[
                (
                    c"weights",
                    Tensor::new([1, 1, rows, k as i32], Scalar::F32)?,
                ),
                (
                    c"indices",
                    Tensor::new([1, 1, rows, k as i32 * 2], Scalar::I32)?,
                ),
            ],
            Some([32, rows as u32, 1]),
            Some([32, 1, 1]),
        )
    }
}
