//! Stable host ordering and tiled GPU overlap masks for ONNX NMS.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{
    EpError, Kernel, KernelSizedOutput, Result, TensorMut, TensorView,
    resources::KernelExecutionContext,
};
use onnx_runtime_ep_cpu::kernels::{to_dense_f32, to_dense_i64};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder::{Builder, word_grid},
};

pub(super) fn parse(node: &Node, opset: u64) -> Option<bool> {
    if !node.is_default_domain()
        || node.op_type != "NonMaxSuppression"
        || opset < 10
        || !(2..=5).contains(&node.inputs.len())
        || node.inputs[..2].iter().any(Option::is_none)
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || node.attributes.keys().any(|key| key != "center_point_box")
    {
        return None;
    }
    match node.attr("center_point_box").map(|value| value.as_int()) {
        None | Some(Some(0)) => Some(false),
        Some(Some(1)) => Some(true),
        _ => None,
    }
}

pub(super) fn supports(node: &Node, dtypes: &[DataType], ranks: &[usize]) -> bool {
    let types = [
        DataType::Float32,
        DataType::Float32,
        DataType::Int64,
        DataType::Float32,
        DataType::Float32,
    ];
    matches!(ranks, [3, 3, ..])
        && dtypes.len() == node.inputs.len()
        && node
            .inputs
            .iter()
            .zip(dtypes.iter().zip(types))
            .all(|(slot, (&dtype, expected))| slot.is_none() || dtype == expected)
}

pub(super) fn prepare(center: bool, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(NonMaxSuppression {
        center,
        backend,
        graph: Mutex::new(None),
    })
}

struct NonMaxSuppression {
    center: bool,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 2], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift NonMaxSuppression: {reason}"))
}

fn optional_scalar<T>(
    input: Option<&TensorView>,
    dtype: DataType,
    name: &str,
    read: impl FnOnce(&TensorView) -> Result<Vec<T>>,
) -> Result<Option<T>> {
    let Some(input) = input.filter(|input| !input.is_absent()) else {
        return Ok(None);
    };
    if input.dtype != dtype || input.numel() != 1 {
        return Err(failure(format_args!(
            "{name} must contain one {dtype:?} value"
        )));
    }
    Ok(read(input)?.pop())
}

fn corners([a, b, c, d]: [f32; 4], center: bool) -> [f32; 4] {
    if center {
        [b - d * 0.5, a - c * 0.5, b + d * 0.5, a + c * 0.5]
    } else {
        [a.min(c), b.min(d), a.max(c), b.max(d)]
    }
}

impl NonMaxSuppression {
    fn select(
        &self,
        boxes: &[[f32; 4]],
        candidates: &[usize],
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<usize>> {
        let Some(&first) = candidates.first() else {
            return Ok(Vec::new());
        };
        if candidates.len() == 1 || limit == 1 {
            return Ok(vec![first]);
        }
        let count = candidates.len();
        if count > (i32::MAX as usize - 3) / 4 {
            return Err(failure(
                "candidate coordinate storage exceeds GPU index limits",
            ));
        }
        let ordered: Vec<_> = candidates.iter().map(|&idx| boxes[idx]).collect();
        let words = count.div_ceil(32);
        // Tile rows to keep the overlap buffer bounded while amortizing dispatches.
        let rows = 32.min(count);
        let key = [count as i32, rows as i32];
        let mut error = [0; 1024];
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let output_words = rows * words;
                let grid = word_grid(output_words);
                let source = SHADER
                    .replace("GRID_X", &grid[0].to_string())
                    .replace("GRID_Y", &grid[1].to_string());
                let mut builder = Builder::new(&self.backend.builder_api)?;
                let boxes = builder.float_input([1, 1, key[0], 4])?;
                let controls = builder.word_input([1, 1, 1, 2])?;
                let masks = builder.named_word_shader(
                    [(c"boxes", boxes), (c"controls", controls)],
                    [1, 1, 1, output_words as i32],
                    Some(grid),
                    &source,
                )?;
                let handle = builder.finish(&[masks])?;
                &cache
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
        let mut masks = vec![0u32; rows * words];
        let mut suppressed = vec![0u32; words];
        let mut kept = Vec::new();
        let is_suppressed =
            |mask: &[u32], index: usize| mask[index / 32] & (1 << (index % 32)) != 0;
        for start in (0..count).step_by(rows) {
            let end = (start + rows).min(count);
            if (start..end).all(|index| is_suppressed(&suppressed, index)) {
                continue;
            }
            let config = [start as i32, threshold.to_bits() as i32];
            // SAFETY: buffers are sized for the compiled positions, controls, and overlap tile.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [ordered.as_ptr().cast(), config.as_ptr().cast()].as_ptr(),
                    [masks.as_mut_ptr().cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status != 0 {
                return Err(diagnostic("execute NonMaxSuppression overlap tile", &error));
            }
            for (index, &candidate) in candidates.iter().enumerate().take(end).skip(start) {
                if is_suppressed(&suppressed, index) {
                    continue;
                }
                kept.push(candidate);
                if kept.len() == limit {
                    return Ok(kept);
                }
                let row = index - start;
                for (state, &mask) in suppressed
                    .iter_mut()
                    .zip(&masks[row * words..(row + 1) * words])
                {
                    *state |= mask;
                }
            }
        }
        Ok(kept)
    }
}

impl Kernel for NonMaxSuppression {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> Result<()> {
        Err(failure(
            "use the kernel-sized output path for data-dependent selection",
        ))
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],
        _: KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let [boxes, scores, controls @ ..] = inputs else {
            return Err(failure("expected boxes, scores and optional controls"));
        };
        if requested_outputs != [true]
            || controls.len() > 3
            || boxes.is_absent()
            || scores.is_absent()
            || boxes.dtype != DataType::Float32
            || scores.dtype != DataType::Float32
            || inputs
                .iter()
                .any(|input| !input.is_absent() && !input.device.is_host_accessible())
        {
            return Err(failure(
                "expected host FP32 boxes and scores, optional host controls and one INT64 output",
            ));
        }
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            input.validate()?;
        }
        let (&[batch, count, 4], &[score_batch, classes, score_count]) =
            (boxes.shape, scores.shape)
        else {
            return Err(failure(
                "boxes and scores must have shapes [N, boxes, 4] and [N, classes, boxes]",
            ));
        };
        if score_batch != batch || score_count != count {
            return Err(failure(format_args!(
                "boxes {:?} and scores {:?} disagree on batch or box count",
                boxes.shape, scores.shape
            )));
        }
        let limit = optional_scalar(
            controls.first(),
            DataType::Int64,
            "max_output_boxes_per_class",
            to_dense_i64,
        )?
        .unwrap_or(0);
        let limit = usize::try_from(limit).map_err(|_| {
            failure("max_output_boxes_per_class must be nonnegative and addressable")
        })?;
        let iou = optional_scalar(
            controls.get(1),
            DataType::Float32,
            "iou_threshold",
            to_dense_f32,
        )?
        .unwrap_or(0.0);
        let score_threshold = optional_scalar(
            controls.get(2),
            DataType::Float32,
            "score_threshold",
            to_dense_f32,
        )?
        .unwrap_or(f32::NEG_INFINITY);
        let mut bytes = Vec::new();
        if batch != 0 && classes != 0 && count != 0 && limit != 0 {
            let boxes = to_dense_f32(boxes)?;
            let scores = to_dense_f32(scores)?;
            for (batch_index, box_group) in boxes.chunks_exact(count * 4).enumerate() {
                let box_group: Vec<_> = box_group
                    .chunks_exact(4)
                    .map(|coords| {
                        corners(
                            coords.try_into().expect("four ONNX coordinates"),
                            self.center,
                        )
                    })
                    .collect();
                for class in 0..classes {
                    let start = (batch_index * classes + class) * count;
                    let values = &scores[start..start + count];
                    let mut candidates: Vec<_> = values
                        .iter()
                        .enumerate()
                        .filter_map(|(index, &score)| (score > score_threshold).then_some(index))
                        .collect();
                    candidates.sort_unstable_by(|&left, &right| {
                        values[right]
                            .total_cmp(&values[left])
                            .then_with(|| left.cmp(&right))
                    });
                    for selected in self.select(&box_group, &candidates, limit, iou)? {
                        bytes.extend(
                            [batch_index, class, selected]
                                .into_iter()
                                .flat_map(|index| (index as i64).to_le_bytes()),
                        );
                    }
                }
            }
        }
        Ok(vec![Some(KernelSizedOutput {
            shape: vec![bytes.len() / 24, 3],
            dtype: DataType::Int64,
            bytes: bytes.into(),
        })])
    }
}

const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= GRID_X || gy >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;
  int4 control = args.controls.Read(0, 0, 0);
  float threshold = ucl::Reinterpret<int, float>(control.y);
  int words = (args.boxes.Width() + 31) / 32;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int left = control.x + index / words;
    int first = (index % words) * 32;
    if (left >= args.boxes.Width() || first + 31 <= left) continue;
    float4 a = args.boxes.Read(left, 0, 0);
    float area_a = max(0.0f, a.z - a.x) * max(0.0f, a.w - a.y);
    uint mask = 0u;
    for (int bit = 0; bit < 32; ++bit) {
      int right = first + bit;
      if (right <= left || right >= args.boxes.Width()) continue;
      float4 b = args.boxes.Read(right, 0, 0);
      float height = max(0.0f, min(a.z, b.z) - max(a.x, b.x));
      float width = max(0.0f, min(a.w, b.w) - max(a.y, b.y));
      float area_b = max(0.0f, b.z - b.x) * max(0.0f, b.w - b.y);
      float intersection = height * width;
      float union_area = area_a + area_b - intersection;
      float overlap = 0.0f;
      if (union_area > 0.0f) overlap = intersection / union_area;
      if (!(overlap <= threshold)) mask |= 1u << ucl::Convert<uint>(bit);
    }
    result[lane] = ucl::Reinterpret<uint, int>(mask);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
