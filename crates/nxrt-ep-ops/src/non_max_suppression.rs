use nxrt_ep_api::{EpError, Result};

/// Resolved `NonMaxSuppression` options; callers supply their parsed defaults.
#[derive(Clone, Copy)]
pub struct NmsParameters {
    pub max_output_boxes_per_class: i64,
    pub iou_threshold: f32,
    pub score_threshold: f32,
    pub center_point_box: i64,
}

/// Calculate the selected `[batch_index, class_index, box_index]` rows for
/// ONNX `NonMaxSuppression`. The executor uses this same reference routine to
/// resolve the data-dependent output extent before allocating its output.
pub fn non_max_suppression(
    boxes: &[f32],
    boxes_shape: &[usize],
    scores: &[f32],
    scores_shape: &[usize],
    parameters: NmsParameters,
) -> Result<Vec<[i64; 3]>> {
    let NmsParameters {
        max_output_boxes_per_class,
        iou_threshold,
        score_threshold,
        center_point_box,
    } = parameters;
    if boxes_shape.len() != 3 || boxes_shape[2] != 4 {
        return Err(EpError::KernelFailed(format!(
            "NonMaxSuppression: boxes must have shape [batch, spatial_dimension, 4], got {boxes_shape:?}"
        )));
    }
    if scores_shape.len() != 3
        || scores_shape[0] != boxes_shape[0]
        || scores_shape[2] != boxes_shape[1]
    {
        return Err(EpError::KernelFailed(format!(
            "NonMaxSuppression: scores shape {scores_shape:?} must be [batch, classes, spatial_dimension] matching boxes shape {boxes_shape:?}"
        )));
    }
    if max_output_boxes_per_class < 0 {
        return Err(EpError::KernelFailed(
            "NonMaxSuppression: max_output_boxes_per_class must be non-negative".into(),
        ));
    }
    let batch = boxes_shape[0];
    let box_count = boxes_shape[1];
    let classes = scores_shape[1];
    for (name, shape, elements) in [
        ("boxes", boxes_shape, boxes.len()),
        ("scores", scores_shape, scores.len()),
    ] {
        let expected = nxrt_ir::checked_numel(shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "NonMaxSuppression: {name} shape {shape:?} exceeds the addressable element count; reduce its dimensions"
            ))
        })?;
        if expected != elements {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: {name} shape {shape:?} needs {expected} elements but received {elements}; supply matching data and shape"
            )));
        }
    }
    let limit = usize::try_from(max_output_boxes_per_class).map_err(|_| {
        EpError::KernelFailed(
            "NonMaxSuppression: max_output_boxes_per_class exceeds this platform's address space"
                .into(),
        )
    })?;
    if limit == 0 || batch == 0 || classes == 0 || box_count == 0 {
        return Ok(Vec::new());
    }
    let mut selected = Vec::new();
    for batch_index in 0..batch {
        let coordinates = (0..box_count)
            .map(|box_index| {
                box_coordinates(
                    &boxes[(batch_index * box_count + box_index) * 4..][..4],
                    center_point_box,
                )
            })
            .collect::<Vec<_>>();
        for class_index in 0..classes {
            let score_offset = (batch_index * classes + class_index) * box_count;
            let mut candidates = (0..box_count)
                .filter(|&box_index| scores[score_offset + box_index] > score_threshold)
                .collect::<Vec<_>>();
            candidates.sort_by(|&left, &right| {
                scores[score_offset + right]
                    .total_cmp(&scores[score_offset + left])
                    .then_with(|| left.cmp(&right))
            });
            let mut kept = Vec::new();
            for candidate in candidates {
                if kept.len() == limit {
                    break;
                }
                let candidate_box = coordinates[candidate];
                if kept.iter().all(|&kept_index| {
                    let kept_box = coordinates[kept_index];
                    iou(candidate_box, kept_box) <= iou_threshold
                }) {
                    kept.push(candidate);
                    selected.push([batch_index as i64, class_index as i64, candidate as i64]);
                }
            }
        }
    }
    Ok(selected)
}

fn box_coordinates(values: &[f32], center_point_box: i64) -> (f32, f32, f32, f32) {
    if center_point_box == 1 {
        let (x_center, y_center, width, height) = (values[0], values[1], values[2], values[3]);
        (
            y_center - height * 0.5,
            x_center - width * 0.5,
            y_center + height * 0.5,
            x_center + width * 0.5,
        )
    } else {
        (
            values[0].min(values[2]),
            values[1].min(values[3]),
            values[0].max(values[2]),
            values[1].max(values[3]),
        )
    }
}

fn iou(left: (f32, f32, f32, f32), right: (f32, f32, f32, f32)) -> f32 {
    let intersection_height = (left.2.min(right.2) - left.0.max(right.0)).max(0.0);
    let intersection_width = (left.3.min(right.3) - left.1.max(right.1)).max(0.0);
    let intersection = intersection_height * intersection_width;
    let left_area = (left.2 - left.0).max(0.0) * (left.3 - left.1).max(0.0);
    let right_area = (right.2 - right.0).max(0.0) * (right.3 - right.1).max(0.0);
    let union = left_area + right_area - intersection;
    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_checks_input_counts_before_indexing_the_payloads() {
        let parameters = NmsParameters {
            max_output_boxes_per_class: 1,
            iou_threshold: 0.5,
            score_threshold: 0.0,
            center_point_box: 0,
        };
        let error = non_max_suppression(
            &[],
            &[usize::MAX, 2, 4],
            &[],
            &[usize::MAX, 1, 2],
            parameters,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("boxes shape") && error.contains("addressable"),
            "{error}"
        );

        assert!(
            non_max_suppression(
                &[],
                &[usize::MAX, 0, 4],
                &[],
                &[usize::MAX, 2, 0],
                parameters,
            )
            .unwrap()
            .is_empty()
        );
    }
}
