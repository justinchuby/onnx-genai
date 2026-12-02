//! Shared ONNX Squeeze axis rules for inference and concrete execution.
//! An explicit axis fixes the removed position even if its extent is symbolic;
//! the resulting type is conditional on the actual extent being one at runtime.
//! See <https://onnx.ai/onnx/operators/onnx__Squeeze.html>.

/// Normalize and validate the complete explicit axis list before inspecting
/// extents. An unknown early extent must not hide a later malformed axis.
pub fn normalize_axes(axes: &[i64], rank: usize) -> Result<Vec<usize>, String> {
    let signed_rank =
        i64::try_from(rank).map_err(|_| format!("Squeeze rank {rank} exceeds i64"))?;
    let mut normalized = Vec::with_capacity(axes.len().min(rank));
    for &axis in axes {
        let index = if axis < 0 {
            axis.checked_add(signed_rank)
        } else {
            Some(axis)
        }
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n < rank)
        .ok_or_else(|| {
            format!(
                "axis {axis} is out of range for rank {rank}; select an existing input dimension"
            )
        })?;
        if normalized.contains(&index) {
            return Err(format!(
                "axis {index} is specified more than once; supply each squeezed dimension once"
            ));
        }
        normalized.push(index);
    }
    Ok(normalized)
}

/// Static inference may defer an unknown extent, but concrete execution must
/// pass its actual extent here, including when other dimensions are zero.
pub fn validate_extent(axis: usize, extent: Option<i128>) -> Result<(), String> {
    if let Some(extent) = extent
        && extent != 1
    {
        return Err(format!(
            "cannot squeeze axis {axis} with non-singleton extent {extent}; supply extent 1 for every explicitly squeezed axis"
        ));
    }
    Ok(())
}
