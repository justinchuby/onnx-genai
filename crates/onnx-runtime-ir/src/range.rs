//! Exact integer extent calculation for ONNX Range.

/// Resolve the length of a half-open integer range without converting its
/// operands to floating point or overflowing across the full INT64 domain.
pub fn integer_len(start: i64, limit: i64, delta: i64) -> Result<usize, &'static str> {
    if delta == 0 {
        return Err("Range: delta must not be zero");
    }
    let distance = i128::from(limit) - i128::from(start);
    let delta = i128::from(delta);
    let count = if distance.signum() == delta.signum() {
        (distance.abs() + delta.abs() - 1) / delta.abs()
    } else {
        0
    };
    usize::try_from(count).map_err(|_| "Range: element count exceeds addressable memory")
}

/// Resolve the extent using FP32 subtraction and division. Promoting the
/// operands before either operation can introduce an extra output element.
pub fn float32_len(start: f32, limit: f32, delta: f32) -> Result<usize, &'static str> {
    if delta == 0.0 {
        return Err("Range: delta must not be zero");
    }
    let count = ((limit - start) / delta).ceil().max(0.0);
    if !count.is_finite() || count >= usize::MAX as f32 {
        return Err("Range: element count exceeds addressable memory");
    }
    Ok(count as usize)
}
