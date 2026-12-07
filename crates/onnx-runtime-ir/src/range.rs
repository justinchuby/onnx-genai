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
