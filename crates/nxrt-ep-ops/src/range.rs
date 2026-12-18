//! Exact host integer sequence planning for ONNX Range.

use nxrt_ir::range::integer_len;

/// Build the half-open sequence exactly without allocating its elements.
pub fn integer_values(
    start: i64,
    limit: i64,
    delta: i64,
) -> Result<impl ExactSizeIterator<Item = i64>, &'static str> {
    let count = integer_len(start, limit, delta)?;
    Ok((0..count).map(move |index| {
        // Every term is between the typed start and limit; widen before
        // multiplying to avoid intermediate overflow.
        (i128::from(start) + index as i128 * i128::from(delta)) as i64
    }))
}
