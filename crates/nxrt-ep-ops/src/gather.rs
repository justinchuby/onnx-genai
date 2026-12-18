//! Host helpers for Gather indexing.

use nxrt_ep_api::tensor::host::{
    to_dense_bytes, to_dense_i64, validate_host_output, write_dense_bytes,
};
use nxrt_ep_api::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::DataType;

/// Normalize one ONNX Gather index without overflowing for signed extrema.
pub fn normalize_index(raw: i64, extent: usize) -> Result<usize> {
    let normalized = if raw < 0 {
        i128::from(raw) + extent as i128
    } else {
        i128::from(raw)
    };
    if normalized < 0 || normalized >= extent as i128 {
        return Err(EpError::KernelFailed(format!(
            "Gather: index {raw} out of range for axis dim {extent}; provide an index within the table"
        )));
    }
    Ok(normalized as usize)
}

/// The small rank-one integer metadata path. Validate every index before
/// touching caller storage, including when table and destination may alias.
pub fn gather_metadata(
    table: &TensorView<'_>,
    indices: &TensorView<'_>,
    output: &mut TensorMut<'_>,
) -> Result<()> {
    let [extent] = table.shape else {
        return Err(EpError::KernelFailed(
            "metadata Gather requires a rank-one table".into(),
        ));
    };
    if !matches!(table.dtype, DataType::Int32 | DataType::Int64)
        || !matches!(indices.dtype, DataType::Int32 | DataType::Int64)
        || output.dtype != table.dtype
        || output.shape != indices.shape
    {
        return Err(EpError::KernelFailed(
            "metadata Gather requires signed integer data/indices and output matching table dtype and index shape".into(),
        ));
    }
    validate_host_output("Gather", output)?;
    let table = to_dense_bytes(table)?;
    let width = output.dtype.byte_size();
    let indices = to_dense_i64(indices)?;
    let output_bytes = nxrt_ep_api::tensor::host::checked_dense_byte_len(output.shape, width)?.1;
    let mut selected = Vec::new();
    selected.try_reserve_exact(output_bytes).map_err(|error| {
        EpError::KernelFailed(format!(
            "metadata Gather cannot stage {output_bytes} output bytes: {error}; reduce the index count"
        ))
    })?;
    for raw in indices {
        let start = normalize_index(raw, *extent)? * width;
        selected.extend_from_slice(&table[start..start + width]);
    }
    write_dense_bytes(output, &selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Owned;

    #[test]
    fn metadata_gather_leaves_output_untouched_on_a_late_invalid_index() {
        let data = Owned::i64(&[3], &[i64::MAX, 7, i64::MIN]);
        let mut output = Owned::i64(&[2], &[-99, -99]);
        for invalid in [3, i64::MIN] {
            let indices = Owned::i64(&[2], &[-1, invalid]);
            let error =
                gather_metadata(&data.view(), &indices.view(), &mut output.view_mut()).unwrap_err();
            assert!(error.to_string().contains(&invalid.to_string()));
            assert_eq!(output.to_i64(), [-99, -99]);
        }
        let indices = Owned::i32(&[2], &[-1, 0]);
        gather_metadata(&data.view(), &indices.view(), &mut output.view_mut()).unwrap();
        assert_eq!(output.to_i64(), [i64::MIN, i64::MAX]);
    }
}
