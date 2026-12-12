//! Run-scoped input storage; borrowed views never manufacture an owning Tensor.
use onnx_runtime_ep_api::EpError;
use onnx_runtime_ir::{DataType, checked_expected_bytes};

use crate::{Tensor, error::Result};

/// A contiguous, fixed-width host tensor borrowed for a synchronous run.
/// Shape and backing remain borrowed. Padding is permitted but is never exposed
/// as logical tensor data. Existing dispatch alignment/read-only guards decide
/// whether to lend the bytes directly or upload them to provider storage.
///
/// ```compile_fail
/// use onnx_runtime_ir::DataType;
/// use onnx_runtime_session::HostTensorRef;
/// let input;
/// {
///     let bytes = vec![0u8; 4];
///     input = HostTensorRef::new(DataType::Float32, &[1], &bytes).unwrap();
/// }
/// let _ = input.as_bytes(); // backing must still be alive
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HostTensorRef<'a> {
    dtype: DataType,
    shape: &'a [usize],
    backing: &'a [u8],
    logical_bytes: usize,
    retained_backing: Option<&'a dyn onnx_runtime_ep_api::RetainedInputBacking>,
}

impl<'a> HostTensorRef<'a> {
    pub fn new(dtype: DataType, shape: &'a [usize], backing: &'a [u8]) -> Result<Self> {
        let logical_bytes = checked_expected_bytes(dtype, shape)
            .filter(|&bytes| dtype.bit_size() != 0 && bytes <= isize::MAX as usize)
            .ok_or_else(|| EpError::InvalidTensorView { reason: format!(
                "HostTensorRef::new cannot borrow {dtype:?} shape {shape:?} as fixed-width host bytes; provide an addressable fixed-width tensor, or use an owned Tensor for string values"
            ) })?;
        if backing.len() < logical_bytes {
            return Err(EpError::InvalidTensorView { reason: format!(
                "HostTensorRef::new backing has {} bytes for {dtype:?} shape {shape:?}, requiring {logical_bytes}; supply the complete contiguous tensor backing",
                backing.len()
            ) }.into());
        }
        Ok(Self {
            dtype,
            shape,
            backing,
            logical_bytes,
            retained_backing: None,
        })
    }

    /// Borrow the original contiguous Host tensor without copying it.
    /// If its backing was already certified for native retention, the view
    /// carries that certificate. This neither promotes nor owns the allocation.
    pub fn from_tensor(tensor: &'a Tensor) -> Result<Self> {
        Ok(
            Self::new(tensor.dtype, &tensor.shape, tensor.try_as_host_bytes()?)?
                .with_retained_backing(
                    tensor
                        .retained_host_owner()
                        .map(|owner| owner as &dyn onnx_runtime_ep_api::RetainedInputBacking),
                ),
        )
    }

    /// Only genuine borrowed input adapters may carry this capability. Owned
    /// staging/materialization starts from new(), which deliberately has None.
    pub(crate) fn with_retained_backing(
        mut self,
        backing: Option<&'a dyn onnx_runtime_ep_api::RetainedInputBacking>,
    ) -> Self {
        self.retained_backing = backing;
        self
    }

    pub(crate) fn retained_backing(
        &self,
    ) -> Option<&'a dyn onnx_runtime_ep_api::RetainedInputBacking> {
        self.retained_backing
    }

    /// Whether this view carries a live certificate for its original backing.
    pub fn has_live_retained_backing(&self) -> bool {
        self.retained_backing
            .is_some_and(|owner| owner.completion_is_valid())
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }
    pub fn shape(&self) -> &[usize] {
        self.shape
    }
    /// Panics if the backing has been quarantined. Use [`Self::try_as_bytes`]
    /// for views that may have been used by a provider.
    pub fn as_bytes(&self) -> &[u8] {
        self.try_as_bytes()
            .expect("cannot access a quarantined Host tensor view")
    }
    pub fn try_as_bytes(&self) -> Result<&[u8]> {
        if self
            .retained_backing
            .is_some_and(|owner| !owner.completion_is_valid())
        {
            return Err(EpError::InvalidTensorView {
                reason: "Host tensor view backing is quarantined after unproven device completion; restart with a fresh provider and allocation".into(),
            }
            .into());
        }
        Ok(&self.backing[..self.logical_bytes])
    }
    pub fn backing_len(&self) -> usize {
        self.backing.len()
    }
}

/// Only the run boundary consumes this abstraction. It carries metadata and
/// loans, not ownership handles or pointers that a cached executor may retain.
pub(crate) trait RunInput {
    fn dtype(&self) -> DataType;
    fn shape(&self) -> &[usize];
    fn is_contiguous(&self) -> bool;
    fn strides(&self) -> Option<&[i64]>;
    fn raw_bytes(&self) -> Result<&[u8]>;
    fn strings(&self) -> Option<&Tensor> {
        None
    }
}

impl RunInput for &Tensor {
    fn dtype(&self) -> DataType {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous(&self.shape)
    }
    fn strides(&self) -> Option<&[i64]> {
        self.layout.strides.as_deref()
    }
    fn raw_bytes(&self) -> Result<&[u8]> {
        self.require_host_cache_completion()?;
        Ok(self.as_bytes())
    }
    fn strings(&self) -> Option<&Tensor> {
        (self.dtype == DataType::String).then_some(*self)
    }
}

impl RunInput for HostTensorRef<'_> {
    fn dtype(&self) -> DataType {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        self.shape
    }
    fn is_contiguous(&self) -> bool {
        true
    }
    fn strides(&self) -> Option<&[i64]> {
        None
    }
    fn raw_bytes(&self) -> Result<&[u8]> {
        self.try_as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_host_view_checks_layout_without_owning_or_copying_payload() {
        let backing = [1u8, 2, 3, 4, 9, 9];
        let shape = [4];
        let input = HostTensorRef::new(DataType::Uint8, &shape, &backing).unwrap();
        assert_eq!(input.as_bytes(), &[1, 2, 3, 4]);
        assert_eq!(input.as_bytes().as_ptr(), backing.as_ptr());
        assert_eq!(input.shape().as_ptr(), shape.as_ptr());
        assert_eq!(input.backing_len(), 6);
        assert_eq!(
            HostTensorRef::new(DataType::Uint4, &[3], &backing)
                .unwrap()
                .as_bytes()
                .len(),
            2
        );
        assert!(
            HostTensorRef::new(DataType::Uint8, &[0], &[])
                .unwrap()
                .as_bytes()
                .is_empty()
        );
        for (dtype, dims) in [
            (DataType::String, vec![1]),
            (DataType::Undefined, vec![1]),
            (DataType::Float32, vec![usize::MAX, 2]),
        ] {
            let error = HostTensorRef::new(dtype, &dims, &backing)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("HostTensorRef::new") && error.contains("fixed-width"),
                "{error}"
            );
        }
        let error = HostTensorRef::new(DataType::Float32, &[2], &backing)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("6 bytes")
                && error.contains("requiring 8")
                && error.contains("complete contiguous"),
            "{error}"
        );
    }
}
