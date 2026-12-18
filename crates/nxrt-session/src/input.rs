//! Adapt owning and borrowed inputs to the native executor's run boundary.
use nxrt_ep_api::HostTensorRef;
use nxrt_ir::DataType;

use crate::{Tensor, error::Result};

impl Tensor {
    /// Borrow the original contiguous Host tensor without copying it.
    /// If its backing was already certified for native retention, the view
    /// carries that certificate. This neither promotes nor owns the allocation.
    pub fn borrow_host(&self) -> Result<HostTensorRef<'_>> {
        Ok(
            HostTensorRef::new(self.dtype, &self.shape, self.try_as_host_bytes()?)?
                .with_retained_backing(
                    self.retained_host_owner()
                        .map(|owner| owner as &dyn nxrt_ep_api::RetainedInputBacking),
                )?,
        )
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
        HostTensorRef::dtype(self)
    }
    fn shape(&self) -> &[usize] {
        HostTensorRef::shape(self)
    }
    fn is_contiguous(&self) -> bool {
        true
    }
    fn strides(&self) -> Option<&[i64]> {
        None
    }
    fn raw_bytes(&self) -> Result<&[u8]> {
        Ok(self.try_as_bytes()?)
    }
}
