use crate::{EpError, Result, RetainedInputBacking};
use nxrt_ir::{DataType, checked_expected_bytes};

/// A contiguous, fixed-width host tensor borrowed for a synchronous run.
/// Shape and backing remain borrowed. Padding is permitted but never exposed
/// as logical tensor data.
///
/// ```compile_fail
/// use nxrt_ep_api::HostTensorRef;
/// use nxrt_ir::DataType;
/// let input;
/// {
///     let bytes = vec![0u8; 4];
///     input = HostTensorRef::new(DataType::Float32, &[1], &bytes).unwrap();
/// }
/// let _ = input.as_bytes();
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HostTensorRef<'a> {
    dtype: DataType,
    shape: &'a [usize],
    backing: &'a [u8],
    logical_bytes: usize,
    retained_backing: Option<&'a dyn RetainedInputBacking>,
}

impl<'a> HostTensorRef<'a> {
    pub fn new(dtype: DataType, shape: &'a [usize], backing: &'a [u8]) -> Result<Self> {
        let logical_bytes = checked_expected_bytes(dtype, shape)
            .filter(|&bytes| dtype.bit_size() != 0 && bytes <= isize::MAX as usize)
            .ok_or_else(|| EpError::InvalidTensorView { reason: format!(
                "HostTensorRef::new cannot borrow {dtype:?} shape {shape:?} as fixed-width host bytes; provide an addressable fixed-width tensor, or use an owned Tensor for string values"
            ) })?;
        if backing.len() < logical_bytes {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "HostTensorRef::new backing has {} bytes for {dtype:?} shape {shape:?}, requiring {logical_bytes}; supply the complete contiguous tensor backing",
                    backing.len()
                ),
            });
        }
        Ok(Self {
            dtype,
            shape,
            backing,
            logical_bytes,
            retained_backing: None,
        })
    }

    /// Attach the original allocation's borrowed certificate once. A view
    /// carrying a certificate cannot replace or drop its completion check.
    ///
    /// ```compile_fail
    /// # use nxrt_ep_api::HostTensorRef;
    /// fn remove_certificate(view: HostTensorRef<'_>) {
    ///     let _ = view.with_retained_backing(None);
    /// }
    /// ```
    pub fn with_retained_backing(mut self, owner: &'a dyn RetainedInputBacking) -> Result<Self> {
        if self.retained_backing.is_some() {
            return Err(EpError::InvalidTensorView {
                reason: "this Host tensor view already has a retained allocation certificate; keep using the completion check from the original owner".into(),
            });
        }
        let base = owner.base().0 as usize;
        let len = owner.len();
        let covered = self.logical_bytes == 0
            || (base != 0
                && base.checked_add(len).is_some()
                && (self.backing.as_ptr() as usize)
                    .checked_sub(base)
                    .and_then(|offset| offset.checked_add(self.logical_bytes))
                    .is_some_and(|end| end <= len));
        if !owner.device().is_host_accessible() || !covered {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "retained allocation on {:?} does not cover this Host tensor's {} logical bytes; attach the actual original allocation owner",
                    owner.device(),
                    self.logical_bytes
                ),
            });
        }
        self.retained_backing = Some(owner);
        Ok(self)
    }

    pub fn retained_backing(&self) -> Option<&'a dyn RetainedInputBacking> {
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
            });
        }
        Ok(&self.backing[..self.logical_bytes])
    }

    pub fn backing_len(&self) -> usize {
        self.backing.len()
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
