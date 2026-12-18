//! Transactional staging of provider-owned or borrowed initializer buffers.

use std::marker::PhantomData;
use std::sync::Arc;

use nxrt_ep_api::{DeviceBuffer, EpError, ExecutionProvider};
use nxrt_ir::ValueId;

use crate::{
    ArtifactBuildTransaction, FastMap, RuntimeError, RuntimeResult as Result, cleanup_provider_call,
};

/// Every initialized buffer is sealed before upload can fail. Graph/weight
/// parameters remain alive while this staged collection drains its provider.
///
/// ```compile_fail
/// # use nxrt_executor::{ArtifactBuildTransaction, PendingInitializerBuffers};
/// # use nxrt_ir::ValueId;
/// fn outlive_initializer(txn: &mut ArtifactBuildTransaction) {
///     let mut staged = PendingInitializerBuffers::new(txn).unwrap();
///     {
///         let bytes = vec![1u8];
///         staged.borrow_read_only(ValueId(0), &bytes, 1).unwrap();
///     }
///     drop(staged);
/// }
/// ```
pub struct PendingInitializerBuffers<'backing, 'txn> {
    state: Option<InitializerBufferState<'txn>>,
    backing: PhantomData<&'backing [u8]>,
}
struct InitializerBufferState<'a> {
    buffers: FastMap<ValueId, DeviceBuffer>,
    ep: Arc<dyn ExecutionProvider>,
    transaction: &'a mut ArtifactBuildTransaction,
}
impl<'backing, 'txn> PendingInitializerBuffers<'backing, 'txn> {
    pub fn new(transaction: &'txn mut ArtifactBuildTransaction) -> Result<Self> {
        let ep = Arc::clone(transaction.active_provider()?);
        Ok(Self {
            state: Some(InitializerBufferState {
                buffers: FastMap::default(),
                ep,
                transaction,
            }),
            backing: PhantomData,
        })
    }
    pub fn provider(&self) -> &dyn ExecutionProvider {
        self.state
            .as_ref()
            .expect("live initializer staging")
            .ep
            .as_ref()
    }

    pub fn upload(&mut self, value: ValueId, bytes: &[u8], alignment: usize) -> Result<()> {
        let state = self
            .state
            .as_mut()
            .expect("live initializer staging owns its state");
        let std::collections::hash_map::Entry::Vacant(entry) = state.buffers.entry(value) else {
            return Err(RuntimeError::Internal(format!(
                "initializer value#{} was staged twice; bind one authoritative initializer per value",
                value.0
            )));
        };
        let target = entry.insert(state.ep.allocate(bytes.len().max(1), alignment)?);
        state.ep.copy_from_host(bytes, target)?;
        Ok(())
    }
    /// Stage an initialized, read-only view of the original Host initializer.
    pub fn borrow_read_only(
        &mut self,
        value: ValueId,
        bytes: &'backing [u8],
        alignment: usize,
    ) -> Result<()> {
        let state = self.state.as_mut().expect("live initializer staging");
        let device = state.ep.device_id();
        if !device.is_host_accessible()
            || bytes.is_empty()
            || !alignment.is_power_of_two()
            || !(bytes.as_ptr() as usize).is_multiple_of(alignment)
        {
            return Err(EpError::InvalidTensorView {
                reason: format!("initializer value#{} is not a nonempty readable Host span aligned to {alignment} on {device:?}; copy the initializer into provider-owned storage", value.0),
            }.into());
        }
        let std::collections::hash_map::Entry::Vacant(entry) = state.buffers.entry(value) else {
            return Err(RuntimeError::Internal(format!(
                "initializer value#{} was staged twice; bind one authoritative initializer per value",
                value.0
            )));
        };
        // SAFETY: the initialized Host span outlives staging, the alignment
        // above is checked and the descriptor permits only read access.
        entry.insert(unsafe {
            DeviceBuffer::from_borrowed_parts(
                bytes.as_ptr().cast_mut().cast(),
                device,
                bytes.len(),
                alignment,
            )
        });
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.state
            .as_ref()
            .expect("live initializer staging owns its state")
            .buffers
            .len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Transfer the staged buffers into the selected runtime.
    ///
    /// # Safety
    /// Keep every original Host source alive until all uses and retirement of
    /// its borrowed descriptors finish. Never mutate borrowed initializers.
    pub unsafe fn into_runtime_parts(
        mut self,
    ) -> (
        FastMap<ValueId, DeviceBuffer>,
        &'txn mut ArtifactBuildTransaction,
    ) {
        let state = self
            .state
            .take()
            .expect("initializer staging is consumed exactly once");
        (state.buffers, state.transaction)
    }
}
impl Drop for PendingInitializerBuffers<'_, '_> {
    fn drop(&mut self) {
        let Some(mut state) = self.state.take() else {
            return;
        };
        if state.buffers.is_empty() {
            return;
        }
        let mut safe = state.transaction.abort_for_buffer_cleanup();
        if let Err(error) = cleanup_provider_call(
            state.ep.as_ref(),
            "synchronizing staged initializer cleanup",
            || state.ep.sync(),
        ) {
            safe = false;
            state.transaction.record_buffer_cleanup_error(error);
        }
        let ep = Arc::clone(&state.ep);
        for (_, mut buffer) in state.buffers.drain() {
            buffer.require_backing_release();
            if safe {
                if let Err(error) =
                    cleanup_provider_call(ep.as_ref(), "releasing a staged initializer", || {
                        ep.deallocate(buffer)
                    })
                {
                    state.transaction.record_buffer_cleanup_error(error);
                }
            } else {
                drop(buffer);
            }
        }
        if let Err(error) =
            cleanup_provider_call(ep.as_ref(), "settling staged initializer releases", || {
                ep.wait_for_deferred_releases()
            })
        {
            state.transaction.record_buffer_cleanup_error(error);
        }
    }
}
