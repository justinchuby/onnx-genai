use std::sync::{Arc, OnceLock};

use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch, Result,
    host_buffer,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout};
use nxrt_memory_api::DeviceAllocator;
use nxrt_memory_governor::LargeAllocCache;

struct StandaloneHost(Arc<dyn DeviceAllocator>);

/// Allocation-only backing for standalone tensors and explicit Host readback.
/// This provider cannot execute operators or choose a compute backend.
pub fn host_allocator() -> Arc<dyn ExecutionProvider> {
    static ALLOCATOR: OnceLock<Arc<dyn ExecutionProvider>> = OnceLock::new();
    ALLOCATOR
        .get_or_init(|| host_allocator_with_cache(Arc::new(LargeAllocCache::default())))
        .clone()
}

/// Retain an explicit ordinary Host cache for synchronous storage use.
/// The returned provider makes no execution or
/// workspace funding claims.
pub fn host_allocator_with_cache(cache: Arc<LargeAllocCache>) -> Arc<dyn ExecutionProvider> {
    Arc::new(StandaloneHost(cache))
}

impl ExecutionProvider for StandaloneHost {
    fn name(&self) -> &str {
        "standalone Host tensor allocator"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }

    fn initialize(&mut self, _: &EpConfig) -> Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        KernelMatch::Unsupported {
            reason:
                "standalone tensor storage does not execute operators; select a compute provider"
                    .into(),
        }
    }

    fn get_kernel(&self, node: &Node, _: &[Vec<usize>], opset: u64) -> Result<Box<dyn Kernel>> {
        Err(EpError::KernelFailed(format!(
            "{}::{} at opset {opset} cannot execute through the standalone Host allocator; select a compute provider",
            node.domain(),
            node.op_type,
        )))
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        // SAFETY: this provider retains the exact backing that releases its raw buffers.
        unsafe { host_buffer::allocate(self.0.as_ref(), self.device_id(), size, alignment) }
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        if buffer.device() != self.device_id() {
            return Err(EpError::KernelFailed(format!(
                "cannot retire {:?} through the standalone Host allocator; return it to its owning provider",
                buffer.device()
            )));
        }
        match buffer.into_bound_ownership() {
            Ok(owner) => host_buffer::release_bound(owner),
            // SAFETY: raw owned buffers return to their issuing Host backing
            // and copies are synchronous; borrowed aliases are not freed.
            Err(raw) => unsafe { host_buffer::release_raw(&self.0, self.device_id(), raw) },
        }
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        // SAFETY: the checked operation uses exclusively borrowed Host storage;
        // this provider never enqueues device work.
        unsafe { dst.copy_from_host_buffer(self.device_id(), src, size) }
    }

    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}
