//! Tensor and device binding ownership independent of graph scheduling.

mod error;
pub mod input;
mod owned_host_array;
pub mod sequence;
pub mod tensor;

pub use error::{Result, TensorError};
pub use nxrt_ep_api::HostTensorRef;
pub use owned_host_array::{HostElement, OwnedHostArray, PendingHostArray};
pub use tensor::{
    DeviceBindingTransferStats, DeviceIoBinding, ExternalMemorySpec, HostTensorAllocator,
    PendingHostTensor, PersistentInputBacking, Tensor, cpu_allocator,
};
