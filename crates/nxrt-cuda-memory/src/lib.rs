//! CUDA device memory: allocators, virtual memory, and who is charged.
//!
//! # Why this is not in the execution provider
//!
//! An execution provider's job is operators — which kernel runs for which node,
//! how it is dispatched, what cuBLAS and cuDNN are asked to do. *Where the
//! memory came from* is a different question, and one that a component with no
//! interest in operators may legitimately need to answer: a caller wiring up
//! their own device arena, a tool measuring what a model costs, an embedder
//! replacing our allocator with theirs.
//!
//! While these lived in `nxrt-ep-cuda`, taking the allocator meant
//! taking every kernel, cuBLASLt, cuDNN and NVRTC with it. That is a
//! dependency on operator machinery to answer a memory question, and it is
//! backwards.
//!
//! So the split is by concern rather than by convenience:
//!
//! * this crate — device memory: reserving it, committing it, handing it out,
//!   and reporting it to a [`MemoryGovernor`];
//! * `nxrt-ep-cuda` — operators, which *depend on* this crate the way
//!   any consumer of device memory does.
//!
//! [`MemoryGovernor`]: nxrt_memory_governor::MemoryGovernor
//!
//! # What is here
//!
//! [`vmm_allocator::CudaVmmAllocator`] is the **sole built-in native EP CUDA
//! allocator**. It separates virtual from physical memory, reserving one
//! address range and mapping granules under it on demand. That is the mechanism
//! vAttention ([arXiv 2405.04437](https://arxiv.org/abs/2405.04437)) is built
//! on, and it is also what makes charging *every* physical byte to the ledger
//! affordable: granules are 2 MiB, so the allocations that dominate by count
//! are served from memory that is already mapped and never reach the governor.
//!
//! [`virtual_memory::CudaVirtualBacking`] is the CUDA implementation of the
//! platform-independent [`ReservationBacking`] contract, so the same growable
//! buffer works over host or device memory.
//!
//! [`ReservationBacking`]: nxrt_virtual_memory::ReservationBacking
//!
//! # What is deliberately *not* here
//!
//! There is no built-in eager `cuMemAlloc` EP allocator. It was removed once the
//! VMM arena covered every path that used it, because a second built-in
//! mechanism is a second thing every accounting, capture and teardown invariant
//! has to hold for, and a fallback that is never measured is a fallback nobody
//! can vouch for.
//!
//! That is a statement about the *built-in* mechanism only. The
//! [`DeviceAllocator`] contract is untouched: a caller who wants `cuMemAlloc`,
//! a BFC arena, or anything else writes it and injects it through
//! construction input `CudaProviderConfig::memory`. The selected allocator is
//! registered once; no spare built-in arena is created and the completed
//! provider cannot replace it. CPU and ONNX Runtime allocators also use the
//! same `DeviceAllocator` contract. The opt-in `cudart` module supplies
//! explicit runtime memory interop for callers outside this allocator path.
//!
//! [`DeviceAllocator`]: nxrt_memory_api::DeviceAllocator
//!
//! # Building without CUDA
//!
//! The modules compile without a CUDA toolkit or device: cudarc uses
//! `dynamic-loading`, opening the driver at runtime. The `cuda` feature matches
//! the execution provider; it does not hide these modules. Source checks can
//! therefore cover them on a host without a GPU, while real-device behavior
//! still requires a CUDA runner.

pub mod capability;
pub mod capture_gate;
#[cfg(feature = "cudart")]
pub mod cudart;
pub mod deferred_release;
pub mod release;
pub mod virtual_memory;
pub mod vmm_allocator;

/// Shared helpers for this crate's real-CUDA integration tests. Compiled only
/// under the `gpu-tests` feature so it never reaches a production build.
/// Integration tests that use it must cfg-gate both the import and the body
/// because `cfg(test)` does not propagate to integration test crates and
/// Cargo silently ignores self dev-dependencies for feature resolution.
#[cfg(feature = "gpu-tests")]
pub mod test_support;
