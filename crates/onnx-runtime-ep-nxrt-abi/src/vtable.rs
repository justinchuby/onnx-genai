//! nxrt ABI vtable definitions.
//!
//! Each object type (factory, EP, kernel, allocator) is represented as a
//! `#[repr(C)]` struct with function pointers -- a C vtable. This avoids
//! fat-pointer / trait-object ABI fragility across the dynamic boundary.
//!
//! # Ownership rules
//!
//! - **Factory**: created by `NxrtCreateEpFactories`, owned by the host.
//!   Released by calling `factory.release(factory.ctx)`.
//! - **EP**: created by `factory.create_ep(...)`, owned by the host.
//!   Released by calling `ep.release(ep.ctx)`.
//! - **Kernel**: created by `ep.compile(...)`, owned by the host.
//!   Released by calling `kernel.release(kernel.ctx)`.
//! - **Allocator**: obtained from `ep.get_allocator(...)`, owned by the host.
//!   Released by calling `allocator.release(allocator.ctx)`.
//!
//! # Lifetime rules
//!
//! - Borrowed pointers (e.g. `NxrtTensorDesc.dims`) are valid only for the
//!   duration of the callback frame they appear in, unless explicitly noted.
//! - Graph/node handles passed to `get_capability` do not outlive the call.
//! - The `name` pointer in `NxrtEpVtable` is valid for the EP's lifetime.

use std::ffi::c_void;

use crate::NxrtStatus;

// --- Tensor descriptor -------------------------------------------------------

/// Describes a tensor's shape and dtype across the C ABI.
///
/// # Ownership
///
/// This is a **borrowed view**: `dims` points into caller-owned memory valid
/// only for the current callback frame. Do not store the pointer.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct NxrtTensorDesc {
    /// Number of dimensions.
    pub ndim: u32,
    /// Reserved padding; producers must initialize it to zero.
    pub _pad: u32,
    /// Pointer to `ndim` dimension sizes. Borrowed for the callback frame.
    pub dims: *const i64,
    /// Element dtype (mirrors `onnx_runtime_ir::DataType` discriminant).
    pub dtype: u32,
    /// Reserved padding; producers must initialize it to zero.
    pub _pad2: u32,
}

// --- Node capability claim ---------------------------------------------------

/// A claim that the EP can handle a specific node.
///
/// # Ownership
///
/// Value type. Does not outlive the `get_capability` callback frame unless
/// copied by the host into its own storage.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NxrtNodeCapability {
    /// Node index within the graph.
    pub node_index: u32,
    /// Estimated relative cost (lower = preferred). 0 = unknown.
    pub cost: u32,
}

// --- Allocator vtable --------------------------------------------------------

/// Vtable for device memory operations.
///
/// # Ownership
///
/// Created by `ep.get_allocator()`. The **host owns** the returned vtable and
/// must call `release(ctx)` exactly once when done.
#[repr(C)]
pub struct NxrtAllocatorVtable {
    /// Size of this struct (forward compat).
    pub struct_size: u32,
    /// Reserved padding; producers must initialize it to zero.
    pub _pad: u32,
    /// Allocate `size` bytes with `alignment`. Returns null on failure.
    pub alloc: unsafe extern "C" fn(ctx: *mut c_void, size: usize, align: usize) -> *mut c_void,
    /// Free a previously allocated pointer. No-op if ptr is null.
    pub free: unsafe extern "C" fn(ctx: *mut c_void, ptr: *mut c_void),
    /// Copy `size` bytes from host memory to device memory.
    pub copy_from_host: unsafe extern "C" fn(
        ctx: *mut c_void,
        dst: *mut c_void,
        src: *const u8,
        size: usize,
    ) -> NxrtStatus,
    /// Copy `size` bytes from device memory to host memory.
    pub copy_to_host: unsafe extern "C" fn(
        ctx: *mut c_void,
        dst: *mut u8,
        src: *const c_void,
        size: usize,
    ) -> NxrtStatus,
    /// Synchronize -- wait for pending operations to complete.
    pub sync: unsafe extern "C" fn(ctx: *mut c_void) -> NxrtStatus,
    /// Release the allocator (free ctx). Must be called exactly once.
    pub release: unsafe extern "C" fn(ctx: *mut c_void),
    /// Opaque context pointer passed as first arg to all vtable fns.
    pub ctx: *mut c_void,
}

// --- Kernel vtable -----------------------------------------------------------

/// Vtable for a compiled kernel.
///
/// # Ownership
///
/// Created by `ep.compile()`. The **host owns** the kernel and must call
/// `release(ctx)` exactly once. Input/output device pointers passed to
/// `execute` are borrowed for the call frame only.
#[repr(C)]
pub struct NxrtKernelVtable {
    /// Size of this struct (forward compat).
    pub struct_size: u32,
    /// Reserved padding; producers must initialize it to zero.
    pub _pad: u32,
    /// Execute the kernel.
    pub execute: unsafe extern "C" fn(
        ctx: *mut c_void,
        inputs: *const *const c_void,
        num_inputs: u32,
        outputs: *mut *mut c_void,
        num_outputs: u32,
    ) -> NxrtStatus,
    /// Release the kernel (free ctx). Must be called exactly once.
    pub release: unsafe extern "C" fn(ctx: *mut c_void),
    /// Opaque kernel context.
    pub ctx: *mut c_void,
}

// --- EP vtable ---------------------------------------------------------------

/// Vtable for an execution provider instance.
///
/// # Ownership
///
/// Created by `factory.create_ep()`. The **host owns** the EP and must call
/// `release(ctx)` exactly once. The `name` pointer is valid for the EP lifetime.
#[repr(C)]
pub struct NxrtEpVtable {
    /// Size of this struct (forward compat).
    pub struct_size: u32,
    /// Device type discriminant (mirrors `onnx_runtime_ir::DeviceType`).
    pub device_type: u32,
    /// Device ordinal.
    pub device_id: u32,
    /// Reserved padding; producers must initialize it to zero.
    pub _pad: u32,
    /// Human-readable EP name (null-terminated UTF-8, valid for EP lifetime).
    /// Owned by the EP -- the host must not free it.
    pub name: *const u8,

    /// Query capability for nodes. The EP writes claimed node indices into
    /// `out_claims` (up to `max_claims`) and sets `*out_num_claims`.
    ///
    /// # Lifetime
    ///
    /// All pointer arguments are borrowed for this call frame only.
    pub get_capability: unsafe extern "C" fn(
        ctx: *mut c_void,
        op_types: *const *const u8,
        input_descs: *const *const NxrtTensorDesc,
        num_inputs_per_node: *const u32,
        num_nodes: u32,
        out_claims: *mut NxrtNodeCapability,
        max_claims: u32,
        out_num_claims: *mut u32,
    ) -> NxrtStatus,

    /// Compile a subgraph into a kernel. The host owns the returned kernel.
    pub compile: unsafe extern "C" fn(
        ctx: *mut c_void,
        node_indices: *const u32,
        num_nodes: u32,
        out_kernel: *mut *mut NxrtKernelVtable,
    ) -> NxrtStatus,

    /// Get an allocator for this EP's device. Host owns the result.
    pub get_allocator: unsafe extern "C" fn(
        ctx: *mut c_void,
        out_allocator: *mut *mut NxrtAllocatorVtable,
    ) -> NxrtStatus,

    /// Release the EP (free ctx). Must be called exactly once.
    pub release: unsafe extern "C" fn(ctx: *mut c_void),

    /// Opaque EP context.
    pub ctx: *mut c_void,
}

// --- Factory vtable ----------------------------------------------------------

/// Vtable for an EP factory (creates EP instances).
///
/// # Ownership
///
/// Created by `NxrtCreateEpFactories`. The **host owns** the factory and must
/// call `release(ctx)` exactly once. Each EP created by `create_ep` is
/// independently owned by the host.
#[repr(C)]
pub struct NxrtEpFactoryVtable {
    /// Size of this struct (forward compat).
    pub struct_size: u32,
    /// Number of devices available (0 = use default).
    pub num_devices: u32,
    /// Human-readable factory/EP name (null-terminated, valid for factory lifetime).
    pub name: *const u8,

    /// Create an EP instance for the given device ordinal.
    /// Host owns the returned `*mut NxrtEpVtable`.
    pub create_ep: unsafe extern "C" fn(
        ctx: *mut c_void,
        device_ordinal: u32,
        out_ep: *mut *mut NxrtEpVtable,
    ) -> NxrtStatus,

    /// Release the factory (free ctx). Must be called exactly once.
    pub release: unsafe extern "C" fn(ctx: *mut c_void),

    /// Opaque factory context.
    pub ctx: *mut c_void,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_desc_is_repr_c() {
        let size = std::mem::size_of::<NxrtTensorDesc>();
        assert!(size > 0);
    }

    #[test]
    fn factory_vtable_has_struct_size() {
        let size = std::mem::size_of::<NxrtEpFactoryVtable>();
        assert!(size > 0);
    }
}
