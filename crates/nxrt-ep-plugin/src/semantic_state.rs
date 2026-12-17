//! Export the cold compute-info inventory defined by `nxrt_semantic_state.h`.

use std::{borrow::Cow, ffi::c_char, ptr};

use nxrt_ep_api::abi::extensions::write_c_error;
use nxrt_ort_sys::OrtNodeComputeInfo;

use crate::compute::ExportedComputeInfo;

const VERSION: u32 = 1;

type Query = unsafe extern "C" fn(*const OrtNodeComputeInfo, *mut u32, *mut c_char, usize) -> i32;

#[repr(C)]
pub struct SemanticStateApi {
    struct_size: u32,
    version: u32,
    query: Query,
}

impl SemanticStateApi {
    pub const fn new(query: Query) -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: VERSION,
            query,
        }
    }

    /// # Safety
    /// `out_api` must be null or writable and `error` null or writable for
    /// `capacity` bytes. The caller must keep this image loaded to use the table.
    pub unsafe fn publish(
        &'static self,
        version: u32,
        out_api: *mut *const Self,
        error: *mut c_char,
        capacity: usize,
    ) -> i32 {
        if out_api.is_null() {
            unsafe {
                write_c_error(
                    error,
                    capacity,
                    "provide a writable semantic-state API slot",
                )
            };
            return -1;
        }
        unsafe { out_api.write(ptr::null()) };
        if version != VERSION {
            unsafe { write_c_error(error, capacity, "request semantic-state ABI version 1") };
            return -1;
        }
        unsafe { out_api.write(self) };
        0
    }
}

pub(crate) type Inventory = Result<(), Cow<'static, str>>;

pub(crate) const UNDECLARED: Inventory = Err(Cow::Borrowed(
    "the factory does not declare a complete kernel state inventory",
));

/// Inspect a live compiled plan without executing it. An error reason declares
/// unknown state, not a failure of the query itself.
///
/// # Safety
/// `info` must be null or a live `ExportedComputeInfo` from this image.
/// `kind` must be null or writable and `error` null or writable for `capacity` bytes.
/// `inspect` must not execute work, mutate state, or unwind across the ABI.
pub unsafe fn query_plan(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
    inspect: impl FnOnce(&ExportedComputeInfo) -> Result<(), &str>,
) -> i32 {
    if info.is_null() || kind.is_null() {
        unsafe {
            write_c_error(
                error,
                capacity,
                "pass a live compiled compute-info and a writable semantic kind slot",
            )
        };
        return -1;
    }
    // SAFETY: the adapter publishes the repr(C) record via its first field.
    let state = inspect(unsafe { &*info.cast::<ExportedComputeInfo>() });
    unsafe { kind.write(u32::from(state.is_ok())) };
    if let Err(reason) = state {
        unsafe { write_c_error(error, capacity, reason) };
    }
    0
}

/// Read the inventory recorded by `ExportedEp::wrap_compiled_kernels`.
///
/// # Safety
/// The pointers must satisfy [`query_plan`]'s requirements.
pub unsafe extern "C" fn query_inventory(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        query_plan(info, kind, error, capacity, |info| {
            info.semantic_state.as_ref().copied().map_err(Cow::as_ref)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compute::CompiledKernelEntry, ep::ExportedEp};
    use nxrt_ep_cpu::CpuExecutionProvider;
    use nxrt_ir::{Attribute, DataType, Node, NodeId, ValueId};
    use std::ffi::CStr;

    #[test]
    fn compiled_state_inventory_requires_an_opted_in_factory_and_every_entry() {
        let mut ep = ExportedEp::new(Box::new(CpuExecutionProvider::new().unwrap()));
        let entry = |ep: &ExportedEp, node: &Node, shapes: &[Vec<usize>]| CompiledKernelEntry {
            kernel: ep.ep.with(|ep| ep.get_kernel(node, shapes, 13)).unwrap(),
            num_inputs: shapes.len(),
            num_outputs: 1,
            output_dtypes: vec![DataType::Float32],
            absent_output_slots: Default::default(),
            shape_inference: crate::compute::ShapeInference::StaticOutputs(vec![vec![4]]),
            input_slots: (0..shapes.len()).map(Some).collect(),
        };
        let relu = Node::new(NodeId(0), "Relu", vec![Some(ValueId(0))], vec![ValueId(1)]);
        let query = |info: &ExportedComputeInfo| {
            let mut kind = u32::MAX;
            let mut error = [0; 256];
            let status = unsafe {
                query_inventory(
                    ptr::from_ref(info).cast(),
                    &mut kind,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            assert_eq!(status, 0);
            let message = unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_str()
                .unwrap()
                .to_owned();
            (kind, message)
        };

        let info = ep.wrap_compiled_kernels(vec![entry(&ep, &relu, &[vec![4]])]);
        let (kind, reason) = query(&info);
        assert_eq!(kind, 0);
        assert!(reason.contains("factory does not declare"), "{reason}");

        ep.inventories_node_run_state = true;
        let info = ep.wrap_compiled_kernels(vec![entry(&ep, &relu, &[vec![4]])]);
        assert_eq!(query(&info).0, 1);

        let mut random = Node::new(NodeId(1), "RandomUniform", vec![], vec![ValueId(2)]);
        random
            .attributes
            .insert("shape".into(), Attribute::Ints(vec![4]));
        let info = ep.wrap_compiled_kernels(vec![
            entry(&ep, &relu, &[vec![4]]),
            entry(&ep, &random, &[]),
        ]);
        let (kind, reason) = query(&info);
        assert_eq!(kind, 0);
        assert!(reason.contains("kernel 1 retains node state"), "{reason}");
    }
}
