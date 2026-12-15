//! Reflects a provider-local function specialization approved by the nxrt host.
use std::{
    ffi::{c_char, c_void},
    num::NonZeroU8,
    ptr,
};

use onnx_runtime_ort_sys as ort;

use super::host::HostNode;

pub(super) const API_NAME: &[u8] = b"nxrt.model_function";
pub(super) const API_VERSION: u32 = 1;

type NodeSpecialization = unsafe extern "C" fn(*const ort::OrtNode) -> u8;
type NodeOverload = unsafe extern "C" fn(*const ort::OrtNode) -> *const c_char;

#[repr(C)]
struct ModelFunctionApi {
    struct_size: u32,
    version: u32,
    node_specialization: NodeSpecialization,
    node_overload: NodeOverload,
}

static API: ModelFunctionApi = ModelFunctionApi {
    struct_size: size_of::<ModelFunctionApi>() as u32,
    version: API_VERSION,
    node_specialization,
    node_overload,
};

pub(super) fn api_ptr() -> *const c_void {
    (&API as *const ModelFunctionApi).cast()
}

unsafe extern "C" fn node_specialization(node: *const ort::OrtNode) -> u8 {
    // SAFETY: This extension is only returned by the nxrt host, and its
    // callers supply nodes from one of that host's live graph projections.
    unsafe { node.cast::<HostNode>().as_ref() }
        .and_then(|node| node.verified_function_specialization)
        .map_or(0, NonZeroU8::get)
}

unsafe extern "C" fn node_overload(node: *const ort::OrtNode) -> *const c_char {
    // SAFETY: the ABI caller supplies a live node owned by this host.
    unsafe { node.cast::<HostNode>().as_ref() }
        .filter(|node| node.verified_function_specialization.is_some())
        .map_or(ptr::null(), |node| node.function_overload.as_ptr())
}

#[repr(C)]
struct ModelFunctionApiPrefix {
    struct_size: u32,
    version: u32,
    node_specialization: NodeSpecialization,
}

/// Read the optional trusted metadata channel of one plugin graph.
///
/// # Safety
/// `api` must point to the live API of the host that owns each node passed
/// to the returned callback. Nodes must be live for every callback.
pub unsafe fn discover(api: &ort::OrtApi) -> Option<(NodeSpecialization, Option<NodeOverload>)> {
    let get_api = api.GetExecutionProviderApi?;
    let release_status = api.ReleaseStatus?;
    let mut table = ptr::null();
    // SAFETY: The API and output location are live. Unsupported hosts return
    // an ordinary status, which must be released through that same API.
    let status = unsafe { get_api(c"nxrt.model_function".as_ptr(), API_VERSION, &mut table) };
    if !status.is_null() {
        unsafe { release_status(status) };
        return None;
    }
    // SAFETY: On success, the requested interface is a versioned read-only table.
    let prefix = unsafe { table.cast::<ModelFunctionApiPrefix>().as_ref()? };
    if (prefix.struct_size as usize) < size_of::<ModelFunctionApiPrefix>()
        || prefix.version != API_VERSION
    {
        return None;
    }
    let overload = if prefix.struct_size as usize >= size_of::<ModelFunctionApi>() {
        // SAFETY: the host declares an extent covering the appended callback.
        Some(unsafe { (*table.cast::<ModelFunctionApi>()).node_overload })
    } else {
        None
    };
    Some((prefix.node_specialization, overload))
}
