//! Allocation lifetime only; separate from immutable source certification and
//! execution resource envelopes. See `include/nxrt_input_backing.h`.
use super::{
    code::NativeCodePin,
    host::{HostKernelContext, status_error},
};
use crate::{RetainedInputBacking, TensorView};
use onnx_runtime_ir::{DeviceId, DeviceType, ViewElementRange};
use onnx_runtime_ort_sys as ort;
use std::{ffi::c_void, ptr};

pub const API_NAME: &[u8] = b"nxrt.input_backing";
pub const API_VERSION: u32 = 2;

#[repr(C)]
pub struct NxrtOwnedInputBacking {
    _private: [u8; 0],
}

/// Snapshot of checked geometry, not immutability or access permission.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NxrtInputBackingInfo {
    pub struct_size: u32,
    pub present: u32,
    pub base: *const c_void,
    pub backing_bytes: u64,
    pub origin_offset: u64,
    pub range_offset: u64,
    pub range_bytes: u64,
    pub device_kind: u32,
    pub device_index: u32,
    pub custom_device_id: u32,
}

#[repr(C)]
pub struct NxrtInputBackingApi {
    pub struct_size: u32,
    pub version: u32,
    pub context_input_info: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        usize,
        *mut NxrtInputBackingInfo,
    ) -> ort::OrtStatusPtr,
    pub retain_context_input: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        usize,
        *mut *mut NxrtOwnedInputBacking,
    ) -> ort::OrtStatusPtr,
    pub owned_info: unsafe extern "C" fn(
        *const NxrtOwnedInputBacking,
        *mut NxrtInputBackingInfo,
    ) -> ort::OrtStatusPtr,
    pub same_context_input: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        usize,
        *const NxrtOwnedInputBacking,
        *mut u32,
    ) -> ort::OrtStatusPtr,
    pub invalidate_context_input:
        unsafe extern "C" fn(*const ort::OrtKernelContext, usize) -> ort::OrtStatusPtr,
    pub release: unsafe extern "C" fn(*mut NxrtOwnedInputBacking) -> ort::OrtStatusPtr,
}
static API: NxrtInputBackingApi = NxrtInputBackingApi {
    struct_size: size_of::<NxrtInputBackingApi>() as u32,
    version: API_VERSION,
    context_input_info,
    retain_context_input,
    owned_info,
    same_context_input,
    invalidate_context_input,
    release,
};
pub(super) fn api_ptr() -> *const c_void {
    (&API as *const NxrtInputBackingApi).cast()
}

fn empty_info() -> NxrtInputBackingInfo {
    NxrtInputBackingInfo {
        struct_size: size_of::<NxrtInputBackingInfo>() as u32,
        present: 0,
        base: ptr::null(),
        backing_bytes: 0,
        origin_offset: 0,
        range_offset: 0,
        range_bytes: 0,
        device_kind: 0,
        device_index: 0,
        custom_device_id: 0,
    }
}
fn device_fields(device: DeviceId) -> (u32, u32, u32) {
    let (kind, custom) = match device.device_type {
        DeviceType::Cpu => (0, 0),
        DeviceType::Cuda => (1, 0),
        DeviceType::Rocm => (2, 0),
        DeviceType::CoreMl => (3, 0),
        DeviceType::Mlx => (4, 0),
        DeviceType::WebGpu => (5, 0),
        DeviceType::Qnn => (6, 0),
        DeviceType::OpenVino => (7, 0),
        DeviceType::Custom(value) => (8, value),
    };
    (kind, device.index, custom)
}
struct CheckedInput<'a> {
    backing: &'a dyn RetainedInputBacking,
    info: NxrtInputBackingInfo,
}
fn require_completion(backing: &dyn RetainedInputBacking) -> Result<(), String> {
    if !backing.completion_is_valid() {
        return Err("original input backing is quarantined because device completion could not be proven; allocate a replacement binding and recreate the failed provider before accessing its storage".into());
    }
    Ok(())
}
/// Never dereference tensor bytes. Validate CURRENT public descriptor fields;
/// attachment alone cannot certify a later changed pointer/shape/device.
fn checked_input<'a>(input: &TensorView<'a>) -> Result<Option<CheckedInput<'a>>, String> {
    let Some(backing) = input.retained_backing() else {
        return Ok(None);
    };
    require_completion(backing)?;
    input.validate().map_err(|error| error.to_string())?;
    if input.device != backing.device() {
        return Err(format!(
            "input device {:?} differs from retained allocation device {:?}; attach the actual input owner",
            input.device,
            backing.device()
        ));
    }
    let base = backing.base().0 as usize;
    let len = backing.len();
    if base == 0 || base.checked_add(len).is_none() {
        return Err(format!(
            "retained allocation base {base:#x} and extent {len} are null or overflow the address space; fix the provider's stable backing contract"
        ));
    }
    let origin = (input.data.0 as usize).checked_sub(base)
        .and_then(|offset| offset.checked_add(input.byte_offset))
        .filter(|&offset| offset <= len)
        .ok_or_else(|| format!("input data pointer {:?} plus byte_offset {} is outside retained allocation [{base:#x}, +{len}); attach the original owner and a valid view", input.data, input.byte_offset))?;
    let range =
        ViewElementRange::new(input.shape, input.strides).map_err(|error| error.to_string())?;
    let (start, end) = if let Some(range) = range {
        let bits = input.dtype.bit_size() as i128;
        let origin_bits = (origin as i128) * 8;
        let low = range
            .minimum()
            .checked_mul(bits)
            .and_then(|n| n.checked_add(origin_bits));
        let high = range
            .maximum()
            .checked_mul(bits)
            .and_then(|n| n.checked_add(origin_bits))
            .and_then(|n| n.checked_add(bits));
        let (low, high) = low.zip(high).ok_or_else(|| format!("input {:?} shape {:?} strides {:?} overflows retained range arithmetic; reduce its geometry", input.dtype, input.shape, input.strides))?;
        if low < 0 || high > (len as i128) * 8 {
            return Err(format!(
                "input {:?} shape {:?} strides {:?} at origin {origin} addresses bits [{low}, {high}) outside retained allocation [0, {}); correct the input view",
                input.dtype,
                input.shape,
                input.strides,
                (len as i128) * 8
            ));
        }
        (
            (low / 8) as usize,
            (high / 8 + i128::from(high % 8 != 0)) as usize,
        )
    } else {
        (origin, origin)
    };
    let (device_kind, device_index, custom_device_id) = device_fields(input.device);
    Ok(Some(CheckedInput {
        backing,
        info: NxrtInputBackingInfo {
            struct_size: size_of::<NxrtInputBackingInfo>() as u32,
            present: 1,
            base: backing.base().0,
            backing_bytes: len as u64,
            origin_offset: origin as u64,
            range_offset: start as u64,
            range_bytes: (end - start) as u64,
            device_kind,
            device_index,
            custom_device_id,
        },
    }))
}
fn boundary(operation: &str, call: impl FnOnce() -> Result<(), String>) -> ort::OrtStatusPtr {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(Ok(())) => ptr::null_mut(),
        Ok(Err(reason)) => status_error(&format!("nxrt input backing {operation}: {reason}")),
        Err(_) => status_error(&format!(
            "nxrt input backing {operation} panicked; recreate the provider plan and inspect its original allocation owner"
        )),
    }
}
unsafe fn prepare_info(out: *mut NxrtInputBackingInfo) -> Result<(), String> {
    if out.is_null() {
        return Err("info output is null; supply initialized NxrtInputBackingInfo storage".into());
    }
    if unsafe { out.cast::<u32>().read() } < size_of::<NxrtInputBackingInfo>() as u32 {
        return Err(
            "info struct_size is too small; initialize it to sizeof(NxrtInputBackingInfo)".into(),
        );
    }
    unsafe {
        *out = empty_info();
    }
    Ok(())
}
unsafe fn context_input<'a>(
    context: *const ort::OrtKernelContext,
    index: usize,
) -> Result<(&'a HostKernelContext<'a>, TensorView<'a>), String> {
    if context.is_null() {
        return Err("context is null; query an input during its live Compute callback".into());
    }
    let context = unsafe { &*context.cast::<HostKernelContext>() };
    let input = context.input_views.get(index).ok_or_else(|| format!("input index {index} is outside {} original positional inputs; preserve the compiled boundary", context.input_views.len()))?;
    Ok((context, input))
}
unsafe extern "C" fn context_input_info(
    context: *const ort::OrtKernelContext,
    index: usize,
    out: *mut NxrtInputBackingInfo,
) -> ort::OrtStatusPtr {
    boundary("context_input_info", || {
        unsafe {
            prepare_info(out)?;
        }
        let (_, input) = unsafe { context_input(context, index)? };
        if let Some(input) = checked_input(&input)? {
            unsafe {
                *out = input.info;
            }
        }
        Ok(())
    })
}
struct OwnedInput {
    backing: Box<dyn RetainedInputBacking>,
    info: NxrtInputBackingInfo,
    _caller_code: NativeCodePin,
}
unsafe extern "C" fn retain_context_input(
    context: *const ort::OrtKernelContext,
    index: usize,
    out: *mut *mut NxrtOwnedInputBacking,
) -> ort::OrtStatusPtr {
    boundary("retain_context_input", || {
        if out.is_null() {
            return Err(
                "owner output is null; supply writable storage for a cold input retain".into(),
            );
        }
        unsafe {
            *out = ptr::null_mut();
        }
        let (context, input) = unsafe { context_input(context, index)? };
        let input = checked_input(&input)?.ok_or("input has no registered stable backing owner; explicitly register its owning DeviceIoBinding before persistent native wrapping")?;
        let code = context.native_code.ok_or("Compute has no caller code owner; retain inputs through the configured plugin bridge")?.retain_for_callback().map_err(|error| error.to_string())?;
        let owner = OwnedInput {
            backing: input.backing.retain(),
            info: input.info,
            _caller_code: code,
        };
        unsafe {
            *out = Box::into_raw(Box::new(owner)).cast();
        }
        Ok(())
    })
}
unsafe extern "C" fn owned_info(
    value: *const NxrtOwnedInputBacking,
    out: *mut NxrtInputBackingInfo,
) -> ort::OrtStatusPtr {
    boundary("owned_info", || {
        unsafe {
            prepare_info(out)?;
        }
        if value.is_null() {
            return Err("owned input is null; supply an unreleased input backing handle".into());
        }
        let owner = unsafe { &*value.cast::<OwnedInput>() };
        require_completion(owner.backing.as_ref())?;
        unsafe {
            *out = owner.info;
        }
        Ok(())
    })
}
unsafe extern "C" fn same_context_input(
    context: *const ort::OrtKernelContext,
    index: usize,
    value: *const NxrtOwnedInputBacking,
    out: *mut u32,
) -> ort::OrtStatusPtr {
    boundary("same_context_input", || {
        if out.is_null() {
            return Err("identity output is null; supply writable equality storage".into());
        }
        unsafe {
            *out = 0;
        }
        if value.is_null() {
            return Err("owned input is null; compare with a live retained handle from this host API instance".into());
        }
        let (_, input) = unsafe { context_input(context, index)? };
        let owner = unsafe { &*value.cast::<OwnedInput>() };
        let same = checked_input(&input)?.is_some_and(|input| {
            input.backing.identity() == owner.backing.identity()
                && input.backing.device() == owner.backing.device()
        });
        // A HIT already checked this exact original owner's shared state.
        // A different/missing current capability must not turn a quarantined
        // retained handle into an ordinary miss that consumers can retry.
        if !same {
            require_completion(owner.backing.as_ref())?;
        }
        unsafe {
            *out = u32::from(same);
        }
        Ok(())
    })
}
unsafe extern "C" fn invalidate_context_input(
    context: *const ort::OrtKernelContext,
    index: usize,
) -> ort::OrtStatusPtr {
    boundary("invalidate_context_input", || {
        let (_, input) = unsafe { context_input(context, index)? };
        // Failure may involve malformed current geometry. Revoke the actual
        // registered owner without trying to certify that offending view.
        if let Some(backing) = input.retained_backing() {
            backing.invalidate_completion();
        }
        Ok(())
    })
}
unsafe extern "C" fn release(value: *mut NxrtOwnedInputBacking) -> ort::OrtStatusPtr {
    boundary("release", || {
        if !value.is_null() {
            unsafe {
                drop(Box::from_raw(value.cast::<OwnedInput>()));
            }
        }
        Ok(())
    })
}

#[cfg(test)]
#[path = "input_backing_tests.rs"]
mod tests;
