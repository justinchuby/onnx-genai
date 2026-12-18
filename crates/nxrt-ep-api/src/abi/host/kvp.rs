//! Host-owned `OrtKeyValuePairs` storage for the ORT Plugin EP C ABI.

use std::ffi::{CStr, CString, c_char};
use std::ptr;

use nxrt_ort_sys as ort;

use super::status_error;

#[repr(C)]
pub(in crate::abi) struct HostKeyValuePairs {
    entries: Vec<(CString, CString)>,
    key_ptrs: Vec<*const c_char>,
    val_ptrs: Vec<*const c_char>,
}

// SAFETY: HostKeyValuePairs owns its CStrings and only exposes raw pointers into
// those owned buffers while synchronized by the ORT ABI ownership contract.
unsafe impl Send for HostKeyValuePairs {}
unsafe impl Sync for HostKeyValuePairs {}

impl HostKeyValuePairs {
    pub(in crate::abi) fn new() -> Self {
        Self {
            entries: Vec::new(),
            key_ptrs: Vec::new(),
            val_ptrs: Vec::new(),
        }
    }

    pub(in crate::abi) fn from_pairs(pairs: impl IntoIterator<Item = (CString, CString)>) -> Self {
        let mut kvp = Self::new();
        for (k, v) in pairs {
            kvp.insert(k, v);
        }
        kvp
    }

    pub(in crate::abi) fn clone_from_ort(src: *const ort::OrtKeyValuePairs) -> Option<Self> {
        if src.is_null() {
            return None;
        }
        // SAFETY: `src` is a live HostKeyValuePairs created via our OrtApi.
        let src = unsafe { &*src.cast::<Self>() };
        Some(Self::from_pairs(src.entries.iter().cloned()))
    }

    pub(in crate::abi) fn as_ort(&self) -> *const ort::OrtKeyValuePairs {
        ptr::from_ref(self).cast()
    }

    /// `pairs` must be null or a live `OrtKeyValuePairs` created by this host.
    pub(in crate::abi) unsafe fn is_empty_ort(pairs: *const ort::OrtKeyValuePairs) -> bool {
        pairs.is_null() || unsafe { (*pairs.cast::<Self>()).entries.is_empty() }
    }

    fn rebuild_ptrs(&mut self) {
        self.key_ptrs.clear();
        self.val_ptrs.clear();
        self.key_ptrs.reserve(self.entries.len());
        self.val_ptrs.reserve(self.entries.len());
        for (k, v) in &self.entries {
            self.key_ptrs.push(k.as_ptr());
            self.val_ptrs.push(v.as_ptr());
        }
    }

    pub(in crate::abi) fn insert(&mut self, key: CString, value: CString) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| *k == key) {
            *existing = value;
        } else {
            self.entries.push((key, value));
        }
        self.rebuild_ptrs();
    }

    pub(in crate::abi) fn get(&self, key: &CStr) -> Option<&CStr> {
        self.entries
            .iter()
            .find(|(k, _)| k.as_c_str() == key)
            .map(|(_, v)| v.as_c_str())
    }

    pub(in crate::abi) fn remove(&mut self, key: &CStr) {
        if let Some(index) = self.entries.iter().position(|(k, _)| k.as_c_str() == key) {
            self.entries.remove(index);
            self.rebuild_ptrs();
        }
    }
}

pub(super) unsafe extern "C" fn host_create_kvp(out: *mut *mut ort::OrtKeyValuePairs) {
    if out.is_null() {
        return;
    }
    unsafe {
        *out = Box::into_raw(Box::new(HostKeyValuePairs::new())).cast();
    }
}

pub(super) unsafe extern "C" fn host_add_kvp(
    kvps: *mut ort::OrtKeyValuePairs,
    key: *const c_char,
    value: *const c_char,
) {
    if kvps.is_null() || key.is_null() || value.is_null() {
        return;
    }
    let kvps = unsafe { &mut *kvps.cast::<HostKeyValuePairs>() };
    let key = unsafe { CStr::from_ptr(key) }.to_owned();
    let value = unsafe { CStr::from_ptr(value) }.to_owned();
    kvps.insert(key, value);
}

pub(super) unsafe extern "C" fn host_get_kvp(
    kvps: *const ort::OrtKeyValuePairs,
    key: *const c_char,
) -> *const c_char {
    if kvps.is_null() || key.is_null() {
        return ptr::null();
    }
    let kvps = unsafe { &*kvps.cast::<HostKeyValuePairs>() };
    let key = unsafe { CStr::from_ptr(key) };
    kvps.get(key).map_or(ptr::null(), CStr::as_ptr)
}

pub(super) unsafe extern "C" fn host_get_kvps(
    kvps: *const ort::OrtKeyValuePairs,
    keys: *mut *const *const c_char,
    values: *mut *const *const c_char,
    num_entries: *mut usize,
) {
    if num_entries.is_null() {
        return;
    }
    if kvps.is_null() {
        unsafe {
            *num_entries = 0;
            if !keys.is_null() {
                *keys = ptr::null();
            }
            if !values.is_null() {
                *values = ptr::null();
            }
        }
        return;
    }
    let kvps = unsafe { &*kvps.cast::<HostKeyValuePairs>() };
    unsafe {
        *num_entries = kvps.entries.len();
        if !keys.is_null() {
            *keys = kvps.key_ptrs.as_ptr();
        }
        if !values.is_null() {
            *values = kvps.val_ptrs.as_ptr();
        }
    }
}

pub(super) unsafe extern "C" fn host_remove_kvp(
    kvps: *mut ort::OrtKeyValuePairs,
    key: *const c_char,
) {
    if kvps.is_null() || key.is_null() {
        return;
    }
    // Copy key before mutating so pointers returned by GetKeyValuePairs remain safe.
    let owned_key = unsafe { CStr::from_ptr(key) }.to_owned();
    let kvps = unsafe { &mut *kvps.cast::<HostKeyValuePairs>() };
    kvps.remove(owned_key.as_c_str());
}

pub(super) unsafe extern "C" fn host_release_kvp(kvps: *mut ort::OrtKeyValuePairs) {
    if !kvps.is_null() {
        unsafe {
            drop(Box::from_raw(kvps.cast::<HostKeyValuePairs>()));
        }
    }
}

pub(super) unsafe extern "C" fn host_get_env_config_entries(
    out: *mut *mut ort::OrtKeyValuePairs,
) -> ort::OrtStatusPtr {
    if out.is_null() {
        return status_error(
            "GetEnvConfigEntries: output pointer is null; pass writable OrtKeyValuePairs storage",
        );
    }
    unsafe {
        *out = Box::into_raw(Box::new(HostKeyValuePairs::new())).cast();
    }
    ptr::null_mut()
}
