//! Immutable session entries exposed only during the plugin's cold CreateEp call.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr;
use std::sync::Arc;

use onnx_runtime_ort_sys as ort;

use crate::error::{EpError, Result};

/// Validated UTF-8 session entries for an ORT plugin factory.
///
/// The plugin copies settings during CreateEp, as required by the ORT ABI.
/// Cached kernel execution does not consult this owner. A lazy cold compile
/// may create another configured EP instance. Options are not a resource ledger.
#[derive(Clone, Default, Eq, PartialEq)]
pub struct PluginSessionOptions {
    entries: Arc<BTreeMap<CString, CString>>,
    pub(super) pre_factory: Arc<BTreeMap<CString, CString>>,
}

const PRE_FACTORY_PREFIX: &str = "nxrt.pre_factory.";

/// Host-owned CreateEp marker for the staged Device partition profile.
pub const STAGED_DEVICE_PARTITIONS: &CStr = c"nxrt.internal.staged_device_partitions";

impl std::fmt::Debug for PluginSessionOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Generic provider options may contain credentials; never print values.
        f.debug_struct("PluginSessionOptions")
            .field("keys", &self.entries.keys().collect::<Vec<_>>())
            .field(
                "pre_factory_keys",
                &self.pre_factory.keys().collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl PluginSessionOptions {
    /// Validate configuration before loading or invoking native plugin code.
    ///
    /// Entries prefixed `nxrt.pre_factory.` opt in to the plugin's
    /// `nxrt_ep_configure_v1` hook before factory creation. The prefix is
    /// removed; the plugin defines the meanings of the remaining keys and values.
    /// The hook has C signature
    /// `uint32_t(const char *const *keys, const char *const *values, size_t count)`.
    /// It borrows parallel arrays of NUL-terminated UTF-8 strings for the call.
    /// Zero permits factory creation; any other result stops loading. The hook
    /// is not called when no entries opt in and should tolerate repeated calls.
    pub fn new(entries: impl IntoIterator<Item = (String, String)>) -> Result<Self> {
        let mut options = BTreeMap::new();
        let mut pre_factory = BTreeMap::new();
        for (key, value) in entries {
            let (key, target) = match key.strip_prefix(PRE_FACTORY_PREFIX) {
                Some(key) => (key, &mut pre_factory),
                None => (key.as_str(), &mut options),
            };
            if key.is_empty() {
                return Err(EpError::KernelFailed("plugin session configuration has an empty key; provide a nonempty UTF-8 configuration key".into()));
            }
            let key = CString::new(key).map_err(|_| {
                EpError::KernelFailed(
                    "plugin session configuration key contains NUL; use a NUL-free UTF-8 key"
                        .into(),
                )
            })?;
            let value = CString::new(value).map_err(|_| EpError::KernelFailed(format!("plugin session configuration value for {key:?} contains NUL; use a NUL-free UTF-8 value")))?;
            if target.insert(key.clone(), value).is_some() {
                return Err(EpError::KernelFailed(format!(
                    "plugin session configuration repeats key {key:?}; provide each key once"
                )));
            }
        }
        Ok(Self {
            entries: Arc::new(options),
            pre_factory: Arc::new(pre_factory),
        })
    }

    pub(super) fn as_ort(&self) -> *const ort::OrtSessionOptions {
        (self as *const Self).cast()
    }

    /// Look up a validated UTF-8 session config entry by key.
    pub fn get(&self, key: &str) -> Option<&str> {
        let key = CString::new(key).ok()?;
        self.entries.get(&key)?.to_str().ok()
    }

    /// Iterate over all validated UTF-8 session config entries in sorted key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.entries
            .iter()
            .filter_map(|(k, v)| Some((k.to_str().ok()?, v.to_str().ok()?)))
    }

    /// Iterate over all validated UTF-8 `nxrt.pre_factory.*` entries (with
    /// prefix stripped) in sorted key order.
    pub fn pre_factory_iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.pre_factory
            .iter()
            .filter_map(|(k, v)| Some((k.to_str().ok()?, v.to_str().ok()?)))
    }

    /// Return a cloned options map with `key` inserted or overwritten.
    pub fn with_entry(&self, key: &str, value: &str) -> Result<Self> {
        if key.is_empty() {
            return Err(EpError::KernelFailed(
                "plugin session configuration has an empty key; provide a nonempty UTF-8 key"
                    .into(),
            ));
        }
        let key = CString::new(key).map_err(|_| {
            EpError::KernelFailed(
                "plugin session configuration key contains NUL; use a NUL-free UTF-8 key".into(),
            )
        })?;
        let value = CString::new(value).map_err(|_| {
            EpError::KernelFailed(
                "plugin session configuration value contains NUL; use a NUL-free UTF-8 value"
                    .into(),
            )
        })?;
        let mut next = self.clone();
        Arc::make_mut(&mut next.entries).insert(key, value);
        Ok(next)
    }

    /// Return a cloned options map with any listed keys removed.
    #[must_use]
    pub fn without_entries(&self, keys: &[&str]) -> Self {
        let mut next = self.clone();
        let map = Arc::make_mut(&mut next.entries);
        for &key in keys {
            if let Ok(c) = CString::new(key) {
                map.remove(&c);
            }
        }
        next
    }

    pub(super) fn with_staged_marker(mut self, enabled: bool) -> Self {
        if !enabled && !self.entries.contains_key(STAGED_DEVICE_PARTITIONS) {
            return self;
        }
        let entries = Arc::make_mut(&mut self.entries);
        entries.remove(STAGED_DEVICE_PARTITIONS);
        if enabled {
            entries.insert(STAGED_DEVICE_PARTITIONS.to_owned(), c"1".to_owned());
        }
        self
    }

    /// Standard ORT plugin EP provider options live under `ep.<lowercase(ep_name)>.<key>`.
    /// Mirror bare provider keys (those without a `.` namespace) under that prefix when
    /// not already present, preserving explicit namespaced keys (e.g. `ep.*`, `session.*`).
    pub(super) fn with_ep_prefix(mut self, ep_name: Option<&str>) -> Self {
        let Some(ep_name) = ep_name.filter(|name| !name.is_empty()) else {
            return self;
        };
        let prefix = format!("ep.{}.", ep_name.to_ascii_lowercase());
        let bare: Vec<(CString, CString)> = self
            .entries
            .iter()
            .filter_map(|(k, v)| {
                let key_str = k.to_str().ok()?;
                if key_str.contains('.') {
                    return None;
                }
                let prefixed = CString::new(format!("{prefix}{key_str}")).ok()?;
                if self.entries.contains_key(&prefixed) {
                    return None;
                }
                Some((prefixed, v.clone()))
            })
            .collect();
        if !bare.is_empty() {
            let entries = Arc::make_mut(&mut self.entries);
            for (k, v) in bare {
                entries.insert(k, v);
            }
        }
        self
    }
}

fn invalid(message: &str) -> *mut ort::OrtStatus {
    let text = CString::new(message).expect("static diagnostic is NUL-free");
    // SAFETY: the host API is process-lived and CreateStatus copies the text.
    unsafe {
        ((*super::host::ort_api()).CreateStatus.unwrap())(ort::ORT_INVALID_ARGUMENT, text.as_ptr())
    }
}

unsafe fn entry<'a>(
    options: *const ort::OrtSessionOptions,
    key: *const c_char,
) -> std::result::Result<Option<&'a CStr>, *mut ort::OrtStatus> {
    if options.is_null() || key.is_null() {
        return Err(invalid(
            "plugin session options/key is null; use the live options and a NUL-terminated UTF-8 key during CreateEp",
        ));
    }
    // SAFETY: CreateEp receives this host's live PluginSessionOptions owner;
    // the ABI caller supplies a readable NUL-terminated key for this call.
    let options = unsafe { &*options.cast::<PluginSessionOptions>() };
    let key = unsafe { CStr::from_ptr(key) };
    if key.to_str().is_err() {
        return Err(invalid(
            "plugin session configuration key is not UTF-8; use a UTF-8 key",
        ));
    }
    Ok(options.entries.get(key).map(CString::as_c_str))
}

pub(super) unsafe extern "C" fn has_entry(
    options: *const ort::OrtSessionOptions,
    key: *const c_char,
    out: *mut c_int,
) -> *mut ort::OrtStatus {
    if out.is_null() {
        return invalid("HasSessionConfigEntry output is null; provide a writable int output");
    }
    unsafe { *out = 0 };
    match unsafe { entry(options, key) } {
        Ok(value) => {
            unsafe { *out = i32::from(value.is_some()) };
            ptr::null_mut()
        }
        Err(status) => status,
    }
}

pub(super) unsafe extern "C" fn get_entry(
    options: *const ort::OrtSessionOptions,
    key: *const c_char,
    value: *mut c_char,
    size: *mut usize,
) -> *mut ort::OrtStatus {
    if size.is_null() {
        return invalid("GetSessionConfigEntry size is null; provide writable buffer-size storage");
    }
    let entry = match unsafe { entry(options, key) } {
        Ok(Some(entry)) => entry,
        Ok(None) => {
            return invalid(
                "GetSessionConfigEntry key does not exist; check HasSessionConfigEntry before requesting the value",
            );
        }
        Err(status) => return status,
    };
    let bytes = entry.to_bytes_with_nul();
    // A null-buffer query only writes size; the caller need not initialize it.
    let available = if value.is_null() { 0 } else { unsafe { *size } };
    unsafe { *size = bytes.len() };
    if value.is_null() {
        return ptr::null_mut();
    }
    if available < bytes.len() {
        return invalid(
            "GetSessionConfigEntry buffer is too small; allocate the returned size including the NUL terminator and retry",
        );
    }
    // SAFETY: the caller promises available writable bytes; the checked size
    // includes the terminator and source options are immutable for this call.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), value.cast(), bytes.len()) };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn create_options(
    out: *mut *mut ort::OrtSessionOptions,
) -> *mut ort::OrtStatus {
    if out.is_null() {
        return invalid("CreateSessionOptions output is null; pass writable storage");
    }
    unsafe {
        *out = Box::into_raw(Box::new(PluginSessionOptions::default())).cast();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn clone_options(
    in_options: *const ort::OrtSessionOptions,
    out: *mut *mut ort::OrtSessionOptions,
) -> *mut ort::OrtStatus {
    if in_options.is_null() || out.is_null() {
        return invalid("CloneSessionOptions: null input or output; pass live session options");
    }
    let cloned = unsafe { (*in_options.cast::<PluginSessionOptions>()).clone() };
    unsafe {
        *out = Box::into_raw(Box::new(cloned)).cast();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn add_entry(
    options: *mut ort::OrtSessionOptions,
    key: *const c_char,
    value: *const c_char,
) -> *mut ort::OrtStatus {
    if options.is_null() || key.is_null() || value.is_null() {
        return invalid("AddSessionConfigEntry: null options, key, or value");
    }
    let key = unsafe { CStr::from_ptr(key) };
    let value = unsafe { CStr::from_ptr(value) };
    if key.to_bytes().is_empty() || key.to_str().is_err() || value.to_str().is_err() {
        return invalid(
            "AddSessionConfigEntry: key must be nonempty UTF-8 and value must be UTF-8",
        );
    }
    let options = unsafe { &mut *options.cast::<PluginSessionOptions>() };
    Arc::make_mut(&mut options.entries).insert(key.to_owned(), value.to_owned());
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn release_options(options: *mut ort::OrtSessionOptions) {
    if !options.is_null() {
        unsafe {
            drop(Box::from_raw(options.cast::<PluginSessionOptions>()));
        }
    }
}

pub(super) unsafe extern "C" fn get_config_entries(
    options: *const ort::OrtSessionOptions,
    out: *mut *mut ort::OrtKeyValuePairs,
) -> *mut ort::OrtStatus {
    if options.is_null() || out.is_null() {
        return invalid("GetSessionOptionsConfigEntries: null options or output");
    }
    let options = unsafe { &*options.cast::<PluginSessionOptions>() };
    let kvp = super::host::HostKeyValuePairs::from_pairs(
        options.entries.iter().map(|(k, v)| (k.clone(), v.clone())),
    );
    unsafe {
        *out = Box::into_raw(Box::new(kvp)).cast();
    }
    ptr::null_mut()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_native_profile_controls_the_staged_marker() {
        let supplied = PluginSessionOptions::new([(
            STAGED_DEVICE_PARTITIONS.to_str().unwrap().into(),
            "malformed".into(),
        )])
        .unwrap();
        let strict = supplied.clone().with_staged_marker(false);
        assert!(!strict.entries.contains_key(STAGED_DEVICE_PARTITIONS));
        let staged = supplied.with_staged_marker(true);
        assert_eq!(
            staged
                .entries
                .get(STAGED_DEVICE_PARTITIONS)
                .map(CString::as_c_str),
            Some(c"1")
        );
    }

    #[test]
    fn ep_prefix_mirrors_bare_provider_keys_without_overwriting_explicit_entries() {
        let options = PluginSessionOptions::new([
            ("backend_path".into(), "QnnHtp.dll".into()),
            ("ep.context_enable".into(), "1".into()),
            ("ep.myep.mode".into(), "explicit".into()),
            ("mode".into(), "bare".into()),
        ])
        .unwrap()
        .with_ep_prefix(Some("MyEp"));
        assert_eq!(options.get("ep.myep.backend_path"), Some("QnnHtp.dll"));
        assert_eq!(options.get("backend_path"), Some("QnnHtp.dll"));
        assert_eq!(options.get("ep.context_enable"), Some("1"));
        assert_eq!(options.get("ep.myep.ep.context_enable"), None);
        assert_eq!(options.get("ep.myep.mode"), Some("explicit"));
    }

    fn options() -> PluginSessionOptions {
        PluginSessionOptions::new([
            ("ep.test.cache".into(), "512".into()),
            ("ep.test.empty".into(), "".into()),
            ("ep.test.unicode".into(), "内存".into()),
        ])
        .unwrap()
    }

    #[test]
    fn option_keys_and_values_are_validated_without_disclosing_values() {
        for entries in [
            vec![("".into(), "secret".into())],
            vec![("a\0b".into(), "secret".into())],
            vec![("key".into(), "secret\0value".into())],
            vec![("key".into(), "x".into()), ("key".into(), "y".into())],
        ] {
            let error = PluginSessionOptions::new(entries).unwrap_err().to_string();
            assert!(!error.contains("secret"));
        }
        let value = PluginSessionOptions::new([("token".into(), "secret".into())]).unwrap();
        assert!(!format!("{value:?}").contains("secret"));
    }

    #[test]
    fn session_values_obey_ort_size_query_copy_and_missing_contract() {
        let options = options();
        let api = unsafe { &*super::super::host::ort_api() };
        let has = api.HasSessionConfigEntry.unwrap();
        let get = api.GetSessionConfigEntry.unwrap();
        for (key, expected) in [
            (c"ep.test.cache", c"512"),
            (c"ep.test.empty", c""),
            (c"ep.test.unicode", c"内存"),
        ] {
            let mut present = 0;
            assert!(unsafe { has(options.as_ort(), key.as_ptr(), &mut present) }.is_null());
            assert_eq!(present, 1);
            let mut size = 0;
            assert!(
                unsafe { get(options.as_ort(), key.as_ptr(), ptr::null_mut(), &mut size) }
                    .is_null()
            );
            assert_eq!(size, expected.to_bytes_with_nul().len());
            let mut bytes = vec![0x55u8; size];
            let mut short = size - 1;
            let status = unsafe {
                get(
                    options.as_ort(),
                    key.as_ptr(),
                    bytes.as_mut_ptr().cast(),
                    &mut short,
                )
            };
            assert!(!status.is_null());
            assert_eq!(bytes, vec![0x55; size]);
            assert_eq!(short, size);
            unsafe { api.ReleaseStatus.unwrap()(status) };
            assert!(
                unsafe {
                    get(
                        options.as_ort(),
                        key.as_ptr(),
                        bytes.as_mut_ptr().cast(),
                        &mut size,
                    )
                }
                .is_null()
            );
            assert_eq!(bytes, expected.to_bytes_with_nul());
        }
        let mut present = 9;
        assert!(unsafe { has(options.as_ort(), c"absent".as_ptr(), &mut present) }.is_null());
        assert_eq!(present, 0);
        let mut size = 0;
        let status = unsafe {
            get(
                options.as_ort(),
                c"absent".as_ptr(),
                ptr::null_mut(),
                &mut size,
            )
        };
        assert!(!status.is_null());
        unsafe { api.ReleaseStatus.unwrap()(status) };
    }

    #[test]
    fn invalid_ffi_arguments_fail_before_writing_any_value_buffer() {
        let options = options();
        let api = unsafe { &*super::super::host::ort_api() };
        let mut present = 1;
        let mut size = 0;
        let statuses = [
            unsafe { has_entry(ptr::null(), c"x".as_ptr(), &mut present) },
            unsafe { has_entry(options.as_ort(), ptr::null(), &mut present) },
            unsafe { has_entry(options.as_ort(), c"x".as_ptr(), ptr::null_mut()) },
            unsafe {
                get_entry(
                    options.as_ort(),
                    c"x".as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            unsafe {
                get_entry(
                    options.as_ort(),
                    c"\xff".as_ptr(),
                    ptr::null_mut(),
                    &mut size,
                )
            },
        ];
        for status in statuses {
            assert!(!status.is_null());
            assert_eq!(
                unsafe { api.GetErrorCode.unwrap()(status) },
                ort::ORT_INVALID_ARGUMENT
            );
            unsafe { api.ReleaseStatus.unwrap()(status) };
        }
        assert_eq!(present, 0);
    }
}
