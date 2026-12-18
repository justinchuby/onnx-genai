use std::ffi::OsString;

pub(crate) fn var(name: &str) -> Option<String> {
    var_os(name)?.into_string().ok()
}

pub(crate) fn var_os(name: &str) -> Option<OsString> {
    #[cfg(any(test, feature = "bench-tuning"))]
    {
        std::env::var_os(name)
    }
    #[cfg(not(any(test, feature = "bench-tuning")))]
    {
        let _ = name;
        None
    }
}
