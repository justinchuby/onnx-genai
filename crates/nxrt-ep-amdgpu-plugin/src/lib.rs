//! Dynamic ORT EP ABI entry points for the Linux AMD GPU provider.

#[cfg(target_os = "linux")]
mod registration;
#[cfg(target_os = "linux")]
mod semantic_state;
