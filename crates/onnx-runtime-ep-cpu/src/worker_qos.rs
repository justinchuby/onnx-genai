//! Cross-platform interactive QoS / scheduling priority hints for CPU compute
//! worker threads.
//!
//! Keeps desktop compositors, window servers, and HID input threads smoothly
//! preempting spinning CPU inference workers while preserving full P-core
//! speed on Apple Silicon and zero interference on headless Linux servers:
//! - **macOS**: `pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)`
//!   (runs on P-cores at full clock speed, strictly below
//!   `QOS_CLASS_USER_INTERACTIVE` used by WindowServer/UI).
//! - **Windows**: `SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)`.
//! - **Linux desktop** (`DISPLAY` or `WAYLAND_DISPLAY` set): lowers only the
//!   calling worker thread's niceness by `+2` (capped at `+5`) via
//!   `setpriority(PRIO_PROCESS, 0, ...)`.
//! - **Headless Linux server / container**: no-op (keeps native priority `0`).
//!
//! Opt out globally with `ONNX_GENAI_CPU_WORKER_QOS=0`.

/// Returns whether worker QoS adjustment is enabled by environment policy.
pub(crate) fn worker_qos_enabled() -> bool {
    std::env::var_os("ONNX_GENAI_CPU_WORKER_QOS").as_deref() != Some(std::ffi::OsStr::new("0"))
}

/// Apply the platform-appropriate interactive-friendly scheduling class to the
/// calling CPU compute worker thread. Best-effort and infallible.
pub(crate) fn configure_current_worker_qos() {
    if !worker_qos_enabled() {
        return;
    }

    #[cfg(all(target_os = "macos", not(miri)))]
    {
        // QOS_CLASS_USER_INITIATED = 0x19 (Apple <sys/qos.h>).
        // Runs on performance cores while staying below QOS_CLASS_USER_INTERACTIVE (0x21).
        const QOS_CLASS_USER_INITIATED: u32 = 0x19;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(
                qos_class: u32,
                relative_priority: libc::c_int,
            ) -> libc::c_int;
        }
        // SAFETY: POSIX/Darwin thread-local QoS syscall taking scalar values only.
        let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) };
    }

    #[cfg(all(target_os = "windows", not(miri)))]
    {
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
        }
        // SAFETY: `GetCurrentThread()` returns a pseudo-handle valid for the calling thread.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
            || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if has_display {
            // SAFETY: On Linux `setpriority(PRIO_PROCESS, 0, ...)` adjusts only
            // the calling thread's niceness. Clear `errno` before `getpriority`
            // because `-1` is both a valid nice value and the error sentinel;
            // only lower priority (increase nice) when currently `< 5`.
            unsafe {
                let errno_ptr = libc::__errno_location();
                *errno_ptr = 0;
                let current = libc::getpriority(libc::PRIO_PROCESS, 0);
                if *errno_ptr == 0 && current < 5 {
                    let target = (current + 2).min(5);
                    let _ = libc::setpriority(libc::PRIO_PROCESS, 0, target);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configure_worker_qos_succeeds_without_panicking_on_spawned_thread() {
        std::thread::spawn(|| {
            configure_current_worker_qos();
        })
        .join()
        .expect("worker QoS configuration must never panic");
    }
}
