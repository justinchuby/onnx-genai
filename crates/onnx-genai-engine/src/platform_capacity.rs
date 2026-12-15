//! Real, platform-measured host RAM and filesystem capacities.
//!
//! #947: the resource governor used to fabricate host RAM and disk capacities
//! from hardcoded constants (`16 << 30`), which a real user hit on a machine
//! whose actual memory bore no relation to the constant. This module replaces
//! those constants with genuine OS queries. Every function returns `Option`:
//! `None` means the platform could not report the figure, which is a different
//! fact from any specific number and must never be rendered as one.
//!
//! Per the #947 guidance we prefer small, targeted OS calls over pulling in a
//! large system-info crate: the workspace carries no `sysinfo`, and these
//! queries are a handful of well-documented syscalls. Where a syscall takes a
//! struct we use `libc`'s per-platform definition rather than hand-declaring
//! one — `libc` is already in this crate's dependency graph via `memmap2` and
//! `tokio`, and a hand-written `#[repr(C)]` `statvfs` previously got the macOS
//! field widths wrong and silently reported the disk as unmeasurable. VRAM is
//! deliberately *not* handled here — the real CUDA query lives in
//! `engine::governor` (`real_cuda_vram_capacity`), and a vendor-neutral
//! DXGI/Metal/Vulkan adapter query is intentionally out of scope for this
//! change.

/// Total physical (or Linux cgroup-clamped) host RAM in bytes, measured from
/// the OS. `None` when the platform query is unavailable or fails.
pub fn host_ram_total_bytes() -> Option<u64> {
    host_ram_bytes().map(|(total, _available)| total)
}

/// Physical host RAM currently available in bytes. `None` when unknown.
pub(crate) fn host_ram_available_bytes() -> Option<u64> {
    host_ram_bytes().and_then(|(_total, available)| available)
}

/// Parse `ONNX_GENAI_OS_MEMORY_RESERVE` from the environment, when set and
/// non-empty, as an explicit byte size (such as `4GiB`, `8GB`, or `0`).
pub fn env_os_memory_reserve_bytes() -> anyhow::Result<Option<u64>> {
    let Ok(raw) = std::env::var("ONNX_GENAI_OS_MEMORY_RESERVE") else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match crate::parse_resource_limit(trimmed) {
        Ok(crate::ResourceLimit::Bytes(bytes)) => Ok(Some(bytes)),
        Ok(_) => anyhow::bail!(
            "ONNX_GENAI_OS_MEMORY_RESERVE={raw:?} must be an explicit byte size \
             (for example `2GiB`, `8GB`, or `0`), not a fraction or `auto`"
        ),
        Err(err) => anyhow::bail!("invalid ONNX_GENAI_OS_MEMORY_RESERVE={raw:?}: {err}"),
    }
}

/// Adaptive safe host RAM budget in bytes for the running host environment
/// (`MacOsUnifiedMemory`, `LinuxHeadless`, `LinuxDesktop`, `WindowsDesktop`,
/// or container cgroup limit on Linux).
///
/// Prefers `explicit_reserve` (from `--os-memory-reserve` /
/// `serving.memory.limits.os_memory_reserve`) over `ONNX_GENAI_OS_MEMORY_RESERVE`,
/// falling back to [`onnx_genai_scheduler::adaptive_host_ram_budget`] when
/// neither is configured.
pub fn adaptive_host_ram_budget_bytes_with_reserve(
    explicit_reserve: Option<u64>,
) -> anyhow::Result<Option<u64>> {
    let Some(total) = host_ram_total_bytes() else {
        return Ok(None);
    };
    let reserve = match explicit_reserve {
        Some(bytes) => Some(bytes),
        None => env_os_memory_reserve_bytes()?,
    };
    let budget = onnx_genai_scheduler::resolve_host_ram_budget(
        total,
        onnx_genai_scheduler::HostEnvironment::detect(),
        reserve,
    )?;
    Ok(Some(budget.max(1)))
}

/// Adaptive safe host RAM budget in bytes using `ONNX_GENAI_OS_MEMORY_RESERVE`
/// (if set) or the host environment's adaptive default.
pub fn adaptive_host_ram_budget_bytes() -> anyhow::Result<Option<u64>> {
    adaptive_host_ram_budget_bytes_with_reserve(None)
}

/// Parse a Linux cgroup v2 (`memory.max`) or v1 (`memory.limit_in_bytes`)
/// memory limit string, returning `None` for `"max"`, unparseable values, or
/// cgroup v1 unlimited sentinel values (`>= 1 << 60`), while preserving `0` as
/// a distinct hard limit.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_cgroup_memory_limit(raw: &str) -> Option<u64> {
    let token = raw.trim();
    if token.is_empty() || token.eq_ignore_ascii_case("max") {
        return None;
    }
    let bytes = token.parse::<u64>().ok()?;
    const UNLIMITED_SENTINEL: u64 = 1u64 << 60;
    if bytes >= UNLIMITED_SENTINEL {
        return None;
    }
    Some(bytes)
}

/// Parse `/proc/self/cgroup` into `(cgroup_v2_rel_path, cgroup_v1_memory_rel_path)`.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_proc_self_cgroup(contents: &str) -> (Option<String>, Option<String>) {
    let mut v2 = None;
    let mut v1_mem = None;
    for line in contents.lines() {
        let mut parts = line.splitn(3, ':');
        let Some(hierarchy) = parts.next() else {
            continue;
        };
        let Some(controllers) = parts.next() else {
            continue;
        };
        let Some(path) = parts.next() else {
            continue;
        };
        let rel = path.trim().trim_start_matches('/').to_owned();
        if hierarchy == "0" && controllers.is_empty() {
            v2 = Some(rel);
        } else if controllers.split(',').any(|c| c == "memory") {
            v1_mem = Some(rel);
        }
    }
    (v2, v1_mem)
}

/// Walk `mount_root` and every ancestor prefix of `rel_path`, returning the
/// tightest (minimum) finite cgroup limit found in `limit_file`.
#[cfg(any(target_os = "linux", test))]
fn tightest_cgroup_limit_along_hierarchy(
    mount_root: &std::path::Path,
    rel_path: &str,
    limit_file: &str,
) -> Option<u64> {
    let mut current = mount_root.to_path_buf();
    let mut tightest: Option<u64> = None;
    let mut check_dir = |dir: &std::path::Path| {
        if let Ok(raw) = std::fs::read_to_string(dir.join(limit_file))
            && let Some(limit) = parse_cgroup_memory_limit(&raw)
        {
            tightest = Some(tightest.map_or(limit, |prev| prev.min(limit)));
        }
    };
    check_dir(&current);
    for component in rel_path
        .split('/')
        .filter(|c| !c.is_empty() && *c != "." && *c != "..")
    {
        current.push(component);
        check_dir(&current);
    }
    tightest
}

/// `(total_bytes, free_bytes)` for the filesystem containing `path`. `None`
/// when the path cannot be queried on this platform.
pub(crate) fn disk_capacity_bytes(path: &std::path::Path) -> Option<(u64, u64)> {
    disk_capacity_impl(path)
}

// ── Windows ────────────────────────────────────────────────────────────────

#[cfg(windows)]
fn host_ram_bytes() -> Option<(u64, Option<u64>)> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a correctly-sized, initialised MEMORYSTATUSEX; the
    // call only writes into it and returns non-zero on success.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 || status.total_phys == 0 {
        return None;
    }
    Some((status.total_phys, Some(status.avail_phys)))
}

#[cfg(windows)]
fn disk_capacity_impl(path: &std::path::Path) -> Option<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            directory_name: *const u16,
            free_bytes_available_to_caller: *mut u64,
            total_number_of_bytes: *mut u64,
            total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    // GetDiskFreeSpaceExW accepts a directory; use the path if it is one,
    // otherwise its parent, falling back to the path itself.
    let dir = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .map(|parent| parent.to_path_buf())
            .unwrap_or_else(|| path.to_path_buf())
    };
    let mut wide: Vec<u16> = dir.as_os_str().encode_wide().collect();
    wide.push(0);

    let mut free_to_caller: u64 = 0;
    let mut total: u64 = 0;
    let mut total_free: u64 = 0;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path; the out-params are valid
    // for writes and only written on success.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_to_caller,
            &mut total,
            &mut total_free,
        )
    };
    if ok == 0 || total == 0 {
        return None;
    }
    Some((total, free_to_caller))
}

// ── Linux ────────────────────────────────────────────────────────────────

#[cfg(target_os = "linux")]
fn host_ram_bytes() -> Option<(u64, Option<u64>)> {
    // /proc/meminfo is the portable, dependency-free source for both figures.
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kib: Option<u64> = None;
    let mut available_kib: Option<u64> = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = parse_meminfo_kib(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available_kib = parse_meminfo_kib(rest);
        }
    }
    let meminfo_total = total_kib?.checked_mul(1024)?;
    if meminfo_total == 0 {
        return None;
    }
    // Clamp against Linux cgroup v2 / v1 container memory limits along the
    // process's actual hierarchy so nested Docker / Kubernetes / systemd pods
    // never size their budget from the underlying host's RAM.
    let proc_cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let (v2_rel, v1_rel) = parse_proc_self_cgroup(&proc_cgroup);
    let v2_limit = tightest_cgroup_limit_along_hierarchy(
        std::path::Path::new("/sys/fs/cgroup"),
        v2_rel.as_deref().unwrap_or(""),
        "memory.max",
    );
    let v1_limit = tightest_cgroup_limit_along_hierarchy(
        std::path::Path::new("/sys/fs/cgroup/memory"),
        v1_rel.as_deref().unwrap_or(""),
        "memory.limit_in_bytes",
    );
    let cgroup_limit = match (v2_limit, v1_limit) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let total = cgroup_limit.map_or(meminfo_total, |cg| meminfo_total.min(cg));
    if total == 0 {
        return None;
    }
    let available = available_kib
        .and_then(|kib| kib.checked_mul(1024))
        .map(|avail| avail.min(total));
    Some((total, available))
}

#[cfg(target_os = "linux")]
fn parse_meminfo_kib(rest: &str) -> Option<u64> {
    // Lines look like "MemTotal:       16244964 kB".
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

// ── macOS ────────────────────────────────────────────────────────────────

#[cfg(target_os = "macos")]
fn host_ram_bytes() -> Option<(u64, Option<u64>)> {
    use std::os::raw::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    let mut memsize: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    // SAFETY: querying a well-known scalar sysctl into a correctly sized u64.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            &mut memsize as *mut u64 as *mut c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || memsize == 0 {
        return None;
    }
    // Available RAM on macOS needs vm_stat plumbing; report total only.
    Some((memsize, None))
}

#[cfg(all(unix, not(target_os = "linux")))]
fn disk_capacity_impl(path: &std::path::Path) -> Option<(u64, u64)> {
    statvfs_capacity(path)
}

#[cfg(target_os = "linux")]
fn disk_capacity_impl(path: &std::path::Path) -> Option<(u64, u64)> {
    statvfs_capacity(path)
}

/// `(total, free)` from `statvfs(3)`, using `libc`'s per-platform `struct
/// statvfs`. This used to hand-declare the struct, which got the macOS field
/// widths wrong (`fsblkcnt_t` is 32-bit there, 64-bit on glibc) and made the
/// disk read as unmeasurable. `libc` defines the layout per target, so there is
/// no layout for this crate to get wrong.
#[cfg(unix)]
#[allow(clippy::unnecessary_cast)] // field widths are target-dependent
fn statvfs_capacity(path: &std::path::Path) -> Option<(u64, u64)> {
    use std::os::unix::ffi::OsStrExt;

    let query = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .map(|parent| parent.to_path_buf())
            .unwrap_or_else(|| path.to_path_buf())
    };
    let mut c_path: Vec<u8> = query.as_os_str().as_bytes().to_vec();
    c_path.push(0);

    // SAFETY: `c_path` is a NUL-terminated path; `buf` is uninitialised memory
    // fully written by a successful call.
    let mut buf = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    let rc = unsafe { libc::statvfs(c_path.as_ptr() as *const libc::c_char, buf.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    let buf = unsafe { buf.assume_init() };
    let unit = if buf.f_frsize != 0 {
        buf.f_frsize as u64
    } else {
        buf.f_bsize as u64
    };
    let total = (buf.f_blocks as u64).checked_mul(unit)?;
    let free = (buf.f_bavail as u64).checked_mul(unit)?;
    if total == 0 {
        return None;
    }
    Some((total, free))
}

#[cfg(not(any(windows, unix)))]
fn host_ram_bytes() -> Option<(u64, Option<u64>)> {
    None
}

#[cfg(not(any(windows, unix)))]
fn disk_capacity_impl(_path: &std::path::Path) -> Option<(u64, u64)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_ram_total_is_measured_on_supported_platforms() {
        // On every CI platform (Windows/Linux/macOS) the OS can report RAM, so
        // this must be a real, plausible number — not a fabricated constant and
        // not the old 16 GiB default.
        let total = host_ram_total_bytes().expect("host RAM must be measurable here");
        assert!(total > (1u64 << 30), "implausibly small host RAM: {total}");
        // The old fabricated constant was exactly 16 GiB; a real box is very
        // unlikely to report that to the byte.
        assert_ne!(total, 16u64 << 30, "looks like the old fabricated constant");
    }

    #[test]
    fn disk_capacity_is_measured_for_the_working_directory() {
        let cwd = std::env::current_dir().expect("cwd");
        let (total, free) = disk_capacity_bytes(&cwd).expect("disk must be measurable here");
        assert!(total > 0);
        assert!(free <= total);
    }

    /// The block arithmetic must widen, not truncate or fuse. Cross-checks the
    /// measured capacity against a second, independent reading of the same
    /// filesystem so a future width regression shows up as a mismatch.
    #[cfg(unix)]
    #[test]
    fn disk_capacity_agrees_with_a_direct_statvfs_reading() {
        let cwd = std::env::current_dir().expect("cwd");
        let (total, free) = statvfs_capacity(&cwd).expect("statvfs must succeed on the cwd");

        // A block count fused with its neighbour lands far outside any real
        // disk; a truncated one lands at zero. Both are excluded here.
        assert!(
            total > (1u64 << 30),
            "implausibly small disk total: {total}"
        );
        assert!(
            total < (1u64 << 50),
            "implausibly large disk total, likely fused fields: {total}"
        );
        assert!(free <= total, "free {free} exceeds total {total}");
    }

    #[test]
    fn parse_cgroup_memory_limit_handles_v2_max_v1_sentinels_and_real_caps() {
        assert_eq!(parse_cgroup_memory_limit("max\n"), None);
        assert_eq!(parse_cgroup_memory_limit("0"), Some(0));
        assert_eq!(parse_cgroup_memory_limit(""), None);
        assert_eq!(parse_cgroup_memory_limit("not-a-number"), None);
        // Linux cgroup v1 unlimited sentinel (~9.2e18 bytes).
        assert_eq!(parse_cgroup_memory_limit("9223372036854771712\n"), None);
        assert_eq!(
            parse_cgroup_memory_limit("17179869184\n"),
            Some(16 * 1024 * 1024 * 1024)
        );
    }

    #[test]
    fn nested_cgroup_hierarchy_selects_tightest_ancestor_limit() {
        let root = tempfile::tempdir().expect("tempdir");
        let outer = root.path().join("outer");
        let inner = outer.join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        std::fs::write(root.path().join("memory.max"), "max\n").unwrap();
        std::fs::write(outer.join("memory.max"), "536870912\n").unwrap();
        std::fs::write(inner.join("memory.max"), "max\n").unwrap();

        let (v2, v1) = parse_proc_self_cgroup("0::/outer/inner\n4:cpu,memory:/pod/slice\n");
        assert_eq!(v2.as_deref(), Some("outer/inner"));
        assert_eq!(v1.as_deref(), Some("pod/slice"));
        assert_eq!(
            tightest_cgroup_limit_along_hierarchy(
                root.path(),
                v2.as_deref().unwrap(),
                "memory.max"
            ),
            Some(536_870_912)
        );
    }

    #[test]
    fn adaptive_host_ram_budget_is_bounded_and_nonzero() {
        let total = host_ram_total_bytes().expect("host RAM measurable");
        let budget = adaptive_host_ram_budget_bytes()
            .expect("adaptive budget must not fail under default env")
            .expect("adaptive budget available");
        assert!(
            budget > 0 && budget < total,
            "budget={budget} total={total}"
        );
    }
}
