"""Read-only Darwin process I/O and VM sampling; no inference/runtime dependency.

Layouts mirror the installed macOS SDK sys/resource.h rusage_info_v4/v6.
libproc.h declares proc_pid_rusage(int, int, rusage_info_t *).
Use sample_process(pid) from an existing controller, or run this file directly.
Counters are cumulative; physical/resident/wired sizes are current gauges.
Pageins are NOT converted into disk bytes. ri_diskio_bytesread is reported
separately, and neither counter alone establishes which mapped tensor caused I/O.
"""
import argparse
import ctypes
import errno
import json
import sys
import time

_V4_NAMES = """ri_user_time ri_system_time ri_pkg_idle_wkups ri_interrupt_wkups
ri_pageins ri_wired_size ri_resident_size ri_phys_footprint ri_proc_start_abstime
ri_proc_exit_abstime ri_child_user_time ri_child_system_time ri_child_pkg_idle_wkups
ri_child_interrupt_wkups ri_child_pageins ri_child_elapsed_abstime
ri_diskio_bytesread ri_diskio_byteswritten ri_cpu_time_qos_default
ri_cpu_time_qos_maintenance ri_cpu_time_qos_background ri_cpu_time_qos_utility
ri_cpu_time_qos_legacy ri_cpu_time_qos_user_initiated ri_cpu_time_qos_user_interactive
ri_billed_system_time ri_serviced_system_time ri_logical_writes
ri_lifetime_max_phys_footprint ri_instructions ri_cycles ri_billed_energy
ri_serviced_energy ri_interval_max_phys_footprint ri_runnable_time""".split()
_V6_NAMES = """ri_flags ri_user_ptime ri_system_ptime ri_pinstructions ri_pcycles
ri_energy_nj ri_penergy_nj ri_secure_time_in_system ri_secure_ptime_in_system
ri_neural_footprint ri_lifetime_max_neural_footprint ri_interval_max_neural_footprint
ri_conclave_footprint ri_page_wait_time_mach ri_page_cache_hits""".split()

class RusageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in _V4_NAMES]

class RusageInfoV6(ctypes.Structure):
    _fields_ = RusageInfoV4._fields_ + [(n, ctypes.c_uint64) for n in _V6_NAMES] + [("ri_reserved", ctypes.c_uint64 * 6)]

_LIB = None

def sample_process(pid):
    """Return one cumulative JSON-ready sample; None if the process has exited.

    Try v6, with v4 fallback only when the kernel rejects that flavor. Permission
    failures remain actionable errors rather than silently returning zero data.
    """
    global _LIB
    if sys.platform != "darwin":
        raise RuntimeError("proc_pid_rusage sampling requires macOS/libproc")
    if _LIB is None:
        _LIB = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        _LIB.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _LIB.proc_pid_rusage.restype = ctypes.c_int
    for flavor, cls in [(6, RusageInfoV6), (4, RusageInfoV4)]:
        info = cls()
        ctypes.set_errno(0)
        rc = _LIB.proc_pid_rusage(int(pid), flavor, ctypes.byref(info))
        if rc == 0:
            names = _V4_NAMES + (_V6_NAMES if flavor == 6 else [])
            result = {n: int(getattr(info, n)) for n in names}
            result.update(pid=int(pid), flavor=flavor, sample_monotonic_ns=time.monotonic_ns(), process_uuid=bytes(info.ri_uuid).hex())
            return result
        code = ctypes.get_errno()
        if code == errno.ESRCH:
            return None
        if flavor == 6 and code in (errno.EINVAL, errno.ENOTSUP):
            continue
        raise OSError(code, f"proc_pid_rusage(pid={pid}, flavor={flavor}) failed; sample the same-user process from an authorized controller")
    raise RuntimeError("kernel rejected both rusage v6 and v4; use a supported macOS kernel")

_COUNTERS = ("ri_diskio_bytesread", "ri_diskio_byteswritten", "ri_pageins", "ri_page_wait_time_mach", "ri_page_cache_hits")

def add_delta(sample, previous):
    """Attach deltas only for the same process identity; leave gauges cumulative."""
    result = dict(sample)
    if previous and (sample["pid"], sample["ri_proc_start_abstime"], sample["process_uuid"]) == (previous["pid"], previous["ri_proc_start_abstime"], previous["process_uuid"]):
        result["sample_interval_ns"] = sample["sample_monotonic_ns"] - previous["sample_monotonic_ns"]
        result["delta"] = {n: sample[n] - previous[n] for n in _COUNTERS if n in sample and n in previous}
        result["phys_footprint_delta_bytes"] = sample["ri_phys_footprint"] - previous["ri_phys_footprint"]
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--output", help="JSONL path; stdout if omitted")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    previous = None
    output = open(args.output, "w", buffering=1) if args.output else sys.stdout
    try:
        while True:
            sample = sample_process(args.pid)
            if sample is None:
                break
            print(json.dumps(add_delta(sample, previous)), file=output, flush=True)
            previous = sample
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        if output is not sys.stdout:
            output.close()

if __name__ == "__main__":
    main()
