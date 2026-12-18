//! Correctly rounded binary32 `exp` for CUDA kernel sources.
//!
//! Kernels that must match the CPU EP's `expf` bit for bit include
//! `exp_cr.cuh` (via `concat!(include_str!("exp_cr.cuh"), ...)`) and call
//! `nxrt_exp_cr(x)`, which equals `(float)exp((double)x)` without evaluating
//! FP64 on the common path.

#[cfg(test)]
mod tests {
    use cudarc::driver::{LaunchConfig, PushKernelArg};

    const MODULE: &str = "exp_cr_verify";
    const SOURCE: &str = concat!(
        include_str!("exp_cr.cuh"),
        r#"
extern "C" __global__ void exp_cr_verify(
    unsigned long long start, unsigned long long count,
    unsigned int* mismatches, unsigned int* first) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned int bits = (unsigned int)(start + i);
        const float x = __uint_as_float(bits);
        const float fast = nxrt_exp_cr(x);
        const float exact = (float)exp((double)x);
        if (__float_as_uint(fast) != __float_as_uint(exact)) {
            const unsigned int slot = atomicAdd(mismatches, 1u);
            if (slot == 0u) *first = bits;
            if (slot < 64u) {
                first[1 + 3 * slot] = bits;
                first[2 + 3 * slot] = __float_as_uint(fast);
                first[3 + 3 * slot] = __float_as_uint(exact);
            }
        }
    }
}
"#
    );

    /// Every one of the 2^32 inputs, NaN payloads included, must produce the
    /// double-precision evaluation's exact bits.
    #[test]
    fn exp_cr_matches_double_evaluation_for_every_float() {
        let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            eprintln!("skipping exhaustive exp_cr test: CUDA runtime unavailable");
            return;
        };
        let function = runtime
            .nvrtc_function(MODULE, SOURCE, "exp_cr_verify")
            .unwrap();
        let counters = runtime.alloc_raw(8 + 64 * 12).unwrap();
        // SAFETY: the allocation covers both counters and the mismatch log.
        unsafe { runtime.htod(&[0; 8 + 64 * 12], counters).unwrap() };
        let first = counters + 4;
        // Chunks keep each launch well below display-driver watchdog limits.
        let chunk: u64 = 1 << 28;
        for start in (0..1u64 << 32).step_by(chunk as usize) {
            let mut builder = runtime.stream().launch_builder(&function);
            builder.arg(&start).arg(&chunk).arg(&counters).arg(&first);
            // SAFETY: the kernel writes only the two live counters.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (4096, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .unwrap();
            runtime.synchronize().unwrap();
        }
        let mut bytes = [0u8; 8 + 64 * 12];
        // SAFETY: the allocation covers the bytes read back.
        unsafe { runtime.dtoh(&mut bytes, counters).unwrap() };
        unsafe { runtime.free_raw(counters).unwrap() };
        let word =
            |index: usize| u32::from_ne_bytes(bytes[4 * index..4 * index + 4].try_into().unwrap());
        let mismatches = word(0);
        let first = word(1);
        for slot in 0..mismatches.min(64) as usize {
            eprintln!(
                "exp_cr mismatch x=0x{:08x} fast=0x{:08x} exact=0x{:08x}",
                word(2 + 3 * slot),
                word(3 + 3 * slot),
                word(4 + 3 * slot)
            );
        }
        assert_eq!(
            mismatches,
            0,
            "nxrt_exp_cr differs from (float)exp((double)x) on {mismatches} inputs; first x = {} (bits 0x{first:08x})",
            f32::from_bits(first)
        );
    }
}
