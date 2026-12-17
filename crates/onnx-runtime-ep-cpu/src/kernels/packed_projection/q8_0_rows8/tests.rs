use super::*;
use crate::kernels::packed_projection::{IntegerKind, IntegerRowDot, quantize_q8_0_row};
use onnx_runtime_ir::dequantize_packed::Format;

fn block_format(fmt: DotFormat) -> BlockFormat {
    match fmt {
        DotFormat::Q8_0 => BlockFormat::Q8_0,
        DotFormat::Q4_0 => BlockFormat::Onnx(Format::Q4_0),
        DotFormat::Q5_0 => BlockFormat::Onnx(Format::Q5_0),
    }
}

fn make_packed(fmt: DotFormat, k: usize, n: usize, seed: u64) -> Vec<u8> {
    let blocks = k.div_ceil(QK);
    let b_bytes = fmt.bytes();
    let mut out = vec![0u8; n * blocks * b_bytes];
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for row in 0..n {
        for b in 0..blocks {
            let off = (row * blocks + b) * b_bytes;
            let scale = half::f16::from_f32((((next() % 19) as f32) - 9.0) * 0.03125 + 0.005);
            out[off..off + 2].copy_from_slice(&scale.to_le_bytes());
            for byte in &mut out[off + 2..off + b_bytes] {
                *byte = (next() & 0xff) as u8;
            }
        }
    }
    out
}

fn make_input(rows: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..rows * k)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s % 2001) as f32) - 1000.0) * 0.003
        })
        .collect()
}

#[test]
fn q8_0_q5_0_q4_0_rows8_is_bit_identical_across_m1_gemm_tails_and_parallel_repack() {
    for fmt in [DotFormat::Q8_0, DotFormat::Q5_0, DotFormat::Q4_0] {
        let k = 96;
        let n = 139; // >= 16 groups (triggers parallel repack) + 3-row tail
        let packed = make_packed(fmt, k, n, 42 + fmt.bytes() as u64);
        let mut r8 = vec![0u8; rows8_bytes(fmt, k, n).unwrap()];
        repack(fmt, &packed, k, n, &mut r8).unwrap();

        let row_bytes = k.div_ceil(QK) * fmt.bytes();
        let act_stride = k.div_ceil(QK) * ACTIVATION_BYTES;
        let dot = IntegerRowDot {
            kind: IntegerKind::Q8_0(fmt),
        };
        let bfmt = block_format(fmt);
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 60.0) * 0.01).collect();

        for rows in [1usize, 5, 11] {
            let x = make_input(rows, k, 100 + rows as u64);
            let mut acts = vec![0u8; rows * act_stride];
            for r in 0..rows {
                quantize_q8_0_row(
                    r,
                    &x[r * k..(r + 1) * k],
                    &mut acts[r * act_stride..(r + 1) * act_stride],
                )
                .unwrap();
            }

            // Poison with NaN so any unwritten element fails loudly.
            let mut actual = vec![f32::NAN; rows * n];
            let mut scratch_f32 = vec![0.0f32; 16 * 1024];
            let mut scratch = ProjectionScratch::test_binding(&mut scratch_f32);
            project_rows8(
                bfmt,
                &packed,
                &r8,
                &x,
                rows,
                k,
                n,
                Some(&bias),
                &mut scratch,
                &mut actual,
            )
            .unwrap();

            for r in 0..rows {
                let act = &acts[r * act_stride..(r + 1) * act_stride];
                for f in 0..n {
                    let w = &packed[f * row_bytes..(f + 1) * row_bytes];
                    let want = q8_0_row_dot_scalar(fmt, f, w, act).unwrap() + bias[f];
                    assert_eq!(
                        actual[r * n + f].to_bits(),
                        want.to_bits(),
                        "format={fmt:?} rows={rows} r={r} f={f}"
                    );
                }
            }

            // Unaligned strip slice crossing group boundaries.
            let mut unaligned = vec![f32::NAN; rows * n];
            strip_rows8(
                dot,
                fmt,
                &packed,
                &r8,
                row_bytes,
                n,
                &acts,
                act_stride,
                rows,
                3..n - 2,
                |r, f, v| unaligned[r * n + f] = v,
            )
            .unwrap();
            for r in 0..rows {
                let act = &acts[r * act_stride..(r + 1) * act_stride];
                for f in 3..n - 2 {
                    let w = &packed[f * row_bytes..(f + 1) * row_bytes];
                    let want = q8_0_row_dot_scalar(fmt, f, w, act).unwrap();
                    assert_eq!(
                        unaligned[r * n + f].to_bits(),
                        want.to_bits(),
                        "unaligned format={fmt:?} rows={rows} r={r} f={f}"
                    );
                }
            }
        }

        // Non-finite weight scale must still return an actionable error.
        let mut bad_packed = packed.clone();
        bad_packed[row_bytes * 9..row_bytes * 9 + 2].copy_from_slice(&half::f16::NAN.to_le_bytes());
        let mut bad_r8 = vec![0u8; rows8_bytes(fmt, k, n).unwrap()];
        repack(fmt, &bad_packed, k, n, &mut bad_r8).unwrap();
        let x = make_input(1, k, 999);
        let mut out = vec![f32::NAN; n];
        let mut scratch_f32 = vec![0.0f32; 16 * 1024];
        let mut scratch = ProjectionScratch::test_binding(&mut scratch_f32);
        let err = project_rows8(
            bfmt,
            &bad_packed,
            &bad_r8,
            &x,
            1,
            k,
            n,
            None,
            &mut scratch,
            &mut out,
        )
        .expect_err("non-finite weight scale must fail");
        assert!(err.to_string().contains("non-finite scale"), "{err}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn fused_swiglu_m1_rows8_matches_scalar_silu_product_bit_for_bit() {
    for fmt in [DotFormat::Q8_0, DotFormat::Q5_0, DotFormat::Q4_0] {
        let k = 64;
        let n_ff = 128;
        let w_gate = make_packed(fmt, k, n_ff, 701 + fmt.bytes() as u64);
        let w_up = make_packed(fmt, k, n_ff, 907 + fmt.bytes() as u64);
        let mut rg = vec![0u8; rows8_bytes(fmt, k, n_ff).unwrap()];
        let mut ru = vec![0u8; rows8_bytes(fmt, k, n_ff).unwrap()];
        repack(fmt, &w_gate, k, n_ff, &mut rg).unwrap();
        repack(fmt, &w_up, k, n_ff, &mut ru).unwrap();
        let bg: Vec<f32> = (0..n_ff).map(|i| (i as f32 - 30.0) * 0.02).collect();
        let bu: Vec<f32> = (0..n_ff).map(|i| (30.0 - i as f32) * 0.015).collect();
        let x = make_input(1, k, 314);
        let act_stride = k.div_ceil(QK) * ACTIVATION_BYTES;
        let mut act = vec![0u8; act_stride];
        quantize_q8_0_row(0, &x, &mut act).unwrap();

        let row_bytes = k.div_ceil(QK) * fmt.bytes();
        let dot = IntegerRowDot {
            kind: IntegerKind::Q8_0(fmt),
        };
        let mut out = vec![f32::NAN; n_ff];
        let handled = try_swiglu_strip_m1_rows8(
            dot,
            dot,
            &w_gate,
            &rg,
            &w_up,
            &ru,
            row_bytes,
            n_ff,
            Some(&bg),
            Some(&bu),
            &act,
            act_stride,
            0,
            n_ff,
            out.as_mut_ptr(),
        )
        .unwrap();
        if handled {
            let mut g_ref = vec![0.0f32; n_ff];
            let mut u_ref = vec![0.0f32; n_ff];
            for f in 0..n_ff {
                g_ref[f] =
                    q8_0_row_dot_scalar(fmt, f, &w_gate[f * row_bytes..(f + 1) * row_bytes], &act)
                        .unwrap()
                        + bg[f];
                u_ref[f] =
                    q8_0_row_dot_scalar(fmt, f, &w_up[f * row_bytes..(f + 1) * row_bytes], &act)
                        .unwrap()
                        + bu[f];
            }
            let mut s_ref = vec![0.0f32; n_ff];
            crate::kernels::activations::silu_f32_chunk(&g_ref, &mut s_ref);
            for f in 0..n_ff {
                assert_eq!(
                    out[f].to_bits(),
                    (s_ref[f] * u_ref[f]).to_bits(),
                    "swiglu format={fmt:?} f={f}"
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_q8_0_rows8_does_not_saturate_at_signed_byte_extremes() {
    if !simd::has_avx2_f16c() {
        return;
    }
    let k = 32;
    let n = 8;
    let mut packed = vec![0u8; n * 34];
    let one = half::f16::from_f32(1.0).to_le_bytes();
    for row in 0..n {
        let off = row * 34;
        packed[off..off + 2].copy_from_slice(&one);
        let w_val: i8 = match row % 4 {
            0 => 127,
            1 => -128,
            2 => -127,
            _ => 126,
        };
        packed[off + 2..off + 34].fill(w_val as u8);
    }
    let mut act = vec![0u8; 34];
    act[..2].copy_from_slice(&one);
    act[2..34].fill(127i8 as u8);

    let mut r8 = vec![0u8; rows8_bytes(DotFormat::Q8_0, k, n).unwrap()];
    repack(DotFormat::Q8_0, &packed, k, n, &mut r8).unwrap();
    let got = unsafe { simd::rows8_dot_avx2(DotFormat::Q8_0, &r8, &act) };
    for row in 0..n {
        let want = q8_0_row_dot_scalar(
            DotFormat::Q8_0,
            row,
            &packed[row * 34..(row + 1) * 34],
            &act,
        )
        .unwrap();
        assert_eq!(got[row].to_bits(), want.to_bits(), "row={row}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx_vnni_q8_0_q5_0_q4_0_rows8_and_gemm4_match_scalar_bit_for_bit() {
    let run_vex = simd::has_avx_vnni_f16c();
    let run_evex = simd::has_avx512_vnni_f16c();
    if !run_vex && !run_evex {
        return;
    }
    let k = 128;
    let n = 16;
    let blocks = k / QK;
    for format in [DotFormat::Q8_0, DotFormat::Q5_0, DotFormat::Q4_0] {
        let row_bytes = blocks * format.bytes();
        let mut packed = vec![0u8; n * row_bytes];
        let mut s = 0x3c6e_f372_fe94_f82bu64 ^ (format.bytes() as u64);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for row in 0..n {
            for b in 0..blocks {
                let off = row * row_bytes + b * format.bytes();
                let d = half::f16::from_f32((((next() % 19) as f32) - 9.0) * 0.015625 + 0.005);
                packed[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for byte in &mut packed[off + 2..off + format.bytes()] {
                    *byte = (next() & 0xff) as u8;
                }
            }
        }
        // Include `-128` weights + `-128` activations on row 0 block 0 for Q8_0.
        if matches!(format, DotFormat::Q8_0) {
            packed[2..34].fill(i8::MIN as u8);
        }
        let mut r8 = vec![0u8; rows8_bytes(format, k, n).unwrap()];
        repack(format, &packed, k, n, &mut r8).unwrap();

        let act_stride = blocks * ACTIVATION_BYTES;
        let mut acts = vec![0u8; GEMM_ROWS4 * act_stride];
        for r in 0..GEMM_ROWS4 {
            for b in 0..blocks {
                let off = r * act_stride + b * ACTIVATION_BYTES;
                let d = half::f16::from_f32(0.02 * (r as f32 + 1.0));
                acts[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for byte in &mut acts[off + 2..off + ACTIVATION_BYTES] {
                    *byte = if r == 0 && b == 0 {
                        i8::MIN as u8
                    } else {
                        ((next() % 255) as i32 - 127) as i8 as u8
                    };
                }
            }
        }
        let a_refs: [&[u8]; GEMM_ROWS4] =
            std::array::from_fn(|r| &acts[r * act_stride..(r + 1) * act_stride]);
        let group_stride = blocks * group_block_bytes(format);
        let g0 = &r8[..group_stride];
        let check = |m1: [f32; ROWS8], m4: [[f32; ROWS8]; GEMM_ROWS4], label: &str| {
            for r in 0..GEMM_ROWS4 {
                let want = rows8_dot_scalar(format, g0, a_refs[r]);
                for lane in 0..ROWS8 {
                    assert_eq!(
                        m4[r][lane].to_bits(),
                        want[lane].to_bits(),
                        "{format:?} {label} gemm4 r={r} lane={lane}"
                    );
                    if r == 0 {
                        assert_eq!(
                            m1[lane].to_bits(),
                            want[lane].to_bits(),
                            "{format:?} {label} m1 lane={lane}"
                        );
                    }
                }
            }
        };
        if run_vex {
            check(
                unsafe { simd::rows8_dot_avx_vnni(format, g0, a_refs[0]) },
                unsafe { simd::rows8_gemm_avx_vnni::<GEMM_ROWS4>(format, g0, a_refs) },
                "avx_vnni",
            );
        }
        if run_evex {
            check(
                unsafe { simd::rows8_dot_evex256_test(format, g0, a_refs[0]) },
                unsafe { simd::rows8_gemm_evex256_test::<GEMM_ROWS4>(format, g0, a_refs) },
                "evex256",
            );
        }
    }
}
