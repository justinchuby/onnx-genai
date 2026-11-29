//! Unadopted arithmetic experiment; production remains the general exp path.
use super::*;

/// Proof for a complete row, including any scalar tail. NaN-propagating extrema
/// are required: an extrema reducer that ignores NaNs cannot construct this.
struct NormalExpRow;

impl NormalExpRow {
    fn resolve(minimum: f32, maximum: f32) -> Option<Self> {
        (minimum.is_finite()
            && maximum.is_finite()
            && minimum <= maximum
            && maximum - minimum <= 87.0)
            .then_some(Self)
    }

    /// Same range reduction, polynomial and power as general exp4 when every
    /// argument is in [-87, 0]. The proof excludes every repair condition.
    ///
    /// # Safety
    /// NEON is available; x is a row-minus-maximum vector from the proven row.
    #[target_feature(enable = "neon")]
    unsafe fn exp4(&self, x: float32x4_t) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        let k = vrndnq_f32(vmulq_n_f32(x, core::f32::consts::LOG2_E));
        let r = vfmsq_n_f32(x, k, coeff::LN2_HI);
        let r = vfmsq_n_f32(r, k, coeff::LN2_LO);
        let p = vfmaq_f32(vdupq_n_f32(coeff::C5), vdupq_n_f32(coeff::C6), r);
        let p = vfmaq_f32(vdupq_n_f32(coeff::C4), p, r);
        let p = vfmaq_f32(vdupq_n_f32(coeff::C3), p, r);
        let p = vfmaq_f32(vdupq_n_f32(coeff::C2), p, r);
        let p = vfmaq_f32(one, p, r);
        let p = vfmaq_f32(one, p, r);
        let power = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(
            vcvtq_s32_f32(k),
            vdupq_n_s32(127),
        )));
        vmulq_f32(p, power)
    }
}

#[test]
fn bounded_exp_domain_rejects_repairs_and_preserves_general_bits() {
    tests::standard_fpcr();
    for (minimum, maximum) in [
        (f32::NAN, 0.0),
        (0.0, f32::NAN),
        (f32::NEG_INFINITY, 0.0),
        (0.0, f32::INFINITY),
        (-88.0, 0.0),
        (1.0, 0.0),
        (-f32::MAX, f32::MAX),
    ] {
        assert!(NormalExpRow::resolve(minimum, maximum).is_none());
    }
    let proof = NormalExpRow::resolve(-87.0, 0.0).unwrap();
    let mut checked = 0usize;
    for bits in (0x8000_0000u32..=(-87.0f32).to_bits())
        .step_by(1097)
        .chain(((-87.0f32).to_bits() - 8192)..=(-87.0f32).to_bits())
    {
        let x = std::array::from_fn::<_, 4, _>(|lane| {
            f32::from_bits((bits + lane as u32).min((-87.0f32).to_bits()))
        });
        let mut general = [0.0; 4];
        let mut bounded = [0.0; 4];
        // SAFETY: NEON host, initialized complete vectors and every x in [-87,0].
        unsafe {
            let x = vld1q_f32(x.as_ptr());
            vst1q_f32(general.as_mut_ptr(), super::exp4::<true>(x));
            vst1q_f32(bounded.as_mut_ptr(), proof.exp4(x));
        }
        assert_eq!(general.map(f32::to_bits), bounded.map(f32::to_bits));
        checked += 4;
    }
    assert!(
        checked > 3_000_000,
        "the bit-domain sweep must actually execute"
    );
}

// Test-only full-row candidate. Extrema are obtained in the existing max pass;
// the minimum must propagate NaNs so bounded proof cannot ignore a bad lane.
#[target_feature(enable = "neon")]
unsafe fn candidate_row(src: *const f32, dst: *mut f32, d: usize) {
    SOFTMAX_NEON_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: caller supplies initialized identical/disjoint complete rows.
    unsafe {
        let mut maximum = vdupq_n_f32(f32::NEG_INFINITY);
        let mut minimum = vdupq_n_f32(f32::INFINITY);
        let mut i = 0;
        if d >= 16 {
            let mut maximum1 = maximum;
            let mut minimum1 = minimum;
            let mut maximum2 = maximum;
            let mut minimum2 = minimum;
            let mut maximum3 = maximum;
            let mut minimum3 = minimum;
            while i + 16 <= d {
                let x0 = vld1q_f32(src.add(i));
                let x1 = vld1q_f32(src.add(i + 4));
                let x2 = vld1q_f32(src.add(i + 8));
                let x3 = vld1q_f32(src.add(i + 12));
                maximum = vbslq_f32(vcgtq_f32(x0, maximum), x0, maximum);
                minimum = vminq_f32(minimum, x0);
                maximum1 = vbslq_f32(vcgtq_f32(x1, maximum1), x1, maximum1);
                minimum1 = vminq_f32(minimum1, x1);
                maximum2 = vbslq_f32(vcgtq_f32(x2, maximum2), x2, maximum2);
                minimum2 = vminq_f32(minimum2, x2);
                maximum3 = vbslq_f32(vcgtq_f32(x3, maximum3), x3, maximum3);
                minimum3 = vminq_f32(minimum3, x3);
                i += 16;
            }
            // All four maxima ignored NaNs through ordered comparisons.
            maximum = vmaxq_f32(vmaxq_f32(maximum, maximum1), vmaxq_f32(maximum2, maximum3));
            minimum = vminq_f32(vminq_f32(minimum, minimum1), vminq_f32(minimum2, minimum3));
        }
        while i + 4 <= d {
            let value = vld1q_f32(src.add(i));
            // Ordered compare/select ignores quiet AND signalling NaNs, just
            // as the original scalar `if value > maximum` does.
            maximum = vbslq_f32(vcgtq_f32(value, maximum), value, maximum);
            minimum = vminq_f32(minimum, value);
            i += 4;
        }
        let mut max = vmaxvq_f32(maximum);
        let mut min = vminvq_f32(minimum);
        while i < d {
            let value = *src.add(i);
            if value > max {
                max = value;
            }
            if value.is_nan() || value < min {
                min = value;
            }
            i += 1;
        }

        match NormalExpRow::resolve(min, max) {
            Some(proof) => finish_row::<true, _>(src, dst, d, max, |x| proof.exp4(x)),
            None => finish_row::<true, _>(src, dst, d, max, |x| super::exp4::<true>(x)),
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn finish_row<const UNROLL: bool, F: Fn(float32x4_t) -> float32x4_t>(
    src: *const f32,
    dst: *mut f32,
    d: usize,
    max: f32,
    exponential: F,
) {
    // SAFETY: complete identical/disjoint row; exponential is resolved before
    // this loop and preserves the general exp contract for this entire row.
    unsafe {
        let vmax = vdupq_n_f32(max);
        let mut sums = vdupq_n_f32(0.0);
        let mut i = 0;
        if UNROLL {
            while i + 8 <= d {
                let x0 = vld1q_f32(src.add(i));
                let x1 = vld1q_f32(src.add(i + 4));
                let e0 = exponential(vsubq_f32(x0, vmax));
                let e1 = exponential(vsubq_f32(x1, vmax));
                vst1q_f32(dst.add(i), e0);
                vst1q_f32(dst.add(i + 4), e1);
                // Preserve the original vector summation order exactly.
                sums = vaddq_f32(sums, e0);
                sums = vaddq_f32(sums, e1);
                i += 8;
            }
        }
        while i + 4 <= d {
            let e = exponential(vsubq_f32(vld1q_f32(src.add(i)), vmax));
            vst1q_f32(dst.add(i), e);
            sums = vaddq_f32(sums, e);
            i += 4;
        }
        let mut sum = vaddvq_f32(sums);
        while i < d {
            let e = (*src.add(i) - max).exp();
            *dst.add(i) = e;
            sum += e;
            i += 1;
        }
        let inverse = 1.0 / sum;
        let inv = vdupq_n_f32(inverse);
        i = 0;
        if UNROLL {
            while i + 16 <= d {
                let y0 = vmulq_f32(vld1q_f32(dst.add(i)), inv);
                let y1 = vmulq_f32(vld1q_f32(dst.add(i + 4)), inv);
                let y2 = vmulq_f32(vld1q_f32(dst.add(i + 8)), inv);
                let y3 = vmulq_f32(vld1q_f32(dst.add(i + 12)), inv);
                vst1q_f32(dst.add(i), y0);
                vst1q_f32(dst.add(i + 4), y1);
                vst1q_f32(dst.add(i + 8), y2);
                vst1q_f32(dst.add(i + 12), y3);
                i += 16;
            }
        }
        while i + 4 <= d {
            vst1q_f32(dst.add(i), vmulq_f32(vld1q_f32(dst.add(i)), inv));
            i += 4;
        }
        while i < d {
            *dst.add(i) *= inverse;
            i += 1;
        }
    }
}

fn candidate_rows(src: &[f32], dst: &mut [f32], columns: usize) -> onnx_runtime_ep_api::Result<()> {
    if src.len() != dst.len() {
        return Err(onnx_runtime_ep_api::EpError::KernelFailed(format!(
            "Softmax rows: source has {} elements, destination has {}, columns={columns}; supply equal-length buffers containing complete rows",
            src.len(),
            dst.len()
        )));
    }
    let Some(width) = super::super::checked_row_width(src.len(), columns)? else {
        return Ok(());
    };
    for (input, output) in src
        .chunks_exact(width.get())
        .zip(dst.chunks_exact_mut(width.get()))
    {
        // SAFETY: complete disjoint rows and runtime NEON feature detection.
        unsafe {
            if width.get() >= super::super::MIN_NEON_SOFTMAX_ROW
                && std::arch::is_aarch64_feature_detected!("neon")
            {
                candidate_row(input.as_ptr(), output.as_mut_ptr(), width.get());
            } else {
                super::super::softmax_row_scalar(input.as_ptr(), output.as_mut_ptr(), width.get());
            }
        }
    }
    Ok(())
}

#[test]
fn bounded_row_candidate_preserves_bits_tails_and_repair_rows() {
    tests::standard_fpcr();
    let specials = [
        f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::NEG_INFINITY,
        f32::INFINITY,
        -90.0,
        -100.0,
        -87.0,
        f32::from_bits((-87.0f32).to_bits() + 1),
    ];
    for d in (1..=137).chain([257, 1024, 4099]) {
        for kind in 0..12 {
            let mut input: Vec<f32> = (0..d)
                .map(|i| -16.0 + (i * 7919 % 100003) as f32 * (16.0 / 100002.0))
                .collect();
            match kind {
                1 => input.fill(-0.0),
                2 => input.fill(f32::NEG_INFINITY),
                3 => {
                    input.fill(f32::MAX);
                }
                4..=11 => {
                    input[d / 2] = specials[kind - 4];
                }
                _ => (),
            }
            let mut expected = vec![0.0; d];
            super::super::softmax_rows_serial_out_native(&input, &mut expected, d).unwrap();
            let mut output = vec![12345.0; d + 8];
            candidate_rows(&input, &mut output[4..d + 4], d).unwrap();
            assert_eq!(
                output[4..d + 4]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "d={d},kind={kind}"
            );
            assert!(
                output[..4]
                    .iter()
                    .chain(&output[d + 4..])
                    .all(|x| *x == 12345.0)
            );
            output[4..d + 4].copy_from_slice(&input);
            // SAFETY: exact alias complete row, runtime NEON host. Short rows
            // retain the same scalar dispatch as the public native entry.
            unsafe {
                let ptr = output[4..d + 4].as_mut_ptr();
                if d >= super::super::MIN_NEON_SOFTMAX_ROW {
                    candidate_row(ptr, ptr, d);
                } else {
                    super::super::softmax_row_scalar(ptr, ptr, d);
                }
            }
            assert_eq!(
                output[4..d + 4]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "inplace d={d},kind={kind}"
            );
            assert!(
                output[..4]
                    .iter()
                    .chain(&output[d + 4..])
                    .all(|x| *x == 12345.0)
            );
        }
    }
    // Every lane/tail position must stop the normal-domain path from ignoring
    // nonfinite values or a probability in the gradual-underflow band.
    for d in 1..=65 {
        for position in 0..d {
            for value in specials {
                let mut input = vec![0.0; d];
                input[position] = value;
                let mut expected = vec![0.0; d];
                let mut output = vec![0.0; d];
                super::super::softmax_rows_serial_out_native(&input, &mut expected, d).unwrap();
                candidate_rows(&input, &mut output, d).unwrap();
                assert_eq!(
                    output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "position={position},d={d},value={value:?}"
                );
            }
        }
    }
}
