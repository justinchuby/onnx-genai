//! Same-binary control for the ARM64 loop-unrolling candidate.

use super::*;

// Match the public native entry's Result ABI, complete-row validation and
// runtime ISA seam. Only the row body's compile-time unroll parameter differs.
#[inline(never)]
fn original_rows<const OUTLINE: bool>(
    src: &[f32],
    dst: &mut [f32],
    columns: usize,
) -> onnx_runtime_ep_api::Result<()> {
    if src.len() != dst.len() {
        return Err(onnx_runtime_ep_api::EpError::KernelFailed(format!(
            "Softmax rows: source has {} elements, destination has {}, columns={columns}; supply equal-length buffers containing complete rows",
            src.len(),
            dst.len(),
        )));
    }
    let Some(width) = super::super::checked_row_width(src.len(), columns)? else {
        return Ok(());
    };
    for (input, output) in src
        .chunks_exact(width.get())
        .zip(dst.chunks_exact_mut(width.get()))
    {
        let d = input.len();
        if d >= super::super::MIN_NEON_SOFTMAX_ROW
            && std::arch::is_aarch64_feature_detected!("neon")
        {
            // SAFETY: runtime detection; complete, disjoint rows.
            if OUTLINE {
                // SAFETY: this branch forwards the same proven row contract.
                unsafe { original_row_outlined(input.as_ptr(), output.as_mut_ptr(), d) };
            } else {
                // SAFETY: the same complete-row and runtime ISA proof.
                unsafe { softmax_row_impl::<true, false>(input.as_ptr(), output.as_mut_ptr(), d) };
            }
        } else {
            // SAFETY: complete, disjoint scalar rows.
            unsafe { super::super::softmax_row_scalar(input.as_ptr(), output.as_mut_ptr(), d) };
        }
    }
    Ok(())
}

fn original(src: &[f32], dst: &mut [f32], columns: usize) {
    original_rows::<false>(src, dst, columns).unwrap();
}

#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn original_row_outlined(src: *const f32, dst: *mut f32, d: usize) {
    // SAFETY: caller supplies NEON and a complete identical/disjoint row.
    unsafe { softmax_row_impl::<true, false>(src, dst, d) };
}

#[test]
fn unrolled_rows_preserve_original_bits_and_inplace_tail_bounds() {
    super::tests::standard_fpcr();
    for d in (1..=137).chain([257, 1024, 4099]) {
        for offset in 0..4 {
            for kind in 0..5 {
                let mut input: Vec<f32> = (0..d)
                    .map(|i| ((i * 7919 % 100003) as f32 - 50001.) / 313.)
                    .collect();
                match kind {
                    1 => input[d / 2] = f32::NAN,
                    2 => input.fill(f32::NEG_INFINITY),
                    3 => input[d / 2] = f32::INFINITY,
                    4 => {
                        input.fill(-0.);
                        input[d / 2] = 0.;
                    }
                    _ => {}
                }
                let mut expected = vec![0.; d];
                original(&input, &mut expected, d);
                let mut output = vec![12345.; offset + d + 1];
                super::super::softmax_rows_serial_out_native(
                    &input,
                    &mut output[offset..offset + d],
                    d,
                )
                .unwrap();
                assert!(output[..offset].iter().all(|&x| x == 12345.));
                assert_eq!(output[offset + d], 12345.);
                assert_eq!(
                    output[offset..offset + d]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "out-of-place d={d}, offset={offset}, kind={kind}"
                );
                output[offset..offset + d].copy_from_slice(&input);
                super::super::softmax_rows_serial_native(&mut output[offset..offset + d], d)
                    .unwrap();
                assert_eq!(
                    output[offset..offset + d]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "in-place d={d}, offset={offset}, kind={kind}"
                );
                assert!(output[..offset].iter().all(|&x| x == 12345.));
                assert_eq!(output[offset + d], 12345.);
            }
        }
    }
}
