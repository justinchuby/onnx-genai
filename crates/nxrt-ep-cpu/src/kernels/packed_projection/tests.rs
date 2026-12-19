use super::*;
use nxrt_ir::dequantize_packed::Format;

fn code(format: BlockFormat, feature: usize, block: usize, lane: usize) -> i8 {
    if matches!(format, BlockFormat::Q8_0) {
        ((feature * 17 + block * 11 + lane * 31) % 256) as u8 as i8
    } else if matches!(format, BlockFormat::Onnx(Format::Q5_0)) {
        ((feature * 13 + block * 7 + lane * 5) % 32) as i8 - 16
    } else {
        ((feature * 13 + block * 7 + lane * 3) % 16) as i8 - 8
    }
}
fn scale(feature: usize, block: usize) -> f32 {
    let sign = if feature.is_multiple_of(2) { 1. } else { -1. };
    sign * 0.125 * (1 + (feature + block) % 4) as f32
}
fn weights(format: BlockFormat, k: usize, n: usize) -> Vec<u8> {
    let dot = DotFormat::from_format(format).unwrap();
    let blocks = k.div_ceil(QK);
    let mut packed = vec![0; n * blocks * dot.bytes()];
    for feature in 0..n {
        for block in 0..blocks {
            let bytes = &mut packed[(feature * blocks + block) * dot.bytes()
                ..(feature * blocks + block + 1) * dot.bytes()];
            bytes[..2].copy_from_slice(&half::f16::from_f32(scale(feature, block)).to_le_bytes());
            match dot {
                DotFormat::Q8_0 => {
                    for lane in 0..32 {
                        bytes[2 + lane] = code(format, feature, block, lane) as u8;
                    }
                }
                DotFormat::Q4_0 => {
                    for lane in 0..16 {
                        bytes[2 + lane] = (code(format, feature, block, lane) + 8) as u8
                            | (((code(format, feature, block, lane + 16) + 8) as u8) << 4);
                    }
                }
                DotFormat::Q5_0 => {
                    let mut qh = 0u32;
                    for lane in 0..16 {
                        let lo = (code(format, feature, block, lane) + 16) as u8;
                        let hi = (code(format, feature, block, lane + 16) + 16) as u8;
                        bytes[6 + lane] = (lo & 0x0f) | ((hi & 0x0f) << 4);
                        qh |= u32::from((lo >> 4) & 1) << lane;
                        qh |= u32::from((hi >> 4) & 1) << (lane + 16);
                    }
                    bytes[2..6].copy_from_slice(&qh.to_le_bytes());
                }
            }
        }
    }
    packed
}
fn reference(
    format: BlockFormat,
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<(f64, f64)> {
    let mut result = Vec::new();
    for row in 0..m {
        for feature in 0..n {
            let mut sum = 0.;
            let mut magnitude = 0.;
            for index in 0..k {
                let block = index / 32;
                let start = row * k + block * 32;
                let input = &x[start..(start + 32).min((row + 1) * k)];
                let maximum = input.iter().fold(0f32, |m, x| m.max(x.abs()));
                let step = maximum / 127.;
                let q = if maximum == 0. {
                    0.
                } else {
                    (x[row * k + index] * step.recip())
                        .round()
                        .clamp(-127., 127.)
                };
                let activation = half::f16::from_f32(step).to_f64() * f64::from(q);
                let weight = f64::from(scale(feature, block))
                    * f64::from(code(format, feature, block, index % 32));
                sum += activation * weight;
                magnitude += (activation * weight).abs();
            }
            let bias = f64::from(bias.map_or(0., |b| b[feature]));
            result.push((sum + bias, magnitude + bias.abs()));
        }
    }
    result
}
fn assert_reference(actual: &[f32], expected: &[(f64, f64)], blocks: usize) {
    for (&actual, &(expected, magnitude)) in actual.iter().zip(expected) {
        let bound = 8. * f64::from(f32::EPSILON) * (blocks + 1) as f64 * magnitude + 1e-7;
        assert!(
            (f64::from(actual) - expected).abs() <= bound,
            "{actual} != {expected}; bound {bound}"
        );
    }
}

#[test]
fn q8_and_q4_grouped_dots_use_caller_lanes_and_an_independent_oracle() {
    for format in [
        BlockFormat::Q8_0,
        BlockFormat::Onnx(Format::Q4_0),
        BlockFormat::Onnx(Format::Q5_0),
    ] {
        for (m, k, n) in [
            (1, 1, 1),
            (1, 32, 7),
            (3, 65, 7),
            (16, 96, 9),
            (2, 0, 3),
            (0, 65, 3),
            (3, 65, 0),
        ] {
            let x: Vec<_> = (0..m * k)
                .map(|i| ((i * 17 % 97) as f32 - 48.) / 29.)
                .collect();
            let packed = weights(format, k, n);
            let bias: Vec<_> = (0..n).map(|i| i as f32 * 0.25).collect();
            let plan = PackedProjectionPlan::for_current_pool(ActivationArithmetic::Q8_0);
            let layout = plan.layout(m, k, n).unwrap();
            let mut backing = vec![91.; layout.bytes() / 4 + 4];
            let mut actual = vec![37.; m * n];
            {
                let mut scratch =
                    ProjectionScratch::test_binding(&mut backing[..layout.bytes() / 4]);
                plan.project(
                    format,
                    &packed,
                    &x,
                    m,
                    k,
                    n,
                    Some(&bias),
                    &mut scratch,
                    &mut actual,
                )
                .unwrap();
            }
            assert_reference(
                &actual,
                &reference(format, &x, m, k, n, Some(&bias)),
                k.div_ceil(32),
            );
            assert!(backing[layout.bytes() / 4..].iter().all(|&v| v == 91.));
        }
    }
}

#[test]
fn conversion_once_per_group_is_independent_of_channels_and_selected_pool() {
    for threads in [1, 3] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let (m, k) = (3, 65);
                let x = vec![1.; m * k];
                for n in [1, 7, 31] {
                    let plan = PackedProjectionPlan::for_current_pool(ActivationArithmetic::Q8_0);
                    let mut storage = vec![0.; plan.layout(m, k, n).unwrap().bytes() / 4];
                    let mut scratch = ProjectionScratch::test_binding(&mut storage);
                    let mut out = vec![0.; m * n];
                    ACTIVATION_CONVERSIONS.with(|v| v.set(0));
                    plan.project(
                        BlockFormat::Q8_0,
                        &weights(BlockFormat::Q8_0, k, n),
                        &x,
                        m,
                        k,
                        n,
                        None,
                        &mut scratch,
                        &mut out,
                    )
                    .unwrap();
                    assert_eq!(
                        ACTIVATION_CONVERSIONS.with(std::cell::Cell::get),
                        m * k.div_ceil(32)
                    );
                    assert_reference(
                        &out,
                        &reference(BlockFormat::Q8_0, &x, m, k, n, None),
                        k.div_ceil(32),
                    );
                }
            });
    }
}

#[test]
fn dirty_padding_and_partial_conversion_failure_are_fully_rewritten_on_retry() {
    let (m, n) = (3, 7);
    let plan = PackedProjectionPlan::Q8_0;
    let mut storage = vec![17.; plan.layout(m, 96, n).unwrap().bytes() / 4];
    let mut scratch = ProjectionScratch::test_binding(&mut storage);
    let mut out = vec![0.; m * n];
    for k in [96, 65, 33, 1, 65] {
        let x: Vec<_> = (0..m * k).map(|i| (i % 31) as f32 / 13. - 1.).collect();
        let packed = weights(BlockFormat::Q8_0, k, n);
        plan.project(
            BlockFormat::Q8_0,
            &packed,
            &x,
            m,
            k,
            n,
            None,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        assert_reference(
            &out,
            &reference(BlockFormat::Q8_0, &x, m, k, n, None),
            k.div_ceil(32),
        );
    }
    let mut x = vec![1.; m * 65];
    x[35] = f32::NAN;
    let unchanged = out.clone();
    let packed = weights(BlockFormat::Q8_0, 65, n);
    let error = plan
        .project(
            BlockFormat::Q8_0,
            &packed,
            &x,
            m,
            65,
            n,
            None,
            &mut scratch,
            &mut out,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("row 0 block 1") && error.contains("float32"),
        "{error}"
    );
    assert_eq!(out, unchanged);
    x[35] = 2.;
    plan.project(
        BlockFormat::Q8_0,
        &packed,
        &x,
        m,
        65,
        n,
        None,
        &mut scratch,
        &mut out,
    )
    .unwrap();
    assert_reference(&out, &reference(BlockFormat::Q8_0, &x, m, 65, n, None), 3);
}

#[test]
fn short_scratch_refuses_before_activation_validation_or_destination_writes() {
    let mut storage = [19.; 8];
    let mut out = [37.];
    let mut scratch = ProjectionScratch::test_binding(&mut storage);
    let error = PackedProjectionPlan::Q8_0
        .project(
            BlockFormat::Q8_0,
            &weights(BlockFormat::Q8_0, 32, 1),
            &[f32::NAN; 32],
            1,
            32,
            1,
            None,
            &mut scratch,
            &mut out,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scratch") && !error.contains("non-finite"),
        "{error}"
    );
    assert_eq!(out, [37.]);

    assert_eq!(storage, [19.; 8]);
}

#[test]
fn unsupported_formats_and_activation_or_weight_ranges_have_actionable_errors() {
    assert!(
        validate_format(ActivationArithmetic::Q8_0, BlockFormat::Mxfp4)
            .unwrap_err()
            .to_string()
            .contains("float32")
    );
    validate_format(ActivationArithmetic::Float32, BlockFormat::Mxfp4).unwrap();
    let plan = PackedProjectionPlan::Q8_0;
    let mut storage = vec![0.; plan.layout(1, 32, 1).unwrap().bytes() / 4];
    let mut scratch = ProjectionScratch::test_binding(&mut storage);
    let mut out = [71.];
    for value in [f32::NAN, f32::INFINITY, f32::MAX, f32::MIN_POSITIVE] {
        let message = plan
            .project(
                BlockFormat::Q8_0,
                &weights(BlockFormat::Q8_0, 32, 1),
                &[value; 32],
                1,
                32,
                1,
                None,
                &mut scratch,
                &mut out,
            )
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("row 0 block 0") && message.contains("float32"),
            "{message}"
        );
        assert_eq!(out, [71.]);
    }
    let mut w = weights(BlockFormat::Q8_0, 32, 1);
    w[..2].copy_from_slice(&half::f16::INFINITY.to_le_bytes());
    let message = plan
        .project(
            BlockFormat::Q8_0,
            &w,
            &[1.; 32],
            1,
            32,
            1,
            None,
            &mut scratch,
            &mut out,
        )
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("weight output 0 block 0") && message.contains("float32"),
        "{message}"
    );
}

#[test]
fn q8_0_dispatch_block_dots_are_bit_identical_to_scalar_at_byte_extremes() {
    let mut state = 0x9e37_79b9u32;
    let mut byte = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    for format in [DotFormat::Q8_0, DotFormat::Q4_0] {
        for blocks in [1usize, 5] {
            let mut weights = vec![0u8; blocks * format.bytes()];
            let mut activations = vec![0u8; blocks * ACTIVATION_BYTES];
            for (block, (weight, activation)) in weights
                .chunks_exact_mut(format.bytes())
                .zip(activations.chunks_exact_mut(ACTIVATION_BYTES))
                .enumerate()
            {
                weight[..2]
                    .copy_from_slice(&half::f16::from_f32(0.01 + block as f32).to_le_bytes());
                activation[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
                for (lane, value) in weight[2..].iter_mut().enumerate() {
                    *value = match (block, lane % 3) {
                        (0, 0) => 0x80,
                        (0, _) => 0x7f,
                        _ => byte(),
                    };
                }
                for (lane, value) in activation[2..].iter_mut().enumerate() {
                    *value = match (block, lane % 2) {
                        (0, 0) => 127,
                        (0, _) => (-127i8) as u8,
                        _ => (byte() as i8).max(-127) as u8,
                    };
                }
            }
            let scalar = q8_0_row_dot_scalar(format, 0, &weights, &activations).unwrap();
            let dispatched = q8_0_row_dot(format, 0, &weights, &activations).unwrap();
            assert_eq!(
                scalar.to_bits(),
                dispatched.to_bits(),
                "{format:?} blocks={blocks}"
            );
            let tile: Vec<Vec<u8>> = (0..TILE_ROWS)
                .map(|lane| {
                    let mut row = activations.clone();
                    for activation in row.chunks_exact_mut(ACTIVATION_BYTES) {
                        activation[..2].copy_from_slice(
                            &half::f16::from_f32(0.25 + lane as f32).to_le_bytes(),
                        );
                        activation[2..].rotate_left(lane * 7);
                    }
                    row
                })
                .collect();
            let dots = q8_0_rows4_dot(
                format,
                0,
                &weights,
                std::array::from_fn(|lane| tile[lane].as_slice()),
            )
            .unwrap();
            for (lane, dot) in dots.iter().enumerate() {
                let expected = q8_0_row_dot_scalar(format, 0, &weights, &tile[lane]).unwrap();
                assert_eq!(
                    dot.to_bits(),
                    expected.to_bits(),
                    "{format:?} blocks={blocks} tile lane={lane}"
                );
            }
        }
    }
}

#[test]
fn q8_0_row_tiles_and_tails_are_bit_identical_to_single_row_projections() {
    for format in [BlockFormat::Q8_0, BlockFormat::Onnx(Format::Q4_0)] {
        let (k, n) = (96usize, 11usize);
        let packed = weights(format, k, n);
        let bias: Vec<_> = (0..n).map(|i| i as f32 * 0.5 - 2.).collect();
        let plan = PackedProjectionPlan::for_current_pool(ActivationArithmetic::Q8_0);
        let run = |x: &[f32], m: usize| {
            let layout = plan.layout(m, k, n).unwrap();
            let mut backing = vec![0f32; layout.bytes() / 4];
            let mut scratch = ProjectionScratch::test_binding(&mut backing);
            let mut output = vec![f32::NAN; m * n];
            plan.project(
                format,
                &packed,
                x,
                m,
                k,
                n,
                Some(&bias),
                &mut scratch,
                &mut output,
            )
            .unwrap();
            output.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        for m in [TILE_ROWS, TILE_ROWS + 1, 2 * TILE_ROWS + 3, 3 * TILE_ROWS] {
            let x: Vec<_> = (0..m * k)
                .map(|i| ((i * 31 % 89) as f32 - 44.) / 17.)
                .collect();
            let rows: Vec<_> = x.chunks_exact(k).flat_map(|row| run(row, 1)).collect();
            assert_eq!(run(&x, m), rows, "{format:?} m={m}");
        }
    }
}

#[test]
fn q8_0_row_tiles_preserve_block_order_and_extreme_scales() {
    let scales = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
    ];
    for format in [DotFormat::Q8_0, DotFormat::Q4_0] {
        for blocks in [0, 1, 7, 33] {
            let mut weights = vec![0u8; blocks * format.bytes()];
            let mut activations =
                std::array::from_fn::<_, TILE_ROWS, _>(|_| vec![0u8; blocks * ACTIVATION_BYTES]);
            for block in 0..blocks {
                let weight = &mut weights[block * format.bytes()..(block + 1) * format.bytes()];
                weight[..2].copy_from_slice(&scales[block % scales.len()].to_le_bytes());
                for (lane, code) in weight[2..].iter_mut().enumerate() {
                    *code = [128, 127, 0, 255, 1][(block + lane) % 5];
                }
                for (row, activation) in activations.iter_mut().enumerate() {
                    let activation =
                        &mut activation[block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES];
                    activation[..2].copy_from_slice(
                        &scales[(block * 3 + row + 2) % scales.len()].to_le_bytes(),
                    );
                    for (lane, code) in activation[2..].iter_mut().enumerate() {
                        *code = [127i8, -127, 0, -1, 1][(lane * 3 + row + block) % 5] as u8;
                    }
                }
            }
            let dots = q8_0_rows4_dot(
                format,
                7,
                &weights,
                std::array::from_fn(|row| activations[row].as_slice()),
            )
            .unwrap();
            for (row, dot) in dots.iter().enumerate() {
                let scalar = q8_0_row_dot_scalar(format, 7, &weights, &activations[row]).unwrap();
                assert_eq!(
                    dot.to_bits(),
                    scalar.to_bits(),
                    "{format:?}, blocks={blocks}, row={row}"
                );
            }
        }
    }
}

#[test]
fn q8_activation_uses_the_ggml_reference_reciprocal_and_halfway_rule() {
    let mut input = [0.; 2 * QK];
    // quantize_row_q8_0_ref maps this value to 4. Direct division
    // gives exactly 4.5, which would incorrectly round to 5.
    let boundary = f32::from_bits(0x3d11_2244);
    input[..3].copy_from_slice(&[1., boundary, -boundary]);
    input[QK..QK + 3].copy_from_slice(&[127., 4.5, -4.5]);
    let mut scratch = [0; 2 * ACTIVATION_BYTES];
    let blocks = prepare_activations(&input, 2, QK, &mut scratch).unwrap();
    assert_eq!(&blocks[2..5], &[127, 4, (-4i8) as u8]);
    assert_eq!(
        &blocks[ACTIVATION_BYTES + 2..ACTIVATION_BYTES + 5],
        &[127, 5, (-5i8) as u8]
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn direct_strips_keep_projection_bits_and_bound_writes() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        let arithmetic = ActivationArithmetic::Float32;
        let grouped = PackedProjectionPlan::for_current_pool(arithmetic);
        for (rows, k, n) in [(8, 33, 4), (65, 1024, 33), (19, 1025, 34), (9, 1536, 35)] {
            let direct = PackedProjectionPlan::for_matrix(arithmetic, rows, k, n);
            assert!(matches!(direct, PackedProjectionPlan::Strips(_)));
            let required = direct.layout(rows, k, n).unwrap().bytes() / 4;
            let old = grouped.layout(rows, k, n).unwrap().bytes() / 4;
            assert!(required + rows * n <= old);
            let input: Vec<_> = (0..rows * k).map(|i| (i % 29) as f32 / 13. - 1.).collect();
            let bias: Vec<_> = (0..n).map(|i| i as f32 / 23.).collect();
            for format in [
                BlockFormat::Onnx(Format::Q4_0),
                BlockFormat::Onnx(Format::Q5_0),
            ] {
                let packed = weights(format, k, n);
                for offsets in [None, Some(bias.as_slice())] {
                    let run = |plan: PackedProjectionPlan, size, out: &mut [f32]| {
                        let mut scratch = vec![f32::NAN; size];
                        plan.project(
                            format,
                            &packed,
                            &input,
                            rows,
                            k,
                            n,
                            offsets,
                            &mut ProjectionScratch::test_binding(&mut scratch),
                            out,
                        )
                    };
                    let mut expected = vec![0.; rows * n];
                    run(grouped, old, &mut expected).unwrap();
                    let mut guarded = vec![77.; rows * n + 2];
                    if required > 0 {
                        assert!(run(direct, required - 1, &mut guarded[1..=rows * n]).is_err());
                    }
                    assert!(run(direct, required, &mut guarded[1..rows * n]).is_err());
                    assert!(guarded.iter().all(|&x| x == 77.));
                    run(direct, required, &mut guarded[1..=rows * n]).unwrap();
                    assert_eq!((guarded[0], guarded[rows * n + 1]), (77., 77.));
                    for (a, b) in guarded[1..].iter().zip(&expected) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
        for (m, k, n) in [(1, 32, 64), (7, 128, 16), (8, 0, 32), (9, 64, 3)] {
            assert!(matches!(
                PackedProjectionPlan::for_matrix(arithmetic, m, k, n),
                PackedProjectionPlan::Float32(_)
            ));
        }
    });
}
