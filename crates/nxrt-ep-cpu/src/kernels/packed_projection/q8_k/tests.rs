use super::*;
use crate::kernels::block_quantized_matmul::BlockFormat;
use nxrt_ir::dequantize_packed::Format;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32 - 1.
    }
}

fn weight_blocks(format: KFormat, blocks: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut bytes: Vec<u8> = (0..blocks * format.bytes())
        .map(|_| rng.next() as u8)
        .collect();
    for block in bytes.chunks_exact_mut(format.bytes()) {
        let mut put = |at: usize, value: f32| {
            block[at..at + 2].copy_from_slice(&half::f16::from_f32(value).to_le_bytes())
        };
        match format {
            KFormat::Q2K => {
                put(80, 0.003 + 0.01 * rng.unit().abs());
                put(82, 0.002 + 0.01 * rng.unit().abs());
            }
            KFormat::Q4K | KFormat::Q5K => {
                put(0, 0.003 + 0.01 * rng.unit().abs());
                put(2, 0.002 + 0.01 * rng.unit().abs());
            }
            KFormat::Q6K => put(208, 0.001 + 0.01 * rng.unit().abs()),
        }
    }
    bytes
}

fn decoded(format: KFormat, weights: &[u8]) -> Vec<f32> {
    let block_format = match format {
        KFormat::Q2K => BlockFormat::Onnx(Format::Q2K),
        KFormat::Q4K => BlockFormat::Onnx(Format::Q4K),
        KFormat::Q5K => BlockFormat::Q5K,
        KFormat::Q6K => BlockFormat::Q6K,
    };
    let decode = block_format.scalar_decoder();
    let mut values = vec![0.; weights.len() / format.bytes() * QK_K];
    for (block, out) in weights
        .chunks_exact(format.bytes())
        .zip(values.chunks_exact_mut(QK_K))
    {
        decode(block, out);
    }
    values
}

fn quantized(values: &[f32]) -> Vec<u8> {
    let blocks = values.len().div_ceil(QK_K);
    let mut bytes = vec![0xa5; blocks * ACTIVATION_BYTES];
    quantize_row(0, values, &mut bytes).unwrap();
    bytes
}

#[test]
fn packed_scale_unpack_matches_per_index_reference() {
    let reference = |scales: &[u8], index: usize| -> (u8, u8) {
        if index < 4 {
            (scales[index] & 63, scales[index + 4] & 63)
        } else {
            (
                (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
                (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
            )
        }
    };
    let mut rng = Lcg(42);
    for _ in 0..256 {
        let block: Vec<u8> = (0..Q4_K_BYTES).map(|_| rng.next() as u8).collect();
        let (scales, mins) = q4_k_scales(&block);
        for sub in 0..8 {
            assert_eq!((scales[sub], mins[sub]), reference(&block[4..16], sub));
        }
    }
}

/// Independent ggml-layout encoders: quant values, scales and minimums are
/// chosen directly, so the oracle never consults the kernel's decoders.
fn encode_q2_k(d: f32, dmin: f32, scales: [u8; 16], mins: [u8; 16], q: &[u8]) -> Vec<u8> {
    let mut block = vec![0u8; Q2_K_BYTES];
    for (i, (&s, &m)) in scales.iter().zip(&mins).enumerate() {
        block[i] = s | (m << 4);
    }
    for (index, &value) in q.iter().enumerate() {
        let (half, quarter, lane) = (index / 128, index % 128 / 32, index % 32);
        block[16 + half * 32 + lane] |= value << (2 * quarter);
    }
    block[80..82].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    block[82..84].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
    block
}

fn encode_q4_k(d: f32, dmin: f32, scales: [u8; 8], mins: [u8; 8], q: &[u8]) -> Vec<u8> {
    let mut block = vec![0u8; Q4_K_BYTES];
    block[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    block[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
    let packed = &mut block[4..16];
    for j in 0..4 {
        packed[j] = scales[j] | ((scales[j + 4] >> 4) << 6);
        packed[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6);
        packed[j + 8] = (scales[j + 4] & 15) | ((mins[j + 4] & 15) << 4);
    }
    for (index, &value) in q.iter().enumerate() {
        let (sub, lane) = (index / 32, index % 32);
        block[16 + sub / 2 * 32 + lane] |= value << (4 * (sub % 2));
    }
    block
}

fn encode_q6_k(d: f32, scales: [i8; 16], q: &[u8]) -> Vec<u8> {
    let mut block = vec![0u8; Q6_K_BYTES];
    for (index, &value) in q.iter().enumerate() {
        let (half, quarter, lane) = (index / 128, index % 128 / 32, index % 32);
        block[64 * half + 32 * (quarter & 1) + lane] |= (value & 15) << (4 * (quarter / 2));
        block[128 + 32 * half + lane] |= (value >> 4) << (2 * quarter);
    }
    for (target, scale) in block[192..208].iter_mut().zip(scales) {
        *target = scale as u8;
    }
    block[208..210].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    block
}

/// ggml dot semantics computed per element in exact integers, combined
/// with the documented f32 order (row sums start from +0).
fn oracle(format: KFormat, weight: &[u8], q: &[u8], params: &[i32], activation: &[u8]) -> f32 {
    let activation: &ActivationBlock = activation.try_into().unwrap();
    let codes = |i: usize| i64::from(activation[4 + i] as i8);
    match format {
        KFormat::Q2K => {
            let scaled: i64 = (0..QK_K)
                .map(|i| i64::from(params[i / 16]) * i64::from(q[i]) * codes(i))
                .sum();
            let minimum: i64 = (0..QK_K)
                .map(|i| i64::from(params[16 + i / 16]) * codes(i))
                .sum();
            let d = activation_scale(activation);
            0. + ((d * f16(weight, 80)) * scaled as f32 - (d * f16(weight, 82)) * minimum as f32)
        }
        KFormat::Q4K | KFormat::Q5K => {
            let (scales, mins) = (&params[..8], &params[8..]);
            let scaled: i64 = (0..QK_K)
                .map(|i| i64::from(scales[i / 32]) * i64::from(q[i]) * codes(i))
                .sum();
            let minimum: i64 = (0..QK_K).map(|i| i64::from(mins[i / 32]) * codes(i)).sum();
            0f32 + q4_k_combine(weight, activation, scaled as i32, minimum as i32)
        }
        KFormat::Q6K => {
            let scaled: i64 = (0..QK_K)
                .map(|i| i64::from(params[i / 16]) * (i64::from(q[i]) - 32) * codes(i))
                .sum();
            0f32 + q6_k_combine(weight, activation, scaled as i32)
        }
    }
}

#[test]
fn extreme_blocks_match_independent_integer_oracle_on_every_dispatch() {
    let mut rng = Lcg(9);
    let saturated_activation = |sign: f32| {
        let mut x = vec![sign * 1e30f32; QK_K];
        x[0] = -sign * 1e30;
        x
    };
    let activations = [
        saturated_activation(1.),
        saturated_activation(-1.),
        (0..QK_K)
            .map(|i| if i % 2 == 0 { 2.5e-38 } else { -2.5e-38 })
            .collect(),
        (0..QK_K).map(|_| 1e3 * rng.unit()).collect::<Vec<f32>>(),
    ];
    let q4_cases: [(Vec<u8>, [u8; 8], [u8; 8]); 3] = [
        (vec![15; QK_K], [63; 8], [63; 8]),
        (vec![0; QK_K], [0; 8], [63; 8]),
        (
            (0..QK_K).map(|_| (rng.next() % 16) as u8).collect(),
            [1, 63, 17, 32, 5, 48, 63, 0],
            [63, 0, 9, 40, 63, 1, 22, 33],
        ),
    ];
    let q2_cases: [(Vec<u8>, [u8; 16], [u8; 16]); 3] = [
        (vec![3; QK_K], [15; 16], [0; 16]),
        (vec![0; QK_K], [0; 16], [15; 16]),
        (
            (0..QK_K).map(|_| (rng.next() % 4) as u8).collect(),
            core::array::from_fn(|i| i as u8),
            core::array::from_fn(|i| 15 - i as u8),
        ),
    ];
    let q6_cases: [(Vec<u8>, [i8; 16]); 3] = [
        (vec![63; QK_K], [127; 16]),
        (vec![0; QK_K], [-128; 16]),
        (
            (0..QK_K).map(|_| (rng.next() % 64) as u8).collect(),
            core::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 - i as i8 }),
        ),
    ];
    for x in &activations {
        let activation = quantized(x);
        let check = |format: KFormat, weight: &[u8], expected: f32| {
            let scalar = format.scalar_row_dot()(weight, &activation);
            assert!(scalar.is_finite());
            assert_eq!(
                scalar.to_bits(),
                expected.to_bits(),
                "{format:?} scalar vs oracle"
            );
            assert_eq!(
                format.row_dot()(weight, &activation).to_bits(),
                expected.to_bits(),
                "{format:?} dispatch vs oracle"
            );
        };
        for (q, scales, mins) in &q2_cases {
            let weight = encode_q2_k(0.75, 0.375, *scales, *mins, q);
            let params: Vec<i32> = scales.iter().chain(mins).map(|&v| i32::from(v)).collect();
            check(
                KFormat::Q2K,
                &weight,
                oracle(KFormat::Q2K, &weight, q, &params, &activation),
            );
        }
        for (q, scales, mins) in &q4_cases {
            let weight = encode_q4_k(0.75, 0.375, *scales, *mins, q);
            let params: Vec<i32> = scales.iter().chain(mins).map(|&v| i32::from(v)).collect();
            check(
                KFormat::Q4K,
                &weight,
                oracle(KFormat::Q4K, &weight, q, &params, &activation),
            );
        }
        for (q, scales) in &q6_cases {
            let weight = encode_q6_k(0.5, *scales, q);
            let params: Vec<i32> = scales.iter().map(|&v| i32::from(v)).collect();
            check(
                KFormat::Q6K,
                &weight,
                oracle(KFormat::Q6K, &weight, q, &params, &activation),
            );
        }
    }
}

#[test]
fn q2_k_accumulates_weight_blocks_in_k_order() {
    let (codes, scales, minimums) = ([3; QK_K], [15; 16], [0; 16]);
    let weight = encode_q2_k(0.75, 0.375, scales, minimums, &codes);
    let params: [i32; 32] = core::array::from_fn(|i| if i < 16 { 15 } else { 0 });
    let values = [1e20, 1., -1e20].map(|value| [value; QK_K]).concat();
    let activation = quantized(&values);
    let block = |i: usize| {
        oracle(
            KFormat::Q2K,
            &weight,
            &codes,
            &params,
            &activation[i * ACTIVATION_BYTES..][..ACTIVATION_BYTES],
        )
    };
    let (a, b, c) = (block(0), block(1), block(2));
    let expected = a + b + c;
    assert_ne!(expected, (a + c) + b, "fixture must detect reordering");
    let actual = KFormat::Q2K.row_dot()(&weight.repeat(3), &activation);
    assert_eq!(actual.to_bits(), expected.to_bits());
}

#[test]
fn activation_scale_follows_first_signed_maximum_and_extremes() {
    let first_negative = quantized(&[-2., 2., 1.]);
    let scale = |bytes: &[u8]| Q8KBlock::from_bytes(bytes).unwrap().scale();
    assert_eq!(scale(&first_negative), 1. / (-127f32 / -2.));
    assert_eq!(first_negative[4] as i8, -127);
    assert_eq!(first_negative[5] as i8, 127);
    let first_positive = quantized(&[2., -2., 1.]);
    assert_eq!(scale(&first_positive), 1. / (-127. / 2.));
    assert_eq!(first_positive[4] as i8, -127);
    assert_eq!(first_positive[5] as i8, 127);
    assert_eq!(first_positive[6] as i8, -64);
    let huge = quantized(&[f32::MAX, -f32::MAX / 2.]);
    assert!(scale(&huge).is_finite());
    assert_eq!(huge[4] as i8, -127);
    assert_eq!(huge[5] as i8, 64);
    // Outside ggml's nearest_int range: a maximum below 127/f32::MAX
    // overflows iscale, and q8_k explicitly stores the all-zero block.
    let tiny = quantized(&[f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 0.]);
    assert_eq!(tiny, [0; ACTIVATION_BYTES]);
}

#[test]
fn quantization_matches_ggml_q8_k_reference() {
    let mut values = vec![0f32; 2 * QK_K + 21];
    values[3] = -127.;
    values[7..12].copy_from_slice(&[127., 63.5, 62.5, -0.5, 1.5]);
    values[20] = -63.5;
    values[2 * QK_K + 20] = 127.;
    let bytes = quantized(&values);
    let mut scalar = vec![0x5a; bytes.len()];
    codec::encode_row(&values, &mut scalar).unwrap();
    assert_eq!(bytes, scalar, "dispatch must preserve the scalar wire bits");

    let blocks = activation_blocks(&bytes);
    let block = Q8KBlock::from_array(&blocks[0]);
    assert_eq!(block.scale().to_bits(), 1f32.to_bits());
    assert_eq!(block.codes()[3], -127);
    assert_eq!(&block.codes()[7..12], &[127, 64, 62, 0, 2]);
    assert_eq!(block.codes()[20], -64);
    assert_eq!((block.group_sum(0), block.group_sum(1)), (128, -64));
    assert_eq!(blocks[1], [0; ACTIVATION_BYTES]);
    let tail = Q8KBlock::from_array(&blocks[2]);
    assert_eq!(tail.codes()[20], -127);
    assert!(tail.codes()[21..].iter().all(|&code| code == 0));
}

#[test]
fn parallel_activation_preparation_matches_scalar_rows_and_reports_bad_column() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            assert!(crate::task_runtime::caller_has_standard_fp_mode());
            let (rows, k) = (8, 4097usize);
            let stride = k.div_ceil(QK_K) * ACTIVATION_BYTES;
            let mut input: Vec<f32> = (0..rows * k).map(|i| (i % 511) as f32 - 255.).collect();
            let mut actual = vec![0xa5; rows * stride];
            let mut expected = vec![0x5a; rows * stride];
            for (values, target) in input.chunks_exact(k).zip(expected.chunks_exact_mut(stride)) {
                codec::encode_row(values, target).unwrap();
            }
            assert_eq!(
                prepare_activations(&input, rows, k, &mut actual).unwrap(),
                expected
            );

            input[6 * k + 257] = f32::NEG_INFINITY;
            let error = prepare_activations(&input, rows, k, &mut actual).unwrap_err();
            assert!(error.to_string().contains("row 6 column 257 is non-finite"));
        });
}

#[test]
fn integer_dots_match_decoded_reference_and_avx2_is_bit_identical() {
    for format in [KFormat::Q2K, KFormat::Q4K, KFormat::Q5K, KFormat::Q6K] {
        for (seed, blocks) in [(1, 1), (2, 3), (3, 8)] {
            let weights = weight_blocks(format, blocks, seed);
            let mut rng = Lcg(seed + 100);
            let x: Vec<f32> = (0..blocks * QK_K).map(|_| 3. * rng.unit()).collect();
            let activations = quantized(&x);
            let scalar = format.scalar_row_dot()(&weights, &activations);
            assert_eq!(
                scalar.to_bits(),
                format.row_dot()(&weights, &activations).to_bits(),
                "{format:?} dispatch must be bit-identical to scalar"
            );
            let weight = decoded(format, &weights);
            let mut expected = 0f64;
            let mut magnitude = 0f64;
            for (index, &w) in weight.iter().enumerate() {
                let block = &activation_blocks(&activations)[index / QK_K];
                let a =
                    f64::from(activation_scale(block)) * f64::from(block[4 + index % QK_K] as i8);
                expected += f64::from(w) * a;
                magnitude += (f64::from(w) * a).abs();
            }
            let bound = 64. * f64::from(f32::EPSILON) * magnitude + 1e-6;
            assert!(
                (f64::from(scalar) - expected).abs() <= bound,
                "{format:?} blocks={blocks}: {scalar} vs {expected} (bound {bound})"
            );
        }
    }
}

#[test]
fn projection_handles_rows_bias_partial_k_and_rejects_non_finite() {
    // N=11 uses one shard; N=23 uses 16 + 7, with a tile and a row tail
    // in the second shard.
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            for n in [11, 23] {
                projection_handles_rows_bias_partial_k_and_rejects_non_finite_body(n);
            }
        });
}

#[test]
fn tiled_dots_are_bit_identical_to_single_row_dots() {
    for format in [KFormat::Q2K, KFormat::Q4K, KFormat::Q6K] {
        for (seed, blocks) in [(11, 1), (12, 3), (13, 8)] {
            let stride = blocks * format.bytes();
            let weights = weight_blocks(format, TILE * blocks, seed);
            let mut rng = Lcg(seed + 7);
            let x: Vec<f32> = (0..blocks * QK_K)
                .map(|i| if i % 97 == 0 { -1e4 } else { 5. * rng.unit() })
                .collect();
            let activations = quantized(&x);
            let rows: [&[u8]; TILE] =
                std::array::from_fn(|lane| &weights[lane * stride..(lane + 1) * stride]);
            for tile in [format.tile_dot(), format.scalar_tile_dot()] {
                let dots = tile(rows, &activations);
                for lane in 0..TILE {
                    assert_eq!(
                        dots[lane].to_bits(),
                        format.scalar_row_dot()(rows[lane], &activations).to_bits(),
                        "{format:?} blocks={blocks} lane={lane}"
                    );
                }
            }
        }
    }
}

#[test]
fn q2_k_dots_preserve_signed_wire_codes_and_per_row_truncation() {
    let format = KFormat::Q2K;
    let codes = [
        [0; QK_K],
        [i8::MIN; QK_K],
        std::array::from_fn(|i| if i % 2 == 0 { i8::MIN } else { i8::MAX }),
        std::array::from_fn(|i| (i * 73 + i / codec::GROUP_ELEMENTS * 11) as i8),
    ];
    for blocks in [1, 2, 9] {
        let mut weights: [Vec<u8>; TILE] =
            std::array::from_fn(|lane| weight_blocks(format, blocks, 17 + lane as u64));
        for block in weights[0].chunks_exact_mut(Q2_K_BYTES) {
            block[..80].fill(0xff);
        }
        for row in &mut weights {
            row.insert(0, 0xa5);
            row.push(0xa5);
        }
        let rows = weights.each_ref().map(|row| &row[1..]);
        let unequal_rows = [
            &rows[0][..(blocks - 1) * Q2_K_BYTES + 1],
            rows[1],
            &[],
            rows[3],
        ];
        for (pattern, codes) in codes.iter().enumerate() {
            let mut activation = vec![0xa5];
            for block in 0..blocks {
                let d = [0.125f32, -0.035, 0.0025][block % 3];
                activation.extend_from_slice(&d.to_le_bytes());
                activation.extend(codes.iter().map(|&code| code as u8));
                for group in codes.chunks_exact(codec::GROUP_ELEMENTS) {
                    let sum: i16 = group.iter().map(|&code| i16::from(code)).sum();
                    activation.extend_from_slice(&sum.to_le_bytes());
                }
            }
            activation.push(0xa5);
            let activation = &activation[1..];
            let short_activation = &activation[..(blocks - 1) * ACTIVATION_BYTES + 1];
            for (case, rows, activation) in [
                ("matched", rows, activation),
                ("short activation", rows, short_activation),
                ("unequal weights", unequal_rows, activation),
            ] {
                let expected = rows.map(|row| q2_k_row_scalar(row, activation).to_bits());
                assert_eq!(
                    format.tile_dot()(rows, activation).map(f32::to_bits),
                    expected,
                    "{case}: tile blocks={blocks}, pattern={pattern}"
                );
                for (lane, row) in rows.into_iter().enumerate() {
                    assert_eq!(
                        format.row_dot()(row, activation).to_bits(),
                        expected[lane],
                        "{case}: row blocks={blocks}, pattern={pattern}, lane={lane}"
                    );
                }
            }
        }
    }
}

fn projection_handles_rows_bias_partial_k_and_rejects_non_finite_body(n: usize) {
    use super::super::{ActivationArithmetic, PackedProjectionPlan};
    let (rows, k) = (3usize, 300usize);
    let blocks = k.div_ceil(QK_K);
    for format in [KFormat::Q2K, KFormat::Q4K, KFormat::Q5K, KFormat::Q6K] {
        let block_format = match format {
            KFormat::Q2K => BlockFormat::parse_projection(Format::Q2K.name()).unwrap(),
            KFormat::Q4K => BlockFormat::Onnx(Format::Q4K),
            KFormat::Q5K => BlockFormat::Q5K,
            KFormat::Q6K => BlockFormat::Q6K,
        };
        let packed = weight_blocks(format, n * blocks, 7);
        let x: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.) / 17.)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 - 2.).collect();
        let plan = PackedProjectionPlan::for_current_pool(ActivationArithmetic::Q8K);
        let layout = plan.layout(rows, k, n).unwrap();
        let mut backing = vec![91f32; layout.bytes() / 4];
        let mut actual = vec![f32::NAN; rows * n];
        let mut scratch =
            super::super::super::decoded_projection::ProjectionScratch::test_binding(&mut backing);
        plan.project(
            block_format,
            &packed,
            &x,
            rows,
            k,
            n,
            Some(&bias),
            &mut scratch,
            &mut actual,
        )
        .unwrap();
        let stride = blocks * format.bytes();
        for row in 0..rows {
            let mut padded = x[row * k..(row + 1) * k].to_vec();
            padded.resize(blocks * QK_K, 0.);
            let activations = quantized(&padded);
            for feature in 0..n {
                let expected = format.scalar_row_dot()(
                    &packed[feature * stride..(feature + 1) * stride],
                    &activations,
                ) + bias[feature];
                assert_eq!(actual[row * n + feature].to_bits(), expected.to_bits());
            }
        }
        let mut bad = x.clone();
        bad[k + 4] = f32::NAN;
        let error = plan
            .project(
                block_format,
                &packed,
                &bad,
                rows,
                k,
                n,
                None,
                &mut scratch,
                &mut actual,
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("row 1 column 4") && error.contains("float32"),
            "{error}"
        );
    }
    assert!(
        KFormat::from_format(BlockFormat::Onnx(Format::Q4_0))
            .unwrap_err()
            .to_string()
            .contains("gguf:q4_k")
    );
}

#[test]
fn rows8_repack_dots_are_bit_identical_to_original_rows() {
    let mut rng = Lcg(77);
    for blocks in [1usize, 2, 3] {
        let n = 16;
        let weights = weight_blocks(KFormat::Q4K, n * blocks, 100 + blocks as u64);
        let k = blocks * QK_K;
        let mut repacked = vec![0xcd; q4_k_rows8_bytes(k, n).unwrap()];
        repack_q4_k_rows8(&weights, k, n, &mut repacked).unwrap();
        let x: Vec<f32> = (0..k)
            .map(|i| if i % 89 == 0 { -3e3 } else { 7. * rng.unit() })
            .collect();
        let activations = quantized(&x);
        let tile: Vec<Vec<u8>> = (0..GEMM_ROWS)
            .map(|row| {
                let x: Vec<f32> = (0..k)
                    .map(|i| {
                        if (i + row) % 61 == 0 {
                            2e3
                        } else {
                            5. * rng.unit()
                        }
                    })
                    .collect();
                quantized(&x)
            })
            .collect();
        let tile: [&[u8]; GEMM_ROWS] = std::array::from_fn(|row| tile[row].as_slice());
        let stride = blocks * Q4_K_BYTES;
        let group_stride = blocks * Q4_K_ROWS8_BYTES;
        for group in 0..n / ROWS8 {
            let packed_group = &repacked[group * group_stride..][..group_stride];
            for gemm in [rows8_gemm_dot(), q4_k_rows8_gemm_scalar as Rows8GemmDot] {
                for (activation, dots) in tile.iter().zip(gemm(packed_group, tile)) {
                    for (lane, dot) in dots.iter().enumerate() {
                        let row = group * ROWS8 + lane;
                        assert_eq!(
                            dot.to_bits(),
                            q4_k_row_scalar(&weights[row * stride..][..stride], activation)
                                .to_bits(),
                            "gemm blocks={blocks} row={row}"
                        );
                    }
                }
            }
            for dot in [rows8_dot(), q4_k_rows8_scalar as Rows8Dot] {
                let dots = dot(packed_group, &activations);
                for (lane, dot) in dots.iter().enumerate() {
                    let row = group * ROWS8 + lane;
                    assert_eq!(
                        dot.to_bits(),
                        q4_k_row_scalar(&weights[row * stride..][..stride], &activations).to_bits(),
                        "blocks={blocks} row={row}"
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                for (lane, dot) in q4_k_rows8_avx2_dispatch(packed_group, &activations)
                    .iter()
                    .enumerate()
                {
                    let row = group * ROWS8 + lane;
                    assert_eq!(
                        dot.to_bits(),
                        q4_k_row_scalar(&weights[row * stride..][..stride], &activations).to_bits(),
                        "avx2 rows8 blocks={blocks} row={row}"
                    );
                }
                for (activation, dots) in tile
                    .iter()
                    .zip(q4_k_rows8_gemm_avx2_dispatch(packed_group, tile))
                {
                    for (lane, dot) in dots.iter().enumerate() {
                        let row = group * ROWS8 + lane;
                        assert_eq!(
                            dot.to_bits(),
                            q4_k_row_scalar(&weights[row * stride..][..stride], activation)
                                .to_bits(),
                            "avx2 rows8 gemm blocks={blocks} row={row}"
                        );
                    }
                }
            }
        }
        if let Some(gemm16_4) = rows16_gemm4_dot() {
            let g0 = &repacked[..group_stride];
            let g1 = &repacked[group_stride..2 * group_stride];
            for (activation, dots) in tile.iter().zip(gemm16_4(g0, g1, tile)) {
                for (lane, dot) in dots.iter().enumerate() {
                    assert_eq!(
                        dot.to_bits(),
                        q4_k_row_scalar(&weights[lane * stride..][..stride], activation).to_bits(),
                        "rows16 gemm4 blocks={blocks} row={lane}"
                    );
                }
            }
        }
        if let Some(gemm16_8) = rows16_gemm8_dot() {
            let g0 = &repacked[..group_stride];
            let g1 = &repacked[group_stride..2 * group_stride];
            let tile8: [&[u8]; GEMM_ROWS8] = std::array::from_fn(|r| tile[r % GEMM_ROWS]);
            for (activation, dots) in tile8.iter().zip(gemm16_8(g0, g1, tile8)) {
                for (lane, dot) in dots.iter().enumerate() {
                    assert_eq!(
                        dot.to_bits(),
                        q4_k_row_scalar(&weights[lane * stride..][..stride], activation).to_bits(),
                        "rows16 gemm8 blocks={blocks} row={lane}"
                    );
                }
            }
        }
    }
    let error = repack_q4_k_rows8(&[0; Q4_K_BYTES], QK_K, 1, &mut [0; 1])
        .unwrap_err()
        .to_string();
    assert!(error.contains("rows8 repack storage"), "{error}");
}

#[test]
fn rows8_projection_matches_original_layout_across_shards_and_tails() {
    let (rows, k, n) = (3usize, 300usize, 29usize);
    let blocks = k.div_ceil(QK_K);
    let format = BlockFormat::Onnx(Format::Q4K);
    let packed = weight_blocks(KFormat::Q4K, n * blocks, 5);
    let mut repacked = vec![0; q4_k_rows8_bytes(k, n).unwrap()];
    repack_q4_k_rows8(&packed, k, n, &mut repacked).unwrap();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 3.).collect();
    for threads in [0usize, 1, 3, 5] {
        let run = || {
            for rows in [1usize, rows, GEMM_ROWS, 2 * GEMM_ROWS + 1] {
                let x: Vec<f32> = (0..rows * k)
                    .map(|i| ((i * 53 % 97) as f32 - 48.) / 13.)
                    .collect();
                let run = |rows8: Option<&[u8]>| {
                    let mut backing = vec![
                        0f32;
                        super::super::PackedProjectionPlan::Q8K
                            .layout(rows, k, n)
                            .unwrap()
                            .bytes()
                            / 4
                    ];
                    let mut scratch =
                        super::super::super::decoded_projection::ProjectionScratch::test_binding(
                            &mut backing,
                        );
                    let mut output = vec![f32::NAN; rows * n];
                    match rows8 {
                        Some(rows8) => project_rows8(
                            format,
                            &packed,
                            rows8,
                            &x,
                            rows,
                            k,
                            n,
                            Some(&bias),
                            &mut scratch,
                            &mut output,
                        ),
                        None => project(
                            format,
                            &packed,
                            &x,
                            rows,
                            k,
                            n,
                            Some(&bias),
                            &mut scratch,
                            &mut output,
                        ),
                    }
                    .unwrap();
                    output.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                };
                assert_eq!(
                    run(Some(&repacked)),
                    run(None),
                    "threads={threads} rows={rows}"
                );
            }
        };
        if threads == 0 {
            run();
        } else {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(run);
        }
    }
    let mut backing = vec![
        0f32;
        super::super::PackedProjectionPlan::Q8K
            .layout(rows, k, n)
            .unwrap()
            .bytes()
            / 4
    ];
    let mut scratch =
        super::super::super::decoded_projection::ProjectionScratch::test_binding(&mut backing);
    let error = project_rows8(
        BlockFormat::Q6K,
        &weight_blocks(KFormat::Q6K, n * blocks, 1),
        &repacked,
        &vec![0.; rows * k],
        rows,
        k,
        n,
        None,
        &mut scratch,
        &mut vec![0.; rows * n],
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("gguf:q4_k"), "{error}");
}

#[test]
fn q6_k_tile_gemm_m_is_bit_identical_to_scalar() {
    let mut rng = Lcg(91);
    for blocks in [1usize, 2, 3] {
        let k = blocks * QK_K;
        let weights = weight_blocks(KFormat::Q6K, TILE * blocks, 200 + blocks as u64);
        let stride = blocks * Q6_K_BYTES;
        let tile_w: [&[u8]; TILE] = std::array::from_fn(|lane| &weights[lane * stride..][..stride]);
        let act_rows: Vec<Vec<u8>> = (0..GEMM_ROWS16)
            .map(|row| {
                let x: Vec<f32> = (0..k)
                    .map(|i| {
                        if (i + row) % 71 == 0 {
                            -2.5e3
                        } else {
                            6. * rng.unit()
                        }
                    })
                    .collect();
                quantized(&x)
            })
            .collect();
        if let Some(gemm4) = KFormat::Q6K.tile_gemm4_dot() {
            let a4: [&[u8]; GEMM_ROWS] = std::array::from_fn(|r| act_rows[r].as_slice());
            for (r, dots) in gemm4(tile_w, a4).into_iter().enumerate() {
                for (lane, dot) in dots.into_iter().enumerate() {
                    assert_eq!(
                        dot.to_bits(),
                        q6_k_row_scalar(tile_w[lane], a4[r]).to_bits(),
                        "q6_k gemm4 blocks={blocks} r={r} lane={lane}"
                    );
                }
            }
        }
        if let Some(gemm8) = KFormat::Q6K.tile_gemm8_dot() {
            let a8: [&[u8]; GEMM_ROWS8] = std::array::from_fn(|r| act_rows[r].as_slice());
            for (r, dots) in gemm8(tile_w, a8).into_iter().enumerate() {
                for (lane, dot) in dots.into_iter().enumerate() {
                    assert_eq!(
                        dot.to_bits(),
                        q6_k_row_scalar(tile_w[lane], a8[r]).to_bits(),
                        "q6_k gemm8 blocks={blocks} r={r} lane={lane}"
                    );
                }
            }
        }
        if let Some(gemm16) = KFormat::Q6K.tile_gemm16_dot() {
            let a16: [&[u8]; GEMM_ROWS16] = std::array::from_fn(|r| act_rows[r].as_slice());
            for (r, dots) in gemm16(tile_w, a16).into_iter().enumerate() {
                for (lane, dot) in dots.into_iter().enumerate() {
                    assert_eq!(
                        dot.to_bits(),
                        q6_k_row_scalar(tile_w[lane], a16[r]).to_bits(),
                        "q6_k gemm16 blocks={blocks} r={r} lane={lane}"
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx_vnni_q4_k_rows8_rows16_and_gemm4_match_scalar_bit_for_bit() {
    let run_vex = super::super::rows8_common::has_avx_vnni();
    let run_evex = super::super::rows8_common::has_avx512_vnni();
    if !run_vex && !run_evex {
        return;
    }
    let blocks = 3;
    let k = blocks * QK_K;
    let n = 16;
    let packed = weight_blocks(KFormat::Q4K, n * blocks, 0x8001);
    let mut r8 = vec![0u8; q4_k_rows8_bytes(k, n).unwrap()];
    repack_q4_k_rows8(&packed, k, n, &mut r8).unwrap();
    let group_stride = blocks * Q4_K_ROWS8_BYTES;
    let g0 = &r8[..group_stride];
    let g1 = &r8[group_stride..2 * group_stride];

    let mut rng = Lcg(0x8002);
    let act_rows: Vec<Vec<u8>> = (0..GEMM_ROWS)
        .map(|row| {
            let xs: Vec<f32> = (0..k).map(|_| rng.unit() * 4.0).collect();
            let mut out = vec![0u8; blocks * ACTIVATION_BYTES];
            quantize_row(row, &xs, &mut out).unwrap();
            out
        })
        .collect();
    let a_refs: [&[u8]; GEMM_ROWS] = std::array::from_fn(|r| act_rows[r].as_slice());

    let want_g1 = q4_k_rows8_scalar(g1, a_refs[0]);
    let check = |m1: [f32; ROWS8],
                 r16: ([f32; ROWS8], [f32; ROWS8]),
                 m4: [[f32; ROWS8]; GEMM_ROWS],
                 label: &str| {
        for r in 0..GEMM_ROWS {
            let want_g0 = q4_k_rows8_scalar(g0, a_refs[r]);
            for lane in 0..ROWS8 {
                assert_eq!(
                    m4[r][lane].to_bits(),
                    want_g0[lane].to_bits(),
                    "q4_k {label} gemm4 r={r} lane={lane}"
                );
                if r == 0 {
                    assert_eq!(m1[lane].to_bits(), want_g0[lane].to_bits());
                    assert_eq!(r16.0[lane].to_bits(), want_g0[lane].to_bits());
                    assert_eq!(r16.1[lane].to_bits(), want_g1[lane].to_bits());
                }
            }
        }
    };
    if run_vex {
        check(
            unsafe { avx_vnni::q4_k_rows8(g0, a_refs[0]) },
            unsafe { avx_vnni::q4_k_rows16(g0, g1, a_refs[0]) },
            unsafe { avx_vnni::q4_k_rows8_gemm(g0, a_refs) },
            "avx_vnni",
        );
    }
    if run_evex {
        check(
            unsafe { avx_vnni::evex_test::q4_k_rows8(g0, a_refs[0]) },
            unsafe { avx_vnni::evex_test::q4_k_rows16(g0, g1, a_refs[0]) },
            unsafe { avx_vnni::evex_test::q4_k_rows8_gemm(g0, a_refs) },
            "evex256",
        );
    }
}
