use super::*;
use crate::dtype::to_dense_f32_widen;
use crate::kernels::sdpa::{NoMask, SdpaTensors, sdpa_f32};
use crate::kernels::testutil::Owned;
use onnx_runtime_ep_api::DevicePtrMut;

#[test]
fn mqa_partitions_cover_every_query_row_once_including_group_crossings() {
    for (batch, heads, seq) in [(0, 7, 3), (1, 1, 1), (1, 16, 1), (3, 6, 11)] {
        let rows = batch * heads * seq;
        for workers in [1, 2, 3, 8, 32] {
            let partitions = Partitions::new(rows, workers);
            let mut visits = vec![0; rows];
            for task in 0..partitions.count {
                let range = partitions.range(task);
                assert!(!range.is_empty());
                for row in range {
                    visits[row] += 1;
                }
            }
            assert!(visits.iter().all(|&count| count == 1));
            assert!(partitions.count <= workers);
        }
    }
    let q = [1, 32, 1, 13];
    let kv = [1, 1, 8192, 13];
    let v = [1, 1, 8192, 7];
    let plan = StoragePlan::new(q, kv, v, false).unwrap();
    let capture = StoragePlan::new(q, kv, v, true).unwrap();
    assert_eq!(capture.partitions.count, 1);
    #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
    {
        let bound = crate::task_runtime::range_scratch_slots(32, 2);
        assert_eq!(plan.partitions.count, bound);
        assert!(plan.partitions.count <= 16);
        assert!(plan.query_tile >= 2, "MQA tasks must retain KV tile reuse");
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
    assert_eq!(plan.partitions.count, 1);
}

struct Bias<'a> {
    q_seq: usize,
    bounds: &'a [(usize, usize)],
}
impl AttnBias for Bias<'_> {
    fn at(&self, batch: usize, head: usize, query: usize, key: usize) -> f32 {
        let (lo, hi) = self.bounds[batch * self.q_seq + query];
        if query == 0 || key < lo || key >= hi || key % 5 == 1 {
            f32::NEG_INFINITY
        } else {
            (head % 3) as f32 * 0.031
        }
    }
}

#[test]
fn mqa_noncapture_partitions_match_independent_scalar_attention_and_refresh_loans() {
    for (batch, heads, kv_heads, seq, kv_seq) in [(1, 12, 1, 3, 2049), (2, 6, 2, 7, 67)] {
        let (dim, vdim) = (13, 7);
        let data = |len, shift: f32| -> Vec<f32> {
            (0..len).map(|i| (i as f32 * 0.17 + shift).sin()).collect()
        };
        let q = data(batch * heads * seq * dim, 0.);
        let k = Owned::f16(
            &[batch, kv_heads, kv_seq, dim],
            &data(batch * kv_heads * kv_seq * dim, 0.3),
        );
        let v = Owned::bf16(
            &[batch, kv_heads, kv_seq, vdim],
            &data(batch * kv_heads * kv_seq * vdim, 0.7),
        );
        let kview = k.view();
        let vview = v.view();
        let cache_k = Cache::new(&kview, None, "K", None).unwrap();
        let cache_v = Cache::new(&vview, None, "V", None).unwrap();
        let original_k = k.bytes.clone();
        let original_v = v.bytes.clone();
        let bounds: Vec<_> = (0..batch * seq)
            .map(|row| {
                let center = kv_seq - seq + row % seq;
                (center.saturating_sub(9), center + 1)
            })
            .collect();
        let bias = Bias {
            q_seq: seq,
            bounds: &bounds,
        };
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(0.37),
            softcap: Some(1.7),
            causal: true,
            past_seq: kv_seq - seq,
            causal_fill: f32::NEG_INFINITY,
        };
        let y_len = batch * heads * seq * vdim;
        for precision in [
            KvComputePrecision::Storage,
            KvComputePrecision::Float16,
            KvComputePrecision::BFloat16,
        ] {
            let rounded = |tensor: &Owned| -> Vec<f32> {
                to_dense_f32_widen("scalar oracle", &tensor.view())
                    .unwrap()
                    .iter()
                    .map(|&x| match precision {
                        KvComputePrecision::Float16 => half::f16::from_f32(x).to_f32(),
                        KvComputePrecision::BFloat16 => half::bf16::from_f32(x).to_f32(),
                        _ => x,
                    })
                    .collect()
            };
            let expected_k = rounded(&k);
            let expected_v = rounded(&v);
            let reference = SdpaTensors {
                q: &q,
                k: &expected_k,
                v: &expected_v,
                batch,
                num_heads: heads,
                num_kv_heads: kv_heads,
                q_seq: seq,
                kv_seq,
                head_size: dim,
                v_head_size: vdim,
            };
            let mut expected = vec![0.; y_len];
            let mut live_qk = vec![0.; batch * heads * seq * kv_seq];
            sdpa_f32(
                &reference,
                &cfg,
                &bias,
                &NoMask,
                &mut expected,
                Some(QkCapture {
                    scores: &mut live_qk,
                    stage: QkCaptureStage::PostSoftmax,
                }),
            );
            let tensors = StorageTensors {
                q: &q,
                q_bshd: false,
                y_bshd: false,
                num_heads: heads,
                q_seq: seq,
                k: &cache_k,
                v: &cache_v,
                compute_precision: precision,
            };
            let mut previous: Option<Vec<f32>> = None;
            for workers in [1, 2, 3, 8, 32] {
                let plan = StoragePlan::with_partitions(
                    [batch, heads, seq, dim],
                    cache_k.shape(),
                    cache_v.shape(),
                    Partitions::new(batch * heads * seq, workers),
                )
                .unwrap();
                let bytes = plan.requirement().capacity.minimum() as usize;
                let mut backing = vec![0xffff_ffff_ffff_ffffu64; bytes.div_ceil(8)];
                for _ in 0..2 {
                    let mut actual = vec![91.; y_len];
                    execute_plan(
                        &plan,
                        &tensors,
                        &cfg,
                        &bias,
                        &mut actual,
                        None,
                        &bounds,
                        Some(WorkspaceView::new(
                            DevicePtrMut(backing.as_mut_ptr().cast()),
                            bytes,
                        )),
                    )
                    .unwrap();
                    for (&got, &want) in actual.iter().zip(&expected) {
                        assert!(
                            (got - want).abs() <= 2e-6,
                            "heads{heads}/kv{kv_heads}/tasks{workers}/{precision:?}: {got} != {want}"
                        );
                    }
                    if let Some(previous) = &previous {
                        assert_eq!(
                            &actual, previous,
                            "partitioning must not reorder a row's arithmetic"
                        );
                    }
                    previous = Some(actual);
                }
            }
        }
        assert_eq!(k.bytes, original_k);
        assert_eq!(v.bytes, original_v);
    }
}

#[test]
fn f16_four_row_causal_prefill_does_not_poison_masked_rows_with_nonfinite_v() {
    let (batch, heads, kv_heads, seq, dim) = (1, 1, 1, 4, 8);
    let q = vec![0.5f32; batch * heads * seq * dim];
    let k = Owned::f16(&[batch, kv_heads, seq, dim], &vec![0.25f32; seq * dim]);
    let mut v_vals = vec![1.0f32; seq * dim];
    // Place +inf and NaN in token 3 (visible only to query 3, masked for queries 0..3).
    v_vals[3 * dim] = f32::INFINITY;
    v_vals[3 * dim + 1] = f32::NAN;
    let v = Owned::f16(&[batch, kv_heads, seq, dim], &v_vals);
    let (kv, vv) = (k.view(), v.view());
    let cache_k = Cache::new(&kv, None, "K", None).unwrap();
    let cache_v = Cache::new(&vv, None, "V", None).unwrap();
    let bounds: Vec<_> = (0..seq).map(|i| (0, i + 1)).collect();
    let cfg = SdpaConfig {
        scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    let tensors = StorageTensors {
        q: &q,
        q_bshd: false,
        y_bshd: false,
        num_heads: heads,
        q_seq: seq,
        k: &cache_k,
        v: &cache_v,
        compute_precision: KvComputePrecision::Storage,
    };
    let plan = StoragePlan::new(
        [batch, heads, seq, dim],
        cache_k.shape(),
        cache_v.shape(),
        false,
    )
    .unwrap();
    let bytes = plan.requirement().capacity.minimum() as usize;
    let mut backing = vec![0u64; bytes.div_ceil(8)];
    let mut y = vec![0.0f32; seq * dim];
    execute_plan(
        &plan,
        &tensors,
        &cfg,
        &super::super::NoBias,
        &mut y,
        None,
        &bounds,
        Some(WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            bytes,
        )),
    )
    .unwrap();
    // Queries 0, 1, 2 must never see token 3's +inf/NaN value.
    for q_idx in 0..3 {
        for d in 0..dim {
            let got = y[q_idx * dim + d];
            assert!(
                got.is_finite() && (got - 1.0).abs() <= 1e-5,
                "query {q_idx} dim {d} was poisoned: {got}"
            );
        }
    }
}

#[test]
fn f16_flash_tile_prefill_and_split_kv_decode_match_sdpa_f32_and_isolate_nonfinite_v() {
    let data = |len, shift: f32| -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.13 + shift).sin()) * 0.5)
            .collect()
    };
    // 1) Prefill hitting BQ=16, BK=64 tiled path + 4-row + 1-row tails (`q_seq=35, kv_seq=96, dim=128`).
    {
        let (batch, heads, kv_heads, q_seq, kv_seq, dim) = (1, 8, 2, 35, 96, 128);
        let past_seq = kv_seq - q_seq;
        let q = data(batch * heads * q_seq * dim, 0.1);
        let k = Owned::f16(
            &[batch, kv_heads, kv_seq, dim],
            &data(batch * kv_heads * kv_seq * dim, 0.4),
        );
        let v = Owned::f16(
            &[batch, kv_heads, kv_seq, dim],
            &data(batch * kv_heads * kv_seq * dim, 0.9),
        );
        let (kv, vv) = (k.view(), v.view());
        let cache_k = Cache::new(&kv, None, "K", None).unwrap();
        let cache_v = Cache::new(&vv, None, "V", None).unwrap();
        let bounds: Vec<_> = (0..q_seq)
            .map(|i| {
                let hi = past_seq + i + 1;
                (hi.saturating_sub(48), hi)
            })
            .collect();
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
            softcap: None,
            causal: false,
            past_seq,
            causal_fill: f32::NEG_INFINITY,
        };
        let k_f32 = to_dense_f32_widen("ref_k", &kv).unwrap();
        let v_f32 = to_dense_f32_widen("ref_v", &vv).unwrap();
        let reference = SdpaTensors {
            q: &q,
            k: &k_f32,
            v: &v_f32,
            batch,
            num_heads: heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq,
            head_size: dim,
            v_head_size: dim,
        };
        let bias = Bias {
            q_seq,
            bounds: &bounds,
        };
        let mut expected = vec![0.0f32; batch * heads * q_seq * dim];
        sdpa_f32(&reference, &cfg, &bias, &NoMask, &mut expected, None);

        let tensors = StorageTensors {
            q: &q,
            q_bshd: false,
            y_bshd: false,
            num_heads: heads,
            q_seq,
            k: &cache_k,
            v: &cache_v,
            compute_precision: KvComputePrecision::Storage,
        };
        let plan = StoragePlan::new(
            [batch, heads, q_seq, dim],
            cache_k.shape(),
            cache_v.shape(),
            false,
        )
        .unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        let mut backing = vec![0u64; bytes.div_ceil(8)];
        let mut actual = vec![0.0f32; expected.len()];
        execute_plan(
            &plan,
            &tensors,
            &cfg,
            &bias,
            &mut actual,
            None,
            &bounds,
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )),
        )
        .unwrap();
        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= 5e-5,
                "flash prefill mismatch at {i}: got={got}, want={want}"
            );
        }
    }
    // 2) Prefill non-finite V isolation inside BQ=16, BK=64 tile.
    {
        let (batch, heads, kv_heads, seq, dim) = (1, 1, 1, 32, 128);
        let q = vec![0.25f32; seq * dim];
        let k = Owned::f16(&[batch, kv_heads, seq, dim], &vec![0.25f32; seq * dim]);
        let mut v_vals = vec![1.0f32; seq * dim];
        v_vals[31 * dim] = f32::INFINITY;
        v_vals[31 * dim + 1] = f32::NAN;
        let v = Owned::f16(&[batch, kv_heads, seq, dim], &v_vals);
        let (kv, vv) = (k.view(), v.view());
        let cache_k = Cache::new(&kv, None, "K", None).unwrap();
        let cache_v = Cache::new(&vv, None, "V", None).unwrap();
        let bounds: Vec<_> = (0..seq).map(|i| (0, i + 1)).collect();
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
            softcap: None,
            causal: false,
            past_seq: 0,
            causal_fill: f32::NEG_INFINITY,
        };
        let tensors = StorageTensors {
            q: &q,
            q_bshd: false,
            y_bshd: false,
            num_heads: heads,
            q_seq: seq,
            k: &cache_k,
            v: &cache_v,
            compute_precision: KvComputePrecision::Storage,
        };
        let plan = StoragePlan::new(
            [batch, heads, seq, dim],
            cache_k.shape(),
            cache_v.shape(),
            false,
        )
        .unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        let mut backing = vec![0u64; bytes.div_ceil(8)];
        let mut y = vec![0.0f32; seq * dim];
        execute_plan(
            &plan,
            &tensors,
            &cfg,
            &super::super::NoBias,
            &mut y,
            None,
            &bounds,
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )),
        )
        .unwrap();
        for q_idx in 0..31 {
            for d in 0..dim {
                let got = y[q_idx * dim + d];
                assert!(
                    got.is_finite() && (got - 1.0).abs() <= 1e-5,
                    "flash tile query {q_idx} dim {d} poisoned: {got}"
                );
            }
        }
    }
    // 3) Split-KV Flash-Decoding (`q_seq=1, kv_seq=640, 16H/4KVH, dim=128`).
    {
        let (batch, heads, kv_heads, q_seq, kv_seq, dim) = (1, 16, 4, 1, 640, 128);
        let q = data(batch * heads * q_seq * dim, 0.2);
        let k = Owned::f16(
            &[batch, kv_heads, kv_seq, dim],
            &data(batch * kv_heads * kv_seq * dim, 0.5),
        );
        let v = Owned::f16(
            &[batch, kv_heads, kv_seq, dim],
            &data(batch * kv_heads * kv_seq * dim, 0.8),
        );
        let (kv, vv) = (k.view(), v.view());
        let cache_k = Cache::new(&kv, None, "K", None).unwrap();
        let cache_v = Cache::new(&vv, None, "V", None).unwrap();
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
            softcap: None,
            causal: false,
            past_seq: kv_seq - 1,
            causal_fill: f32::NEG_INFINITY,
        };
        let k_f32 = to_dense_f32_widen("ref_k", &kv).unwrap();
        let v_f32 = to_dense_f32_widen("ref_v", &vv).unwrap();
        let reference = SdpaTensors {
            q: &q,
            k: &k_f32,
            v: &v_f32,
            batch,
            num_heads: heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq,
            head_size: dim,
            v_head_size: dim,
        };
        let mut expected = vec![0.0f32; batch * heads * q_seq * dim];
        sdpa_f32(
            &reference,
            &cfg,
            &super::super::NoBias,
            &NoMask,
            &mut expected,
            None,
        );

        let tensors = StorageTensors {
            q: &q,
            q_bshd: false,
            y_bshd: false,
            num_heads: heads,
            q_seq,
            k: &cache_k,
            v: &cache_v,
            compute_precision: KvComputePrecision::Storage,
        };
        let plan = StoragePlan::with_partitions(
            [batch, heads, q_seq, dim],
            cache_k.shape(),
            cache_v.shape(),
            Partitions::new(batch * heads * q_seq, 16),
        )
        .unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        let mut backing = vec![0u64; bytes.div_ceil(8)];
        let mut actual = vec![0.0f32; expected.len()];
        execute_plan(
            &plan,
            &tensors,
            &cfg,
            &super::super::NoBias,
            &mut actual,
            None,
            &[(0, kv_seq)],
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )),
        )
        .unwrap();
        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= 5e-5,
                "split-kv decode mismatch at {i}: got={got}, want={want}"
            );
        }
    }
    // 3b) Single-pass GQA F16 decode (`q_seq=1`, `D=64` group=7 and
    // `D=128` group=4) with BHSD `past` + rank-3 BSHD `cur` and NaN-poisoned output.
    for (heads, kv_heads, dim, past_seq) in [(14usize, 2usize, 64usize, 103usize), (16, 4, 128, 71)]
    {
        let batch = 1;
        let q_seq = 1;
        let kv_seq = past_seq + 1;
        let q: Vec<f32> = (0..batch * heads * dim)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let k_full: Vec<f32> = (0..batch * kv_heads * kv_seq * dim)
            .map(|i| (((i * 31 + 11) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let v_full: Vec<f32> = (0..batch * kv_heads * kv_seq * dim)
            .map(|i| (((i * 13 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let mut k_past_v = Vec::with_capacity(batch * kv_heads * past_seq * dim);
        let mut v_past_v = Vec::with_capacity(batch * kv_heads * past_seq * dim);
        let mut k_cur_bshd = Vec::with_capacity(batch * kv_heads * dim);
        let mut v_cur_bshd = Vec::with_capacity(batch * kv_heads * dim);
        for h in 0..kv_heads {
            let h_off = h * kv_seq * dim;
            k_past_v.extend_from_slice(&k_full[h_off..h_off + past_seq * dim]);
            v_past_v.extend_from_slice(&v_full[h_off..h_off + past_seq * dim]);
            k_cur_bshd.extend_from_slice(&k_full[h_off + past_seq * dim..h_off + kv_seq * dim]);
            v_cur_bshd.extend_from_slice(&v_full[h_off + past_seq * dim..h_off + kv_seq * dim]);
        }
        let k_past = Owned::f16(&[batch, kv_heads, past_seq, dim], &k_past_v);
        let v_past = Owned::f16(&[batch, kv_heads, past_seq, dim], &v_past_v);
        let k_cur = Owned::f16(&[batch, 1, kv_heads * dim], &k_cur_bshd);
        let v_cur = Owned::f16(&[batch, 1, kv_heads * dim], &v_cur_bshd);
        let (kpv, vpv, kcv, vcv) = (k_past.view(), v_past.view(), k_cur.view(), v_cur.view());
        let cache_k = Cache::new(&kcv, Some(&kpv), "K", Some(kv_heads)).unwrap();
        let cache_v = Cache::new(&vcv, Some(&vpv), "V", Some(kv_heads)).unwrap();

        let k_full_f16 = Owned::f16(&[batch, kv_heads, kv_seq, dim], &k_full);
        let v_full_f16 = Owned::f16(&[batch, kv_heads, kv_seq, dim], &v_full);
        let (kfv, vfv) = (k_full_f16.view(), v_full_f16.view());
        let k_ref = to_dense_f32_widen("ref_k", &kfv).unwrap();
        let v_ref = to_dense_f32_widen("ref_v", &vfv).unwrap();
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
            softcap: None,
            causal: false,
            past_seq,
            causal_fill: f32::NEG_INFINITY,
        };
        let reference = SdpaTensors {
            q: &q,
            k: &k_ref,
            v: &v_ref,
            batch,
            num_heads: heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq,
            head_size: dim,
            v_head_size: dim,
        };
        let mut expected = vec![0.0f32; batch * heads * dim];
        sdpa_f32(
            &reference,
            &cfg,
            &super::super::NoBias,
            &NoMask,
            &mut expected,
            None,
        );

        let tensors = StorageTensors {
            q: &q,
            q_bshd: true,
            y_bshd: true,
            num_heads: heads,
            q_seq,
            k: &cache_k,
            v: &cache_v,
            compute_precision: KvComputePrecision::Storage,
        };
        let plan = StoragePlan::new(
            [batch, heads, q_seq, dim],
            cache_k.shape(),
            cache_v.shape(),
            false,
        )
        .unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        let mut backing = vec![0u64; bytes.div_ceil(8)];
        let mut actual = vec![f32::NAN; expected.len()];
        execute_plan(
            &plan,
            &tensors,
            &cfg,
            &super::super::NoBias,
            &mut actual,
            None,
            &[(0, kv_seq)],
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )),
        )
        .unwrap();
        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= 5e-5,
                "gqa decode D={dim} mismatch at {i}: got={got}, want={want}"
            );
        }
    }
    // 3c) Single-pass GQA F32 decode (`q_seq=1, D=256, 16H/4KVH`, Qwen3.5-9B shape)
    // over capacity-strided past + BSHD current with NaN-poisoned output.
    {
        let (batch, heads, kv_heads, q_seq, past_seq, dim) = (1, 16, 4, 1, 73, 256);
        let kv_seq = past_seq + 1;
        let q = data(batch * heads * dim, 0.15);
        let k_full = data(batch * kv_heads * kv_seq * dim, 0.45);
        let v_full = data(batch * kv_heads * kv_seq * dim, 0.75);
        let mut k_past_v = Vec::with_capacity(kv_heads * past_seq * dim);
        let mut v_past_v = Vec::with_capacity(kv_heads * past_seq * dim);
        let mut k_cur_bshd = Vec::with_capacity(kv_heads * dim);
        let mut v_cur_bshd = Vec::with_capacity(kv_heads * dim);
        for kh in 0..kv_heads {
            let base = kh * kv_seq * dim;
            k_past_v.extend_from_slice(&k_full[base..base + past_seq * dim]);
            v_past_v.extend_from_slice(&v_full[base..base + past_seq * dim]);
            k_cur_bshd.extend_from_slice(&k_full[base + past_seq * dim..base + kv_seq * dim]);
            v_cur_bshd.extend_from_slice(&v_full[base + past_seq * dim..base + kv_seq * dim]);
        }
        let kp = Owned::f32(&[batch, kv_heads, past_seq, dim], &k_past_v);
        let vp = Owned::f32(&[batch, kv_heads, past_seq, dim], &v_past_v);
        let kc = Owned::f32(&[batch, 1, kv_heads * dim], &k_cur_bshd);
        let vc = Owned::f32(&[batch, 1, kv_heads * dim], &v_cur_bshd);
        let (kpv, vpv, kcv, vcv) = (kp.view(), vp.view(), kc.view(), vc.view());
        let cache_k = Cache::new(&kcv, Some(&kpv), "K", Some(kv_heads)).unwrap();
        let cache_v = Cache::new(&vcv, Some(&vpv), "V", Some(kv_heads)).unwrap();
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
            softcap: None,
            causal: false,
            past_seq,
            causal_fill: f32::NEG_INFINITY,
        };
        let reference = SdpaTensors {
            q: &q,
            k: &k_full,
            v: &v_full,
            batch,
            num_heads: heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq,
            head_size: dim,
            v_head_size: dim,
        };
        let mut expected = vec![0.0f32; batch * heads * q_seq * dim];
        sdpa_f32(
            &reference,
            &cfg,
            &super::super::NoBias,
            &NoMask,
            &mut expected,
            None,
        );
        let tensors = StorageTensors {
            q: &q,
            q_bshd: false,
            y_bshd: false,
            num_heads: heads,
            q_seq,
            k: &cache_k,
            v: &cache_v,
            compute_precision: KvComputePrecision::Storage,
        };
        let plan = StoragePlan::new(
            [batch, heads, q_seq, dim],
            cache_k.shape(),
            cache_v.shape(),
            false,
        )
        .unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        let mut backing = vec![0u64; bytes.div_ceil(8)];
        let mut actual = vec![f32::NAN; expected.len()];
        execute_plan(
            &plan,
            &tensors,
            &cfg,
            &super::super::NoBias,
            &mut actual,
            None,
            &[(0, kv_seq)],
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )),
        )
        .unwrap();
        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= 5e-5,
                "gqa f32 decode D=256 mismatch at {i}: got={got}, want={want}"
            );
        }
    }
    // 4) GQA-grouped outer-product prefill (`q_seq=13`, `kv_seq=73`,
    // `16H/4KVH`, `dim=128`) in both BHSD and rank-3 BSHD layouts, plus
    // non-finite V fallback isolation on masked keys.
    {
        let (batch, heads, kv_heads, q_seq, kv_seq, dim) = (1, 16, 4, 13, 73, 128);
        let q_bhsd = data(batch * heads * q_seq * dim, 0.3);
        let mut q_bshd = vec![0.0f32; q_bhsd.len()];
        for h in 0..heads {
            for s in 0..q_seq {
                let src = (h * q_seq + s) * dim;
                let dst = (s * heads + h) * dim;
                q_bshd[dst..dst + dim].copy_from_slice(&q_bhsd[src..src + dim]);
            }
        }
        let k = Owned::f16(
            &[batch, kv_heads, kv_seq, dim],
            &data(batch * kv_heads * kv_seq * dim, 0.6),
        );
        let mut v_vals = data(batch * kv_heads * kv_seq * dim, 0.9);
        // Put Inf/NaN into the last key, which is masked for queries 0..12.
        v_vals[(kv_seq - 1) * dim] = f32::INFINITY;
        v_vals[(kv_seq - 1) * dim + 1] = f32::NAN;
        let v = Owned::f16(&[batch, kv_heads, kv_seq, dim], &v_vals);
        let (kv, vv) = (k.view(), v.view());
        let cache_k = Cache::new(&kv, None, "K", None).unwrap();
        let cache_v = Cache::new(&vv, None, "V", None).unwrap();
        let past_seq = kv_seq - q_seq;
        // SWA-style window `[lo, hi)` ending at `past_seq + i + 1` so the
        // last key (`kv_seq - 1`) is only visible to `i == q_seq - 1`.
        let bounds: Vec<_> = (0..q_seq)
            .map(|i| {
                let hi = past_seq + i + 1;
                let lo = hi.saturating_sub(37);
                (lo, hi)
            })
            .collect();
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
            softcap: None,
            causal: false,
            past_seq,
            causal_fill: f32::NEG_INFINITY,
        };
        let k_f32 = to_dense_f32_widen("ref_k", &kv).unwrap();
        let v_f32 = to_dense_f32_widen("ref_v", &vv).unwrap();
        let reference = SdpaTensors {
            q: &q_bhsd,
            k: &k_f32,
            v: &v_f32,
            batch,
            num_heads: heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq,
            head_size: dim,
            v_head_size: dim,
        };
        let mut expected = vec![0.0f32; q_bhsd.len()];
        super::super::sdpa_f32_windowed(
            &reference,
            &cfg,
            &super::super::NoBias,
            &mut expected,
            None,
            &bounds,
        );
        let plan = StoragePlan::new(
            [batch, heads, q_seq, dim],
            cache_k.shape(),
            cache_v.shape(),
            false,
        )
        .unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        let mut backing = vec![0u64; bytes.div_ceil(8)];

        // BHSD
        let mut actual_bhsd = vec![0.0f32; expected.len()];
        execute_plan(
            &plan,
            &StorageTensors {
                q: &q_bhsd,
                q_bshd: false,
                y_bshd: false,
                num_heads: heads,
                q_seq,
                k: &cache_k,
                v: &cache_v,
                compute_precision: KvComputePrecision::Storage,
            },
            &cfg,
            &super::super::NoBias,
            &mut actual_bhsd,
            None,
            &bounds,
            Some(WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )),
        )
        .unwrap();

        // Rank-3 BSHD direct (only when AVX-512 GQA outer-product path is active)
        let check_bshd = can_use_f16_gqa_outer_avx512(
            q_seq,
            heads,
            &cache_k,
            &cache_v,
            KvComputePrecision::Storage,
            false,
        );
        let mut actual_bshd = vec![0.0f32; expected.len()];
        if check_bshd {
            execute_plan(
                &plan,
                &StorageTensors {
                    q: &q_bshd,
                    q_bshd: true,
                    y_bshd: true,
                    num_heads: heads,
                    q_seq,
                    k: &cache_k,
                    v: &cache_v,
                    compute_precision: KvComputePrecision::Storage,
                },
                &cfg,
                &super::super::NoBias,
                &mut actual_bshd,
                None,
                &bounds,
                Some(WorkspaceView::new(
                    DevicePtrMut(backing.as_mut_ptr().cast()),
                    bytes,
                )),
            )
            .unwrap();
        }

        for h in 0..heads {
            for s in 0..(q_seq - 1) {
                for d in 0..dim {
                    let want = expected[(h * q_seq + s) * dim + d];
                    let got_bhsd = actual_bhsd[(h * q_seq + s) * dim + d];
                    assert!(
                        got_bhsd.is_finite() && (got_bhsd - want).abs() <= 5e-5,
                        "GQA outer BHSD mismatch ({h},{s},{d}): got={got_bhsd}, want={want}"
                    );
                    if check_bshd {
                        let got_bshd = actual_bshd[(s * heads + h) * dim + d];
                        assert_eq!(
                            got_bshd.to_bits(),
                            got_bhsd.to_bits(),
                            "GQA outer BSHD must be bit-identical to BHSD at ({h},{s},{d})"
                        );
                    }
                }
            }
        }
    }
    // 5) Direct Split-KV BK=64 online Flash-Decoding test with explicit
    // `splits = 2` (independent of runner core count), covering a max jump
    // across the BK=64 key boundary and non-finite V fallback on a masked key.
    #[cfg(target_arch = "x86_64")]
    if crate::dtype::f16c::available()
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        let (batch, heads, kv_heads, q_seq, kv_seq, dim) = (1, 8, 2, 1, 200, 128);
        let q = vec![0.5f32; batch * heads * q_seq * dim];
        // Keys 0..64 have small negative values; keys 64..200 have positive
        // values, forcing an online max rescale across the BK=64 boundary.
        let mut k_vals = vec![0.0f32; batch * kv_heads * kv_seq * dim];
        let mut v_vals = vec![0.0f32; batch * kv_heads * kv_seq * dim];
        for kh in 0..kv_heads {
            for s in 0..kv_seq {
                let kv = if s < 64 {
                    -0.1
                } else {
                    0.25 + (s % 7) as f32 * 0.02
                };
                let vv = ((kh * 13 + s * 3) % 19) as f32 * 0.05;
                for d in 0..dim {
                    k_vals[(kh * kv_seq + s) * dim + d] = kv;
                    v_vals[(kh * kv_seq + s) * dim + d] = vv;
                }
            }
        }
        for &poison_masked_v in &[false, true] {
            let mut v_case = v_vals.clone();
            if poison_masked_v {
                // Key 199 is outside `bounds = (0, 180)`, so its Inf/NaN V
                // must not affect output; key 179 inside bounds with very
                // negative K tests non-finite V fallback path directly.
                v_case[179 * dim] = f32::INFINITY;
                v_case[179 * dim + 1] = f32::NAN;
                // Force key 179 to zero probability via massive negative bias.
            }
            let k = Owned::f16(&[batch, kv_heads, kv_seq, dim], &k_vals);
            let v = Owned::f16(&[batch, kv_heads, kv_seq, dim], &v_case);
            let (kv, vv) = (k.view(), v.view());
            let cache_k = Cache::new(&kv, None, "K", None).unwrap();
            let cache_v = Cache::new(&vv, None, "V", None).unwrap();
            let cfg = SdpaConfig {
                scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
                softcap: None,
                causal: false,
                past_seq: kv_seq - 1,
                causal_fill: f32::NEG_INFINITY,
            };
            struct MaskKey179(bool);
            impl AttnBias for MaskKey179 {
                fn is_identity(&self) -> bool {
                    !self.0
                }
                fn at(&self, _b: usize, _h: usize, _q: usize, k: usize) -> f32 {
                    if self.0 && k == 179 {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                }
            }
            let bias = MaskKey179(poison_masked_v);
            let bounds = [(0usize, 180usize)];
            let k_f32 = to_dense_f32_widen("ref_k", &kv).unwrap();
            let v_f32 = to_dense_f32_widen("ref_v", &vv).unwrap();
            let reference = SdpaTensors {
                q: &q,
                k: &k_f32,
                v: &v_f32,
                batch,
                num_heads: heads,
                num_kv_heads: kv_heads,
                q_seq,
                kv_seq,
                head_size: dim,
                v_head_size: dim,
            };
            let mut expected = vec![0.0f32; batch * heads * q_seq * dim];
            super::super::sdpa_f32_windowed(&reference, &cfg, &bias, &mut expected, None, &bounds);
            let mut actual = vec![0.0f32; expected.len()];
            let tensors = StorageTensors {
                q: &q,
                q_bshd: false,
                y_bshd: false,
                num_heads: heads,
                q_seq,
                k: &cache_k,
                v: &cache_v,
                compute_precision: KvComputePrecision::Storage,
            };
            unsafe {
                run_f16_decode_split_kv_avx512(&tensors, &cfg, &bias, &mut actual, &bounds, 2);
            }
            for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    got.is_finite() && (got - want).abs() <= 5e-5,
                    "explicit split-kv (poison={poison_masked_v}) mismatch at {i}: got={got}, want={want}"
                );
            }
        }
    }
    // 6) NaN-score row consistency in GQA outer-product prefill: toggling a
    // non-finite V outside row 0's bounds must not change row 0's output.
    #[cfg(target_arch = "x86_64")]
    if crate::dtype::f16c::available()
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        let (batch, heads, kv_heads, q_seq, kv_seq, dim) = (1, 8, 2, 8, 64, 128);
        let mut q = vec![0.1f32; batch * heads * q_seq * dim];
        // Make query 0 of head 0 produce NaN logits.
        q[0] = f32::NAN;
        let k = Owned::f16(
            &[batch, kv_heads, kv_seq, dim],
            &vec![0.1f32; batch * kv_heads * kv_seq * dim],
        );
        let mut v_clean = vec![1.0f32; batch * kv_heads * kv_seq * dim];
        let mut v_poison = v_clean.clone();
        v_poison[(kv_seq - 1) * dim] = f32::INFINITY;
        let bounds: Vec<_> = (0..q_seq).map(|i| (0, kv_seq - q_seq + i + 1)).collect();
        let cfg = SdpaConfig {
            scale: ScaleMode::SplitSqrt(1.0 / (dim as f32).sqrt()),
            softcap: None,
            causal: false,
            past_seq: kv_seq - q_seq,
            causal_fill: f32::NEG_INFINITY,
        };
        let run_case = |v_vals: &mut [f32]| {
            let v = Owned::f16(&[batch, kv_heads, kv_seq, dim], v_vals);
            let (kv, vv) = (k.view(), v.view());
            let cache_k = Cache::new(&kv, None, "K", None).unwrap();
            let cache_v = Cache::new(&vv, None, "V", None).unwrap();
            let mut out = vec![0.0f32; q.len()];
            let tensors = StorageTensors {
                q: &q,
                q_bshd: false,
                y_bshd: false,
                num_heads: heads,
                q_seq,
                k: &cache_k,
                v: &cache_v,
                compute_precision: KvComputePrecision::Storage,
            };
            unsafe {
                run_f16_gqa_prefill_outer_avx512(
                    &tensors,
                    &cfg,
                    &super::super::NoBias,
                    &mut out,
                    &bounds,
                    2,
                    None,
                );
            }
            out
        };
        let out_clean = run_case(&mut v_clean);
        let out_poison = run_case(&mut v_poison);
        for d in 0..dim {
            assert_eq!(
                out_clean[d].to_bits(),
                out_poison[d].to_bits(),
                "row 0 output changed when unrelated key V became non-finite at dim {d}"
            );
        }
    }
}
