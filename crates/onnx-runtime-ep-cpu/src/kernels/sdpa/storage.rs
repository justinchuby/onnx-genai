use onnx_runtime_ep_api::{EpError, Result, WorkspaceRequirement, WorkspaceView};
use onnx_runtime_ir::storage_attention::KvComputePrecision;

use super::{
    AttnBias, QkCapture, QkCaptureStage, ScaleMode, SdpaConfig, SoftmaxExp, axpy_f32, dot_f32,
    softmax_in_place,
};
use crate::dtype::{
    narrow_bf16_slice_into, narrow_f16_slice_into, widen_bf16_slice_quieting_into,
    widen_f16_slice_into,
};
use crate::kernels::attention::storage::Cache;
use crate::kernels::typed_workspace::TypedWorkspace;
use crate::scoped_scratch::ScratchSlots;

pub(crate) struct StorageTensors<'a> {
    pub q: &'a [f32],
    pub num_heads: usize,
    pub q_seq: usize,
    pub k: &'a Cache<'a>,
    pub v: &'a Cache<'a>,
    /// Extra compute-only rounding; never changes the retained cache tensors.
    pub compute_precision: KvComputePrecision,
}

const TILE_FLOATS: usize = 4096;
const SCORE_FLOATS: usize = 32768;

fn tile_rows(width: usize) -> usize {
    (TILE_FLOATS / width.max(1)).max(1)
}

fn query_rows(head_size: usize, kv_seq: usize, rows: usize) -> usize {
    tile_rows(head_size)
        .min((SCORE_FLOATS / kv_seq.max(1)).max(1))
        .min(rows)
}

fn round_compute(values: &mut [f32], precision: KvComputePrecision) {
    if matches!(
        precision,
        KvComputePrecision::Storage | KvComputePrecision::Float32
    ) {
        return;
    }
    let mut bits = [0; 64];
    for chunk in values.chunks_mut(bits.len()) {
        let bits = &mut bits[..chunk.len()];
        match precision {
            KvComputePrecision::Float16 => {
                narrow_f16_slice_into(chunk, bits);
                widen_f16_slice_into(bits, chunk);
            }
            KvComputePrecision::BFloat16 => {
                narrow_bf16_slice_into(chunk, bits);
                widen_bf16_slice_quieting_into(bits, chunk);
            }
            KvComputePrecision::Storage | KvComputePrecision::Float32 => unreachable!(),
        }
    }
}

#[derive(Clone, Copy)]
struct Partitions {
    rows: usize,
    count: usize,
}

impl Partitions {
    fn new(rows: usize, tasks: usize) -> Self {
        Self {
            rows,
            count: tasks.max(1).min(rows),
        }
    }

    fn range(self, task: usize) -> std::ops::Range<usize> {
        let width = self.rows / self.count;
        let extra = self.rows % self.count;
        let start = task * width + task.min(extra);
        start..start + width + usize::from(task < extra)
    }
}

/// Metadata-only bound for both task-runtime and resident decode dispatch.
/// Backing belongs to the provider's reusable governed operation lane.
pub(crate) struct StoragePlan {
    partitions: Partitions,
    query_tile: usize,
    queries: usize,
    scores: usize,
    keys: usize,
    values: usize,
    slot_width: usize,
    workspace: TypedWorkspace<f32, 1>,
}

fn extent(name: &str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "StorageAttention: {name} extent {a} x {b} overflows; reduce context, heads, worker count or per-head dimensions"
        ))
    })
}

impl StoragePlan {
    pub(crate) fn new(q: [usize; 4], k: [usize; 4], v: [usize; 4], capture: bool) -> Result<Self> {
        if q[0] != k[0]
            || k[..3] != v[..3]
            || q[3] != k[3]
            || k[1] == 0
            || !q[1].is_multiple_of(k[1])
        {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: incompatible Q/K/V shapes {q:?}/{k:?}/{v:?}; bind common batch/sequence geometry, matching Q/K widths and divisible query/KV heads"
            )));
        }
        let rows = extent("query rows", extent("query heads", q[0], q[1])?, q[2])?;
        let tasks = if !capture && v[3] > 0 {
            #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
            {
                let work = k[2].saturating_mul(q[3].saturating_add(v[3]));
                super::sdpa_rows_per_task(rows, work).map_or(1, |grain| {
                    // Reuse each KV conversion for a pair of shared-query
                    // rows where possible, rather than one task per MQA head.
                    let reuse = if q[1] / k[1] > 1 || q[2] > 1 { 2 } else { 1 };
                    crate::task_runtime::range_scratch_slots(rows, grain.max(reuse))
                })
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
            {
                1
            }
        } else {
            1
        };
        Self::with_partitions(q, k, v, Partitions::new(rows, tasks))
    }

    fn with_partitions(
        q: [usize; 4],
        k: [usize; 4],
        v: [usize; 4],
        partitions: Partitions,
    ) -> Result<Self> {
        let group_rows = extent("query-group rows", q[1] / k[1], q[2])?;
        let max_rows = if partitions.count == 0 {
            0
        } else {
            partitions.rows.div_ceil(partitions.count)
        };
        let query_tile = query_rows(q[3], k[2], group_rows).min(max_rows);
        let queries = extent("query scratch", query_tile, q[3])?;
        let scores = extent("score scratch", query_tile, k[2])?;
        let tile = |shape: [usize; 4]| {
            if partitions.count == 0 {
                0
            } else {
                tile_rows(shape[3]).min(shape[2])
            }
        };
        let keys = extent("key tile", tile(k), k[3])?;
        let values = extent("value tile", tile(v), v[3])?;
        let slot_width = [queries, scores, keys, values]
            .into_iter()
            .try_fold(0usize, |sum, len| sum.checked_add(len))
            .ok_or_else(|| EpError::KernelFailed(
                "StorageAttention: combined scratch extent overflows; reduce context or head dimensions".into()
            ))?;
        let floats = extent("worker scratch", slot_width, partitions.count)?;
        let workspace = TypedWorkspace::new("StorageAttention", [("tiled SDPA", floats)])?;
        Ok(Self {
            partitions,
            query_tile,
            queries,
            scores,
            keys,
            values,
            slot_width,
            workspace,
        })
    }

    pub(crate) fn requirement(&self) -> WorkspaceRequirement {
        self.workspace.requirement()
    }
}

/// Tiled SDPA over borrowed, segmented storage. K/V conversion is bounded by
/// the tile width and reused across the query rows sharing that KV head.
pub(crate) fn sdpa_storage(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    y: &mut [f32],
    mut capture: Option<QkCapture<'_>>,
    bounds: &[(usize, usize)],
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    let k = t.k.shape();
    let plan = StoragePlan::new(
        [k[0], t.num_heads, t.q_seq, k[3]],
        k,
        t.v.shape(),
        capture.is_some(),
    )?;
    execute_plan(&plan, t, cfg, bias, y, capture.as_mut(), bounds, workspace)
}

#[allow(clippy::too_many_arguments)]
fn execute_plan(
    plan: &StoragePlan,
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    y: &mut [f32],
    mut capture: Option<&mut QkCapture<'_>>,
    bounds: &[(usize, usize)],
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    let output_len = extent("output", plan.partitions.rows, t.v.shape()[3])?;
    if y.len() != output_len {
        return Err(EpError::KernelFailed(format!(
            "StorageAttention: output has {} values, expected {output_len}; bind the prepared query/value geometry",
            y.len()
        )));
    }
    // SAFETY: the executor lends exclusive live Host workspace disjoint from
    // inputs/outputs. The complete layout binds before initialization or dispatch.
    unsafe {
        plan.workspace.with_buffers(workspace, |[scratch]| {
            if plan.partitions.count == 0 {
                return Ok(());
            }
            if capture.is_some() || plan.partitions.count == 1 {
                run_range(
                    plan,
                    t,
                    cfg,
                    bias,
                    0..plan.partitions.rows,
                    y,
                    capture.as_deref_mut(),
                    bounds,
                    scratch,
                );
                return Ok(());
            }
            let slots = ScratchSlots::new(
                "StorageAttention",
                scratch,
                plan.slot_width,
                plan.partitions.count,
            )?;
            let base = y.as_mut_ptr() as usize;
            let body = |task| {
                let range = plan.partitions.range(task);
                let width = t.v.shape()[3];
                // SAFETY: both blocking schedulers run each task index once;
                // partitions cover disjoint complete output rows. Each task
                // owns one scratch slot, and all borrows join before return.
                let output = std::slice::from_raw_parts_mut(
                    (base as *mut f32).add(range.start * width),
                    range.len() * width,
                );
                slots.with_slot(task, |scratch| {
                    run_range(plan, t, cfg, bias, range, output, None, bounds, scratch)
                });
            };
            if crate::kernels::matmul_nbits::decode_pool_active() {
                crate::kernels::matmul_nbits::decode_parallel_index_tasks(
                    plan.partitions.count,
                    body,
                );
            } else {
                crate::task_runtime::for_each_range(plan.partitions.count, 1, |start, end| {
                    for task in start..end {
                        body(task);
                    }
                });
            }
            Ok(())
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_range(
    plan: &StoragePlan,
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    range: std::ops::Range<usize>,
    output: &mut [f32],
    mut capture: Option<&mut QkCapture<'_>>,
    bounds: &[(usize, usize)],
    scratch: &mut [f32],
) {
    let group_rows = t.num_heads / t.k.shape()[1] * t.q_seq;
    let mut first = range.start;
    while first < range.end {
        let index = first / group_rows;
        let count = (range.end - first).min(group_rows - first % group_rows);
        let start = (first - range.start) * t.v.shape()[3];
        run_group(
            plan,
            t,
            cfg,
            bias,
            index,
            first % group_rows..first % group_rows + count,
            &mut output[start..start + count * t.v.shape()[3]],
            capture.as_deref_mut(),
            bounds,
            scratch,
        );
        first += count;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_group(
    plan: &StoragePlan,
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    index: usize,
    range: std::ops::Range<usize>,
    output: &mut [f32],
    mut capture: Option<&mut QkCapture<'_>>,
    bounds: &[(usize, usize)],
    scratch: &mut [f32],
) {
    let [_, kv_heads, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let batch = index / kv_heads;
    let kv_head = index % kv_heads;
    let first_head = kv_head * group;
    let query_tile = plan.query_tile;
    let key_tile = tile_rows(head_size);
    let value_tile = tile_rows(v_head_size);
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.),
        ScaleMode::SplitSqrt(scale) => (1., scale.sqrt()),
    };
    let scalar = capture.is_some();
    let (queries, scratch) = scratch.split_at_mut(plan.queries);
    let (scores, scratch) = scratch.split_at_mut(plan.scores);
    let (keys, values) = scratch.split_at_mut(plan.keys);
    let values = &mut values[..plan.values];
    output.fill(0.);
    for first in (range.start..range.end).step_by(query_tile) {
        let count = query_tile.min(range.end - first);
        let (lo, hi) = if bounds.is_empty() || scalar {
            (0, kv_seq)
        } else {
            (first..first + count).fold((kv_seq, 0), |(lo, hi), row| {
                let (begin, end) = bounds[batch * t.q_seq + row % t.q_seq];
                (lo.min(begin), hi.max(end))
            })
        };
        let span = hi.saturating_sub(lo);
        for row in 0..count {
            let source = ((batch * t.num_heads + first_head) * t.q_seq + first + row) * head_size;
            for col in 0..head_size {
                queries[row * head_size + col] = t.q[source + col] * operand_scale;
            }
        }
        for tile in (lo..hi).step_by(key_tile) {
            let width = key_tile.min(hi - tile);
            let keys = &mut keys[..width * head_size];
            for token in 0..width {
                t.k.read_row(
                    batch,
                    kv_head,
                    tile + token,
                    &mut keys[token * head_size..(token + 1) * head_size],
                );
            }
            round_compute(keys, t.compute_precision);
            for value in keys.iter_mut() {
                *value *= operand_scale;
            }
            for row in 0..count {
                let head = first_head + (first + row) / t.q_seq;
                let query = (first + row) % t.q_seq;
                let q = &queries[row * head_size..(row + 1) * head_size];
                for token in 0..width {
                    let key = tile + token;
                    let k = &keys[token * head_size..(token + 1) * head_size];
                    let dot = if scalar {
                        q.iter().zip(k).fold(0., |sum, (&q, &k)| sum + q * k)
                    } else {
                        dot_f32(q, k)
                    };
                    let mut score = dot * post_scale;
                    let position = ((batch * t.num_heads + head) * t.q_seq + query) * kv_seq + key;
                    if let Some(cap) = capture.as_mut()
                        && cap.stage == QkCaptureStage::PostScale
                    {
                        cap.scores[position] = score;
                    }
                    if let Some(softcap) = cfg.softcap {
                        score = softcap * (score / softcap).tanh();
                    }
                    if let Some(cap) = capture.as_mut()
                        && cap.stage == QkCaptureStage::PostSoftcap
                    {
                        cap.scores[position] = score;
                    }
                    score += bias.at(batch, head, query, key);
                    if cfg.causal && key > cfg.past_seq.saturating_add(query) {
                        score = cfg.causal_fill;
                    }
                    scores[row * span + key - lo] = score;
                }
            }
        }
        for row in 0..count {
            let score_row = &mut scores[row * span..(row + 1) * span];
            let head = first_head + (first + row) / t.q_seq;
            let query = (first + row) % t.q_seq;
            let position = ((batch * t.num_heads + head) * t.q_seq + query) * kv_seq + lo;
            if let Some(cap) = capture.as_mut()
                && cap.stage == QkCaptureStage::PreSoftmax
            {
                cap.scores[position..position + span].copy_from_slice(score_row);
            }
            softmax_in_place(score_row, SoftmaxExp::F32);
            if let Some(cap) = capture.as_mut()
                && cap.stage == QkCaptureStage::PostSoftmax
            {
                cap.scores[position..position + span].copy_from_slice(score_row);
            }
        }
        for tile in (lo..hi).step_by(value_tile) {
            let width = value_tile.min(hi - tile);
            let values = &mut values[..width * v_head_size];
            for token in 0..width {
                t.v.read_row(
                    batch,
                    kv_head,
                    tile + token,
                    &mut values[token * v_head_size..(token + 1) * v_head_size],
                );
            }
            round_compute(values, t.compute_precision);
            for row in 0..count {
                let base = (first + row - range.start) * v_head_size;
                let out = &mut output[base..base + v_head_size];
                for token in 0..width {
                    let probability = scores[row * span + tile + token - lo];
                    let value = &values[token * v_head_size..(token + 1) * v_head_size];
                    if scalar {
                        for (out, &value) in out.iter_mut().zip(value) {
                            *out += probability * value;
                        }
                    } else if probability != 0. {
                        axpy_f32(out, probability, value);
                    }
                }
            }

            #[cfg(test)]
            mod tests {
                use super::super::{NoMask, SdpaTensors, sdpa_f32};
                use super::*;
                use crate::dtype::to_dense_f32_widen;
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
                    #[cfg(any(
                        target_arch = "aarch64",
                        target_arch = "x86",
                        target_arch = "x86_64"
                    ))]
                    {
                        let bound = crate::task_runtime::range_scratch_slots(32, 2);
                        assert_eq!(plan.partitions.count, bound);
                        assert!(plan.partitions.count <= 16);
                        assert!(plan.query_tile >= 2, "MQA tasks must retain KV tile reuse");
                    }
                    #[cfg(not(any(
                        target_arch = "aarch64",
                        target_arch = "x86",
                        target_arch = "x86_64"
                    )))]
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
                fn mqa_noncapture_partitions_match_independent_scalar_attention_and_refresh_loans()
                {
                    for (batch, heads, kv_heads, seq, kv_seq) in
                        [(1, 12, 1, 3, 2049), (2, 6, 2, 7, 67)]
                    {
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
                                        KvComputePrecision::Float16 => {
                                            half::f16::from_f32(x).to_f32()
                                        }
                                        KvComputePrecision::BFloat16 => {
                                            half::bf16::from_f32(x).to_f32()
                                        }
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
            }
        }
    }
}
