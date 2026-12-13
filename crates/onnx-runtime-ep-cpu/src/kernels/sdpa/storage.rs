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
    capture: Option<&mut QkCapture<'_>>,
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
    #[cfg(target_arch = "x86_64")]
    if capture.is_none()
        && t.k.is_f16()
        && t.v.is_f16()
        && matches!(
            t.compute_precision,
            KvComputePrecision::Storage | KvComputePrecision::Float32
        )
        && crate::dtype::f16c::available()
        && std::arch::is_x86_feature_detected!("fma")
    {
        // Validate workspace geometry without zero-filling unused K/V staging tiles.
        plan.workspace.validate_binding(workspace)?;
        if plan.partitions.count == 0 {
            return Ok(());
        }
        // Resident decode_spmd workers wake in ~1us (vs Rayon's ~50us) and the
        // direct F16 path needs no workspace scratch slots, so parallelize across
        // KV-head groups earlier when `decode_spmd` is active, and cap task count
        // to the active worker width to avoid over-sharding prefill.
        let direct_partitions = if let Some(spmd) = crate::decode_spmd::pools() {
            let max_workers = spmd.worker_cpus().len().max(1);
            if plan.partitions.count == 1 {
                let k_shape = t.k.shape();
                let v_dim = t.v.shape()[3];
                let work = k_shape[2].saturating_mul(k_shape[3].saturating_add(v_dim));
                if plan.partitions.rows >= 4
                    && plan.partitions.rows.saturating_mul(work) >= 256 * 1024
                {
                    let group = (t.num_heads / k_shape[1]).max(1);
                    let tasks = (plan.partitions.rows / group).max(1).min(max_workers);
                    Partitions::new(plan.partitions.rows, tasks)
                } else {
                    plan.partitions
                }
            } else {
                Partitions::new(plan.partitions.rows, plan.partitions.count.min(max_workers))
            }
        } else {
            plan.partitions
        };
        if direct_partitions.count == 1 {
            // SAFETY: runtime detected avx2 + fma + f16c.
            unsafe {
                run_range_f16_direct(t, cfg, bias, 0..direct_partitions.rows, y, bounds);
            }
            return Ok(());
        }
        let base = y.as_mut_ptr() as usize;
        let body = |task: usize| {
            let range = direct_partitions.range(task);
            let width = t.v.shape()[3];
            // SAFETY: partitions cover strictly disjoint output rows.
            unsafe {
                let output = std::slice::from_raw_parts_mut(
                    (base as *mut f32).add(range.start * width),
                    range.len() * width,
                );
                run_range_f16_direct(t, cfg, bias, range, output, bounds);
            }
        };
        if let Some(spmd) = crate::decode_spmd::pools() {
            spmd.dispatch_index_tasks(direct_partitions.count, &body);
        } else if crate::kernels::matmul_nbits::decode_pool_active() {
            crate::kernels::matmul_nbits::decode_parallel_index_tasks(
                direct_partitions.count,
                body,
            );
        } else {
            crate::task_runtime::for_each_range(direct_partitions.count, 1, |start, end| {
                for task in start..end {
                    body(task);
                }
            });
        }
        return Ok(());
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
                    capture,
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
            if let Some(spmd) = crate::decode_spmd::pools() {
                spmd.dispatch_index_tasks(plan.partitions.count, &body);
            } else if crate::kernels::matmul_nbits::decode_pool_active() {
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
            if operand_scale != 1.0 {
                for value in keys.iter_mut() {
                    *value *= operand_scale;
                }
            }
            for row in 0..count {
                let head = first_head + (first + row) / t.q_seq;
                let query = (first + row) % t.q_seq;
                let q = &queries[row * head_size..(row + 1) * head_size];
                let (r_lo, r_hi) = if bounds.is_empty() || scalar {
                    (0, kv_seq)
                } else {
                    bounds[batch * t.q_seq + query]
                };
                for token in 0..width {
                    let key = tile + token;
                    if key < r_lo || key >= r_hi {
                        scores[row * span + key - lo] = f32::NEG_INFINITY;
                        continue;
                    }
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
                    if !bias.is_identity() {
                        score += bias.at(batch, head, query, key);
                    }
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
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_scaled(q: &[f32], k_f16: &[u16], k_scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let v_scale = _mm256_set1_ps(k_scale);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let k0 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                v_scale,
            );
            let k1 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 8).cast())),
                v_scale,
            );
            let k2 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 16).cast())),
                v_scale,
            );
            let k3 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 24).cast())),
                v_scale,
            );
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j)), k0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j + 8)), k1, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j + 16)), k2, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j + 24)), k3, acc3);
            j += 32;
        }
        while j + 8 <= n {
            let kv = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                v_scale,
            );
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j)), kv, acc0);
            j += 8;
        }
        let sum256 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let lo = _mm256_castps256_ps128(sum256);
        let hi = _mm256_extractf128_ps::<1>(sum256);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        let mut total = _mm_cvtss_f32(s);
        while j < n {
            let kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *k_f16.get_unchecked(j),
            )))) * k_scale;
            total += *q.get_unchecked(j) * kv;
            j += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f32_f16(out: &mut [f32], prob: f32, v_f16: &[u16]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vp = _mm256_set1_ps(prob);
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 8).cast()));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 16).cast()));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 24).cast()));
            let o0 = _mm256_fmadd_ps(vp, v0, _mm256_loadu_ps(out.as_ptr().add(j)));
            let o1 = _mm256_fmadd_ps(vp, v1, _mm256_loadu_ps(out.as_ptr().add(j + 8)));
            let o2 = _mm256_fmadd_ps(vp, v2, _mm256_loadu_ps(out.as_ptr().add(j + 16)));
            let o3 = _mm256_fmadd_ps(vp, v3, _mm256_loadu_ps(out.as_ptr().add(j + 24)));
            _mm256_storeu_ps(out.as_mut_ptr().add(j), o0);
            _mm256_storeu_ps(out.as_mut_ptr().add(j + 8), o1);
            _mm256_storeu_ps(out.as_mut_ptr().add(j + 16), o2);
            _mm256_storeu_ps(out.as_mut_ptr().add(j + 24), o3);
            j += 32;
        }
        while j + 8 <= n {
            let vv = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            let ov = _mm256_fmadd_ps(vp, vv, _mm256_loadu_ps(out.as_ptr().add(j)));
            _mm256_storeu_ps(out.as_mut_ptr().add(j), ov);
            j += 8;
        }
        while j < n {
            let vv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *v_f16.get_unchecked(j),
            ))));
            *out.get_unchecked_mut(j) += prob * vv;
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
    _mm_cvtss_f32(s)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_f32_f16_scaled(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    k_f16: &[u16],
    k_scale: f32,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = k_f16.len();
    let vs = _mm256_set1_ps(k_scale);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 16 <= n {
            let k0 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            let k1 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 8).cast())),
                vs,
            );
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(j + 8)), k1, b0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(j + 8)), k1, b1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(j + 8)), k1, b2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(j + 8)), k1, b3);
            j += 16;
        }
        while j + 8 <= n {
            let k0 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            j += 8;
        }
        let mut out = [
            hsum256_ps(_mm256_add_ps(a0, b0)),
            hsum256_ps(_mm256_add_ps(a1, b1)),
            hsum256_ps(_mm256_add_ps(a2, b2)),
            hsum256_ps(_mm256_add_ps(a3, b3)),
        ];
        while j < n {
            let kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *k_f16.get_unchecked(j),
            )))) * k_scale;
            out[0] += *q0.get_unchecked(j) * kv;
            out[1] += *q1.get_unchecked(j) * kv;
            out[2] += *q2.get_unchecked(j) * kv;
            out[3] += *q3.get_unchecked(j) * kv;
            j += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy4_f32_f16(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    p: [f32; 4],
    v_f16: &[u16],
) {
    use std::arch::x86_64::*;
    let n = v_f16.len();
    let p0 = _mm256_set1_ps(p[0]);
    let p1 = _mm256_set1_ps(p[1]);
    let p2 = _mm256_set1_ps(p[2]);
    let p3 = _mm256_set1_ps(p[3]);
    let mut j = 0usize;
    unsafe {
        while j + 16 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 8).cast()));
            _mm256_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p0, v0, _mm256_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o0.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p0, v1, _mm256_loadu_ps(o0.as_ptr().add(j + 8))),
            );
            _mm256_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p1, v0, _mm256_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o1.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p1, v1, _mm256_loadu_ps(o1.as_ptr().add(j + 8))),
            );
            _mm256_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p2, v0, _mm256_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o2.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p2, v1, _mm256_loadu_ps(o2.as_ptr().add(j + 8))),
            );
            _mm256_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p3, v0, _mm256_loadu_ps(o3.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o3.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p3, v1, _mm256_loadu_ps(o3.as_ptr().add(j + 8))),
            );
            j += 16;
        }
        while j + 8 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            _mm256_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p0, v0, _mm256_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p1, v0, _mm256_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p2, v0, _mm256_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p3, v0, _mm256_loadu_ps(o3.as_ptr().add(j))),
            );
            j += 8;
        }
        while j < n {
            let vv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *v_f16.get_unchecked(j),
            ))));
            *o0.get_unchecked_mut(j) += p[0] * vv;
            *o1.get_unchecked_mut(j) += p[1] * vv;
            *o2.get_unchecked_mut(j) += p[2] * vv;
            *o3.get_unchecked_mut(j) += p[3] * vv;
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn run_range_f16_direct(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    range: std::ops::Range<usize>,
    output: &mut [f32],
    bounds: &[(usize, usize)],
) {
    let [_, kv_heads, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let group_rows = group * t.q_seq;
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.0f32),
        ScaleMode::SplitSqrt(scale) => (1.0f32, scale.sqrt()),
    };
    let has_bias = !bias.is_identity();
    let has_softcap = cfg.softcap.is_some();
    let simple_score = !has_bias && !has_softcap && !cfg.causal && post_scale == 1.0;
    output.fill(0.0);

    let mut q_stack = [0.0f32; 4 * 256];
    let mut q_heap = Vec::new();
    let q_scaled: &mut [f32] = if 4 * head_size <= q_stack.len() {
        &mut q_stack[..4 * head_size]
    } else {
        q_heap.resize(4 * head_size, 0.0);
        &mut q_heap
    };
    let mut scores = Vec::with_capacity(4 * kv_seq);

    // Process each contiguous `(batch, kv_head)` group segment with zero K/V
    // staging allocations, pairing 4 query rows per F16C K/V row load when
    // `seg_len >= 4` (both prefill and GQA decode).
    let mut seg_start = range.start;
    while seg_start < range.end {
        let index = seg_start / group_rows;
        let seg_end = range.end.min((index + 1) * group_rows);
        let batch = index / kv_heads;
        let kv_head = index % kv_heads;

        let mut r = seg_start;
        while r + 4 <= seg_end {
            let mut r_bounds = [(0usize, 0usize); 4];
            let mut r_heads = [0usize; 4];
            let mut r_queries = [0usize; 4];
            let mut b_lo = kv_seq;
            let mut b_hi = 0usize;
            for i in 0..4 {
                let in_group = (r + i) % group_rows;
                let head = kv_head * group + in_group / t.q_seq;
                let query = in_group % t.q_seq;
                r_heads[i] = head;
                r_queries[i] = query;
                let (lo, hi) = if bounds.is_empty() {
                    (0, kv_seq)
                } else {
                    bounds[batch * t.q_seq + query]
                };
                r_bounds[i] = (lo, hi);
                if lo < hi {
                    b_lo = b_lo.min(lo);
                    b_hi = b_hi.max(hi);
                }
                let q_off = ((batch * t.num_heads + head) * t.q_seq + query) * head_size;
                let dst = &mut q_scaled[i * head_size..(i + 1) * head_size];
                for col in 0..head_size {
                    dst[col] = t.q[q_off + col] * operand_scale;
                }
            }
            let b_span = b_hi.saturating_sub(b_lo);
            if b_span == 0 {
                r += 4;
                continue;
            }
            scores.resize(4 * b_span, 0.0);
            let q0 = &q_scaled[0..head_size];
            let q1 = &q_scaled[head_size..2 * head_size];
            let q2 = &q_scaled[2 * head_size..3 * head_size];
            let q3 = &q_scaled[3 * head_size..4 * head_size];
            let (s0, rest) = scores.split_at_mut(b_span);
            let (s1, rest) = rest.split_at_mut(b_span);
            let (s2, s3) = rest.split_at_mut(b_span);
            if simple_score {
                for key in b_lo..b_hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let dots = unsafe { dot4_f32_f16_scaled(q0, q1, q2, q3, k_f16, operand_scale) };
                    let idx = key - b_lo;
                    s0[idx] = dots[0];
                    s1[idx] = dots[1];
                    s2[idx] = dots[2];
                    s3[idx] = dots[3];
                }
            } else {
                for key in b_lo..b_hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let dots = unsafe { dot4_f32_f16_scaled(q0, q1, q2, q3, k_f16, operand_scale) };
                    let idx = key - b_lo;
                    let rows_s = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
                    for i in 0..4 {
                        let mut score = dots[i] * post_scale;
                        if let Some(softcap) = cfg.softcap {
                            score = softcap * (score / softcap).tanh();
                        }
                        if has_bias {
                            score += bias.at(batch, r_heads[i], r_queries[i], key);
                        }
                        if cfg.causal && key > cfg.past_seq.saturating_add(r_queries[i]) {
                            score = cfg.causal_fill;
                        }
                        rows_s[i][idx] = score;
                    }
                }
            }
            let score_rows = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
            for i in 0..4 {
                let (lo, hi) = r_bounds[i];
                if lo < hi {
                    softmax_in_place(&mut score_rows[i][lo - b_lo..hi - b_lo], SoftmaxExp::F32);
                    if b_lo < lo {
                        score_rows[i][0..lo - b_lo].fill(0.0);
                    }
                    if hi < b_hi {
                        score_rows[i][hi - b_lo..b_span].fill(0.0);
                    }
                } else {
                    score_rows[i][..b_span].fill(0.0);
                }
            }
            let out_off = (r - range.start) * v_head_size;
            let (o0, rest) = output[out_off..out_off + 4 * v_head_size].split_at_mut(v_head_size);
            let (o1, rest) = rest.split_at_mut(v_head_size);
            let (o2, o3) = rest.split_at_mut(v_head_size);
            for key in b_lo..b_hi {
                let idx = key - b_lo;
                let p = [s0[idx], s1[idx], s2[idx], s3[idx]];
                if p[0] != 0.0 && p[1] != 0.0 && p[2] != 0.0 && p[3] != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    unsafe { axpy4_f32_f16(o0, o1, o2, o3, p, v_f16) };
                } else if p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0 || p[3] != 0.0 {
                    // Never evaluate `0.0 * V` for a masked row so non-finite V values
                    // visible only to other queries cannot poison masked rows with NaN.
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    if p[0] != 0.0 {
                        unsafe { axpy_f32_f16(o0, p[0], v_f16) };
                    }
                    if p[1] != 0.0 {
                        unsafe { axpy_f32_f16(o1, p[1], v_f16) };
                    }
                    if p[2] != 0.0 {
                        unsafe { axpy_f32_f16(o2, p[2], v_f16) };
                    }
                    if p[3] != 0.0 {
                        unsafe { axpy_f32_f16(o3, p[3], v_f16) };
                    }
                }
            }
            r += 4;
        }

        for r in r..seg_end {
            let in_group = r % group_rows;
            let head = kv_head * group + in_group / t.q_seq;
            let query = in_group % t.q_seq;
            let (lo, hi) = if bounds.is_empty() {
                (0, kv_seq)
            } else {
                bounds[batch * t.q_seq + query]
            };
            let span = hi.saturating_sub(lo);
            if span == 0 {
                continue;
            }
            let q_off = ((batch * t.num_heads + head) * t.q_seq + query) * head_size;
            for col in 0..head_size {
                q_scaled[col] = t.q[q_off + col] * operand_scale;
            }
            let q_row = &q_scaled[..head_size];
            scores.resize(span, 0.0);
            if simple_score {
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    scores[key - lo] = unsafe { dot_f32_f16_scaled(q_row, k_f16, operand_scale) };
                }
            } else {
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let mut score =
                        unsafe { dot_f32_f16_scaled(q_row, k_f16, operand_scale) } * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        score = softcap * (score / softcap).tanh();
                    }
                    if has_bias {
                        score += bias.at(batch, head, query, key);
                    }
                    if cfg.causal && key > cfg.past_seq.saturating_add(query) {
                        score = cfg.causal_fill;
                    }
                    scores[key - lo] = score;
                }
            }
            softmax_in_place(&mut scores[..span], SoftmaxExp::F32);
            let out_off = (r - range.start) * v_head_size;
            let out_row = &mut output[out_off..out_off + v_head_size];
            for key in lo..hi {
                let prob = scores[key - lo];
                if prob != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    unsafe { axpy_f32_f16(out_row, prob, v_f16) };
                }
            }
        }
        seg_start = seg_end;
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
}
