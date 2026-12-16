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
    /// When `true`, `q` is laid out as rank-3 BSHD `[batch, q_seq, num_heads, head_size]`
    /// instead of rank-4 BHSD `[batch, num_heads, q_seq, head_size]`.
    pub q_bshd: bool,
    /// When `true`, output `y` is laid out as rank-3 BSHD
    /// `[batch, q_seq, num_heads, v_head_size]` instead of BHSD.
    pub y_bshd: bool,
    pub num_heads: usize,
    pub q_seq: usize,
    pub k: &'a Cache<'a>,
    pub v: &'a Cache<'a>,
    /// Extra compute-only rounding; never changes the retained cache tensors.
    pub compute_precision: KvComputePrecision,
}

#[cfg(target_arch = "x86_64")]
impl StorageTensors<'_> {
    #[inline]
    pub(crate) fn q_row_offset(
        &self,
        batch: usize,
        head: usize,
        query: usize,
        head_size: usize,
    ) -> usize {
        if self.q_bshd {
            ((batch * self.q_seq + query) * self.num_heads + head) * head_size
        } else {
            ((batch * self.num_heads + head) * self.q_seq + query) * head_size
        }
    }

    #[inline]
    pub(crate) fn y_row_offset(
        &self,
        batch: usize,
        head: usize,
        query: usize,
        v_head_size: usize,
    ) -> usize {
        if self.y_bshd {
            ((batch * self.q_seq + query) * self.num_heads + head) * v_head_size
        } else {
            ((batch * self.num_heads + head) * self.q_seq + query) * v_head_size
        }
    }
}

pub(crate) fn can_use_f16_direct_bshd_avx512(
    k: &Cache<'_>,
    v: &Cache<'_>,
    compute_precision: KvComputePrecision,
    capture: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !capture
            && k.is_f16()
            && v.is_f16()
            && matches!(
                compute_precision,
                KvComputePrecision::Storage | KvComputePrecision::Float32
            )
            && crate::dtype::f16c::available()
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (k, v, compute_precision, capture);
        false
    }
}

/// Single authoritative predicate deciding whether `sdpa_storage` will route
/// to the AVX-512 GQA-grouped outer-product F16 prefill kernel, which natively
/// accepts rank-3 BSHD `Q` and writes rank-3 BSHD `Y` directly without
/// intermediate BHSD transposes.
pub(crate) fn can_use_f16_gqa_outer_avx512(
    q_seq: usize,
    num_heads: usize,
    k: &Cache<'_>,
    v: &Cache<'_>,
    compute_precision: KvComputePrecision,
    capture: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if capture
            || !k.is_f16()
            || !v.is_f16()
            || !matches!(
                compute_precision,
                KvComputePrecision::Storage | KvComputePrecision::Float32
            )
            || !crate::dtype::f16c::available()
            || !std::arch::is_x86_feature_detected!("fma")
            || !std::arch::is_x86_feature_detected!("avx512f")
        {
            return false;
        }
        let [batch_size, kv_heads, kv_seq, head_size] = k.shape();
        let v_head_size = v.shape()[3];
        if batch_size == 0 || kv_heads == 0 || !num_heads.is_multiple_of(kv_heads) {
            return false;
        }
        let group = num_heads / kv_heads;
        q_seq >= 8
            && (2..=8).contains(&group)
            && head_size == 128
            && v_head_size == 128
            && kv_seq >= 32
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (q_seq, num_heads, k, v, compute_precision, capture);
        false
    }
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_storage_uninit(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    y: &mut [std::mem::MaybeUninit<f32>],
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
    let output_len = extent("output", plan.partitions.rows, t.v.shape()[3])?;
    if y.len() != output_len {
        return Err(EpError::KernelFailed(format!(
            "StorageAttention: output has {} values, expected {output_len}; bind the prepared query/value geometry",
            y.len()
        )));
    }
    // Validate the workspace binding before touching a single byte of `y`, so
    // missing/short/misaligned workspaces never mutate caller outputs.
    plan.workspace.validate_binding(workspace)?;
    // SAFETY: `y` is validated to hold `output_len` writable `f32` slots;
    // zero-initializing before forming `&mut [f32]` stays sound on
    // uninitialized `HostAllocator` outputs.
    let y_init = unsafe {
        let ptr = y.as_mut_ptr().cast::<f32>();
        if output_len != 0 {
            std::ptr::write_bytes(ptr, 0, output_len);
        }
        std::slice::from_raw_parts_mut(ptr, output_len)
    };
    execute_plan(
        &plan,
        t,
        cfg,
        bias,
        y_init,
        capture.as_mut(),
        bounds,
        workspace,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn dispatch_parallel_tasks<F>(count: usize, body: F)
where
    F: Fn(usize) + Sync + Send,
{
    if count <= 1 {
        for task in 0..count {
            body(task);
        }
        return;
    }
    if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
        use rayon::prelude::*;
        (0..count).into_par_iter().for_each(body);
    } else {
        crate::task_runtime::for_each_range(count, 1, |start, end| {
            for task in start..end {
                body(task);
            }
        });
    }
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
        && t.q_seq == 1
        && t.k.is_f32()
        && t.v.is_f32()
        && matches!(
            t.compute_precision,
            KvComputePrecision::Storage | KvComputePrecision::Float32
        )
        && bias.is_identity()
        && cfg.softcap.is_none()
        && !cfg.causal
        && matches!(cfg.scale, ScaleMode::SplitSqrt(_))
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        let [batch_size, kv_heads, kv_seq, head_size] = t.k.shape();
        let v_head_size = t.v.shape()[3];
        let group = t.num_heads / kv_heads;
        let total_kv_heads = batch_size * kv_heads;
        if (1..=8).contains(&group)
            && head_size == v_head_size
            && head_size > 0
            && head_size <= 256
            && head_size.is_multiple_of(16)
            && total_kv_heads > 0
            && t.k.f32_head_slices(0, 0).is_some()
            && t.v.f32_head_slices(0, 0).is_some()
        {
            plan.workspace.validate_binding(workspace)?;
            if plan.partitions.count == 0 {
                return Ok(());
            }
            let ScaleMode::SplitSqrt(scale) = cfg.scale else {
                unreachable!()
            };
            let operand_scale = scale.sqrt();
            let max_workers = crate::kernels::decoded_projection::active_projection_pool_width();
            let total_work = batch_size
                .saturating_mul(t.num_heads)
                .saturating_mul(kv_seq)
                .saturating_mul(head_size.saturating_mul(2));
            let run_kv_head = |idx: usize, out_ptr: *mut f32| {
                let b = idx / kv_heads;
                let kh = idx % kv_heads;
                let (lo, hi) = if bounds.is_empty() {
                    (0, kv_seq)
                } else {
                    bounds[b]
                };
                // SAFETY: runtime detected avx512f + fma; each `(b, kh)` owns
                // disjoint output rows `kh * group..(kh + 1) * group`.
                unsafe {
                    run_gqa_decode_f32_avx512(t, b, kh, group, lo, hi, operand_scale, out_ptr);
                }
            };
            if max_workers <= 1 || total_kv_heads == 1 || total_work < 32 * 1024 {
                let out_ptr = y.as_mut_ptr();
                for idx in 0..total_kv_heads {
                    run_kv_head(idx, out_ptr);
                }
            } else {
                let base = y.as_mut_ptr() as usize;
                dispatch_parallel_tasks(total_kv_heads, |idx| {
                    run_kv_head(idx, base as *mut f32);
                });
            }
            return Ok(());
        }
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
        let use_avx512 = std::arch::is_x86_feature_detected!("avx512f");
        let max_workers = crate::kernels::decoded_projection::active_projection_pool_width();
        // Flash-Decoding (Split-KV): during long-context GQA decode (`q_seq == 1`,
        // `kv_seq >= 512`), splitting across `kv_seq` while keeping all `group`
        // query heads together inside each task reads every KV cache byte from
        // DRAM exactly once while utilizing all worker cores on one shared pool.
        if use_avx512
            && t.q_seq == 1
            && t.k.shape()[2] >= 512
            && t.k.shape()[3] <= 256
            && t.v.shape()[3] <= 256
        {
            let [batch_size, kv_heads, kv_seq, _] = t.k.shape();
            let total_kv_heads = batch_size * kv_heads;
            let group = t.num_heads / kv_heads;
            if group >= 2 && total_kv_heads > 0 && max_workers > total_kv_heads {
                let splits = (max_workers / total_kv_heads).min(kv_seq / 256).clamp(1, 8);
                if splits >= 2 {
                    // SAFETY: runtime detected avx512f + avx2 + fma + f16c.
                    unsafe {
                        run_f16_decode_split_kv_avx512(t, cfg, bias, y, bounds, splits);
                    }
                    return Ok(());
                }
            }
        }
        // Single-pass GQA F16 decode (`q_seq == 1`, `D = 64 | 128`, `group 2..=8`):
        // keep all `group` query heads sharing one KV head together so each F16 K/V
        // row is widened once (never split across threads into 2-row tail loops).
        if use_avx512
            && t.q_seq == 1
            && bias.is_identity()
            && cfg.softcap.is_none()
            && !cfg.causal
            && matches!(cfg.scale, ScaleMode::SplitSqrt(_))
        {
            let [batch_size, kv_heads, kv_seq, head_size] = t.k.shape();
            let v_head_size = t.v.shape()[3];
            let group = t.num_heads / kv_heads;
            let total_kv_heads = batch_size * kv_heads;
            if (2..=8).contains(&group)
                && head_size == v_head_size
                && (head_size == 64 || head_size == 128)
                && total_kv_heads > 0
                && t.k.f16_head_slices(0, 0).is_some()
                && t.v.f16_head_slices(0, 0).is_some()
            {
                let ScaleMode::SplitSqrt(scale) = cfg.scale else {
                    unreachable!()
                };
                let operand_scale = scale.sqrt();
                let total_work = batch_size
                    .saturating_mul(t.num_heads)
                    .saturating_mul(kv_seq)
                    .saturating_mul(head_size.saturating_mul(2));
                let run_kv_head = |idx: usize, out_ptr: *mut f32| {
                    let b = idx / kv_heads;
                    let kh = idx % kv_heads;
                    let (lo, hi) = if bounds.is_empty() {
                        (0, kv_seq)
                    } else {
                        bounds[b]
                    };
                    // SAFETY: runtime detected avx512f + avx2 + fma + f16c; each
                    // `(b, kh)` owns disjoint output rows `kh * group..(kh + 1) * group`.
                    unsafe {
                        run_gqa_decode_f16_avx512(t, b, kh, group, lo, hi, operand_scale, out_ptr);
                    }
                };
                if total_kv_heads == 1 || max_workers <= 1 || total_work < 512 * 1024 {
                    let ptr = y.as_mut_ptr();
                    for idx in 0..total_kv_heads {
                        run_kv_head(idx, ptr);
                    }
                } else {
                    let base = y.as_mut_ptr() as usize;
                    dispatch_parallel_tasks(total_kv_heads, |idx| {
                        run_kv_head(idx, base as *mut f32);
                    });
                }
                return Ok(());
            }
        }
        // GQA-grouped outer-product FlashAttention-2 prefill: pairs all `group`
        // query heads (e.g. 4 on LFM3) across 8 consecutive queries (32 queries
        // sharing the exact same causal `(b_lo, b_hi)` key range) so each F16->F32
        // K/V widening and transpose is reused across all 32 queries, dynamically
        // load-balanced across `task_runtime` workers.
        if can_use_f16_gqa_outer_avx512(t.q_seq, t.num_heads, t.k, t.v, t.compute_precision, false)
        {
            // SAFETY: `can_use_f16_gqa_outer_avx512` verified avx512f + avx2 + fma + f16c,
            // and `plan.workspace.validate_binding(workspace)` verified alignment and ownership.
            unsafe {
                run_f16_gqa_prefill_outer_avx512(t, cfg, bias, y, bounds, max_workers, workspace);
            }
            return Ok(());
        }
        if !use_avx512 && t.q_seq > 1 && (t.q_bshd || t.y_bshd) {
            return Err(EpError::KernelFailed(
                "StorageAttention: BSHD rank-3 direct layout with q_seq > 1 requires AVX-512; transpose to BHSD before calling sdpa_storage".into(),
            ));
        }
        let direct_partitions = if plan.partitions.count == 1 {
            let k_shape = t.k.shape();
            let v_dim = t.v.shape()[3];
            let work = k_shape[2].saturating_mul(k_shape[3].saturating_add(v_dim));
            if max_workers > 1
                && plan.partitions.rows >= 4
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
        };
        if direct_partitions.count == 1 {
            // SAFETY: runtime detected avx2 + fma + f16c (and avx512f when `use_avx512`).
            unsafe {
                if use_avx512 {
                    run_range_f16_direct_avx512(
                        t,
                        cfg,
                        bias,
                        0..direct_partitions.rows,
                        y.as_mut_ptr(),
                        bounds,
                    );
                } else {
                    run_range_f16_direct(t, cfg, bias, 0..direct_partitions.rows, y, bounds);
                }
            }
            return Ok(());
        }
        let base = y.as_mut_ptr() as usize;
        dispatch_parallel_tasks(direct_partitions.count, |task| {
            let range = direct_partitions.range(task);
            let width = t.v.shape()[3];
            // SAFETY: partitions cover strictly disjoint `(batch, head, query)` output rows
            // in both BHSD and BSHD layouts.
            unsafe {
                if use_avx512 {
                    run_range_f16_direct_avx512(t, cfg, bias, range, base as *mut f32, bounds);
                } else {
                    let output = std::slice::from_raw_parts_mut(
                        (base as *mut f32).add(range.start * width),
                        range.len() * width,
                    );
                    run_range_f16_direct(t, cfg, bias, range, output, bounds);
                }
            }
        });
        return Ok(());
    }
    if t.q_seq > 1 && (t.q_bshd || t.y_bshd) {
        return Err(EpError::KernelFailed(
            "StorageAttention: BSHD rank-3 direct layout with q_seq > 1 requires the AVX-512 GQA outer-product path; transpose to BHSD before calling sdpa_storage".into(),
        ));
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
            if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                use rayon::prelude::*;
                (0..plan.partitions.count).into_par_iter().for_each(body);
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

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
unsafe fn dot_f32_f16_scaled_avx512(q: &[f32], k_f16: &[u16], k_scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let vs = _mm512_set1_ps(k_scale);
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j + 16).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(j)), k0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(j + 16)), k1, a1);
            j += 32;
        }
        while j + 16 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(j)), k0, a0);
            j += 16;
        }
        let mut total = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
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
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
unsafe fn axpy_f32_f16_avx512(out: &mut [f32], prob: f32, v_f16: &[u16]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vp = _mm512_set1_ps(prob);
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j + 16).cast()));
            let o0 = _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(out.as_ptr().add(j)));
            let o1 = _mm512_fmadd_ps(vp, v1, _mm512_loadu_ps(out.as_ptr().add(j + 16)));
            _mm512_storeu_ps(out.as_mut_ptr().add(j), o0);
            _mm512_storeu_ps(out.as_mut_ptr().add(j + 16), o1);
            j += 32;
        }
        while j + 16 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            let o0 = _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(out.as_ptr().add(j)));
            _mm512_storeu_ps(out.as_mut_ptr().add(j), o0);
            j += 16;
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
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
unsafe fn dot4_f32_f16_scaled_avx512(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    k_f16: &[u16],
    k_scale: f32,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = k_f16.len();
    let vs = _mm512_set1_ps(k_scale);
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut b0 = _mm512_setzero_ps();
    let mut b1 = _mm512_setzero_ps();
    let mut b2 = _mm512_setzero_ps();
    let mut b3 = _mm512_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j + 16).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            b0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.as_ptr().add(j + 16)), k1, b0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            b1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.as_ptr().add(j + 16)), k1, b1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            b2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.as_ptr().add(j + 16)), k1, b2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            b3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.as_ptr().add(j + 16)), k1, b3);
            j += 32;
        }
        while j + 16 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            j += 16;
        }
        let mut out = hsum4_512_to_f32x4(
            _mm512_add_ps(a0, b0),
            _mm512_add_ps(a1, b1),
            _mm512_add_ps(a2, b2),
            _mm512_add_ps(a3, b3),
        );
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
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
unsafe fn axpy4_f32_f16_avx512(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    p: [f32; 4],
    v_f16: &[u16],
) {
    use std::arch::x86_64::*;
    let n = v_f16.len();
    let p0 = _mm512_set1_ps(p[0]);
    let p1 = _mm512_set1_ps(p[1]);
    let p2 = _mm512_set1_ps(p[2]);
    let p3 = _mm512_set1_ps(p[3]);
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j + 16).cast()));
            _mm512_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p0, v0, _mm512_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o0.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p0, v1, _mm512_loadu_ps(o0.as_ptr().add(j + 16))),
            );
            _mm512_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p1, v0, _mm512_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o1.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p1, v1, _mm512_loadu_ps(o1.as_ptr().add(j + 16))),
            );
            _mm512_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p2, v0, _mm512_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o2.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p2, v1, _mm512_loadu_ps(o2.as_ptr().add(j + 16))),
            );
            _mm512_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p3, v0, _mm512_loadu_ps(o3.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o3.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p3, v1, _mm512_loadu_ps(o3.as_ptr().add(j + 16))),
            );
            j += 32;
        }
        while j + 16 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            _mm512_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p0, v0, _mm512_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p1, v0, _mm512_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p2, v0, _mm512_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p3, v0, _mm512_loadu_ps(o3.as_ptr().add(j))),
            );
            j += 16;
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

/// 16-wide AVX-512 `exp(x)` for non-positive inputs `x <= 0` (softmax inputs
/// `s - max`), returning `0.0` for `x <= -87.3365` (including `-inf`) and
/// matching `f32::exp` to ~1–2 ULP across `(-87.3365, 0.0]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn fast_exp_nonpos_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let min_x = _mm512_set1_ps(-87.336_54);
    let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, min_x);
    let xc = _mm512_max_ps(x, min_x);
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    // Round to nearest integer (`_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC = 0x08`).
    let z = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(xc, log2e));
    let ln2_hi = _mm512_set1_ps(0.693_359_4);
    let ln2_lo = _mm512_set1_ps(-2.121_944_4e-4);
    let r = _mm512_fnmadd_ps(z, ln2_lo, _mm512_fnmadd_ps(z, ln2_hi, xc));
    let r2 = _mm512_mul_ps(r, r);
    let p = _mm512_fmadd_ps(
        _mm512_set1_ps(1.987_569_1e-4),
        r,
        _mm512_set1_ps(1.398_199_9e-3),
    );
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333_452e-3));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.166_579_6e-2));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.666_666_6e-1));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    let y = _mm512_add_ps(_mm512_fmadd_ps(p, r2, r), _mm512_set1_ps(1.0));
    let n = _mm512_cvtps_epi32(z);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
        n,
        _mm512_set1_epi32(127),
    )));
    _mm512_maskz_mul_ps(mask, y, pow2n)
}

/// Vectorized in-place `row[i] = exp(row[i] - max)` returning `sum(row)` for
/// finite `max` and all elements `<= max`, preserving exact representable
/// subnormal probabilities in `(-104.0, -87.33654]` via a rare-path refinement.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn exp_sub_max_sum_avx512(row: &mut [f32], max: f32) -> f32 {
    use std::arch::x86_64::*;
    let vmax = _mm512_set1_ps(max);
    let min_norm = _mm512_set1_ps(-87.336_54);
    let min_sub = _mm512_set1_ps(-104.0);
    let mut vsum = _mm512_setzero_ps();
    let n = row.len();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            let v = _mm512_loadu_ps(row.as_ptr().add(i));
            let dx = _mm512_sub_ps(v, vmax);
            let sub_mask = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(dx, min_norm)
                & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(dx, min_sub);
            if sub_mask == 0 {
                let e = fast_exp_nonpos_avx512(dx);
                _mm512_storeu_ps(row.as_mut_ptr().add(i), e);
                vsum = _mm512_add_ps(vsum, e);
            } else {
                let mut e_arr = [0.0f32; 16];
                _mm512_storeu_ps(e_arr.as_mut_ptr(), fast_exp_nonpos_avx512(dx));
                for (lane, slot) in e_arr.iter_mut().enumerate() {
                    if (sub_mask & (1u16 << lane)) != 0 {
                        *slot = (row[i + lane] - max).exp();
                    }
                }
                let e = _mm512_loadu_ps(e_arr.as_ptr());
                _mm512_storeu_ps(row.as_mut_ptr().add(i), e);
                vsum = _mm512_add_ps(vsum, e);
            }
            i += 16;
        }
    }
    let mut sum = _mm512_reduce_add_ps(vsum);
    while i < n {
        let e = (row[i] - max).exp();
        row[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

/// Horizontally sum four 16-lane `f32` ZMM vectors into `[f32; 4]` using
/// 1-uop `unpack`/`add` ops instead of four sequential `_mm512_reduce_add_ps`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn hsum4_512_to_f32x4(
    a0: std::arch::x86_64::__m512,
    a1: std::arch::x86_64::__m512,
    a2: std::arch::x86_64::__m512,
    a3: std::arch::x86_64::__m512,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let f0 = _mm256_add_ps(
        _mm512_castps512_ps256(a0),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a0))),
    );
    let f1 = _mm256_add_ps(
        _mm512_castps512_ps256(a1),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a1))),
    );
    let f2 = _mm256_add_ps(
        _mm512_castps512_ps256(a2),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a2))),
    );
    let f3 = _mm256_add_ps(
        _mm512_castps512_ps256(a3),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a3))),
    );
    let s01 = _mm256_add_ps(_mm256_unpacklo_ps(f0, f1), _mm256_unpackhi_ps(f0, f1));
    let s23 = _mm256_add_ps(_mm256_unpacklo_ps(f2, f3), _mm256_unpackhi_ps(f2, f3));
    let p0 = _mm256_castpd_ps(_mm256_unpacklo_pd(
        _mm256_castps_pd(s01),
        _mm256_castps_pd(s23),
    ));
    let p1 = _mm256_castpd_ps(_mm256_unpackhi_pd(
        _mm256_castps_pd(s01),
        _mm256_castps_pd(s23),
    ));
    let sum256 = _mm256_add_ps(p0, p1);
    let sum128 = _mm_add_ps(
        _mm256_castps256_ps128(sum256),
        _mm256_extractf128_ps::<1>(sum256),
    );
    let mut out = [0.0f32; 4];
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), sum128) };
    out
}

/// One Split-KV Flash-Decoding task: runs with `avx512f,avx2,fma,f16c` enabled
/// so per-key `dot4`/`axpy4`/`exp_sub_max_sum_avx512` inline completely with
/// zero `vzeroupper` transitions and zero per-task heap allocations up to
/// `sub_span <= 2048`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_f16_decode_split_kv_task_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    bounds: &[(usize, usize)],
    splits: usize,
    task: usize,
    task_buf: &mut [f32],
) {
    let [_, kv_heads, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let stride_head = v_head_size + 2;
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.0f32),
        ScaleMode::SplitSqrt(scale) => (1.0f32, scale.sqrt()),
    };
    let has_bias = !bias.is_identity();
    let has_softcap = cfg.softcap.is_some();
    let simple_score = !has_bias && !has_softcap && !cfg.causal && post_scale == 1.0;

    let kv_idx = task / splits;
    let split = task % splits;
    let batch = kv_idx / kv_heads;
    let kv_head = kv_idx % kv_heads;
    let (g_lo, g_hi) = if bounds.is_empty() {
        (0, kv_seq)
    } else {
        bounds[batch]
    };
    let span = g_hi.saturating_sub(g_lo);
    let lo = g_lo + split * span / splits;
    let hi = g_lo + (split + 1) * span / splits;
    let sub_span = hi.saturating_sub(lo);

    for g in 0..group {
        task_buf[g * stride_head] = f32::NEG_INFINITY;
        task_buf[g * stride_head + 1] = 0.0;
    }
    if sub_span == 0 {
        return;
    }

    let mut q_buf = [0.0f32; 4 * 256];
    let mut scores_heap = Vec::new();

    let mut g = 0usize;
    while g + 4 <= group {
        let heads = [
            kv_head * group + g,
            kv_head * group + g + 1,
            kv_head * group + g + 2,
            kv_head * group + g + 3,
        ];
        for i in 0..4 {
            let q_off = (batch * t.num_heads + heads[i]) * head_size;
            let dst = &mut q_buf[i * head_size..(i + 1) * head_size];
            for col in 0..head_size {
                dst[col] = t.q[q_off + col] * operand_scale;
            }
        }
        let q0 = &q_buf[0..head_size];
        let q1 = &q_buf[head_size..2 * head_size];
        let q2 = &q_buf[2 * head_size..3 * head_size];
        let q3 = &q_buf[3 * head_size..4 * head_size];

        // Tiled BK=64 register-resident online Flash-Decoding fast path for
        // `v_head_size == 128`: zero 32 KB stack zero-fill, zero per-key O
        // stores (all 4 heads × 64 cols = 16 ZMMs stay in registers across
        // each 64-key tile), with exact two-pass fallback on any non-finite V.
        if v_head_size == 128 {
            use std::arch::x86_64::*;
            const BK: usize = 64;
            let mut m_vec = [f32::NEG_INFINITY; 4];
            let mut l_vec = [0.0f32; 4];
            let mut o_acc = [[0.0f32; 128]; 4];
            let mut s_tile = [[0.0f32; BK]; 4];
            let mut fell_back = false;
            let mut k_start = lo;
            while k_start < hi {
                let tk = (hi - k_start).min(BK);
                if simple_score {
                    for ki in 0..tk {
                        let k_f16 =
                            t.k.f16_row(batch, kv_head, k_start + ki)
                                .expect("f16 K cache");
                        let dots = unsafe {
                            dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale)
                        };
                        s_tile[0][ki] = dots[0];
                        s_tile[1][ki] = dots[1];
                        s_tile[2][ki] = dots[2];
                        s_tile[3][ki] = dots[3];
                    }
                } else {
                    for ki in 0..tk {
                        let key = k_start + ki;
                        let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                        let dots = unsafe {
                            dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale)
                        };
                        for (i, row_s) in s_tile.iter_mut().enumerate() {
                            let mut score = dots[i] * post_scale;
                            if let Some(softcap) = cfg.softcap {
                                score = softcap * (score / softcap).tanh();
                            }
                            if has_bias {
                                score += bias.at(batch, heads[i], 0, key);
                            }
                            if cfg.causal && key > cfg.past_seq {
                                score = cfg.causal_fill;
                            }
                            row_s[ki] = score;
                        }
                    }
                }
                let mut any_nonzero = false;
                for i in 0..4 {
                    let row_s = &mut s_tile[i][..tk];
                    let mut tile_max = f32::NEG_INFINITY;
                    for &v in row_s.iter() {
                        if v.is_nan() {
                            tile_max = f32::NAN;
                            break;
                        }
                        if v > tile_max {
                            tile_max = v;
                        }
                    }
                    if tile_max == f32::NEG_INFINITY {
                        row_s.fill(0.0);
                        continue;
                    }
                    if !tile_max.is_finite() {
                        // Route non-finite scores (+Inf/NaN) through the exact
                        // two-pass fallback so score semantics stay identical
                        // whether or not another key in the tile has non-finite V.
                        fell_back = true;
                        break;
                    }
                    if m_vec[i].is_nan() {
                        row_s.fill(0.0);
                        continue;
                    }
                    let m_prev = m_vec[i];
                    let m_new = m_prev.max(tile_max);
                    if m_prev.is_finite() && m_new > m_prev {
                        let alpha = (m_prev - m_new).exp();
                        l_vec[i] *= alpha;
                        let va = _mm512_set1_ps(alpha);
                        for c in 0..8 {
                            unsafe {
                                let ptr = o_acc[i].as_mut_ptr().add(c * 16);
                                _mm512_storeu_ps(ptr, _mm512_mul_ps(_mm512_loadu_ps(ptr), va));
                            }
                        }
                    }
                    let tile_sum = unsafe { exp_sub_max_sum_avx512(row_s, m_new) };
                    m_vec[i] = m_new;
                    l_vec[i] += tile_sum;
                    if tile_sum != 0.0 {
                        any_nonzero = true;
                    }
                }
                if fell_back {
                    break;
                }
                if any_nonzero {
                    let mut bad = _mm512_setzero_ps();
                    for half in 0..2 {
                        let col_off = half * 64;
                        unsafe {
                            let mut r0 = [
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off + 48)),
                            ];
                            let mut r1 = [
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off + 48)),
                            ];
                            let mut r2 = [
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off + 48)),
                            ];
                            let mut r3 = [
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off + 48)),
                            ];
                            for ki in 0..tk {
                                let p0 = s_tile[0][ki];
                                let p1 = s_tile[1][ki];
                                let p2 = s_tile[2][ki];
                                let p3 = s_tile[3][ki];
                                if p0 == 0.0 && p1 == 0.0 && p2 == 0.0 && p3 == 0.0 {
                                    continue;
                                }
                                let vp0 = _mm512_set1_ps(p0);
                                let vp1 = _mm512_set1_ps(p1);
                                let vp2 = _mm512_set1_ps(p2);
                                let vp3 = _mm512_set1_ps(p3);
                                let v_f16 =
                                    t.v.f16_row(batch, kv_head, k_start + ki)
                                        .expect("f16 V cache");
                                let v_ptr = v_f16.as_ptr().add(col_off);
                                for c in 0..4 {
                                    let vv = _mm512_cvtph_ps(_mm256_loadu_si256(
                                        v_ptr.add(c * 16).cast(),
                                    ));
                                    bad = _mm512_add_ps(bad, _mm512_sub_ps(vv, vv));
                                    r0[c] = _mm512_fmadd_ps(vp0, vv, r0[c]);
                                    r1[c] = _mm512_fmadd_ps(vp1, vv, r1[c]);
                                    r2[c] = _mm512_fmadd_ps(vp2, vv, r2[c]);
                                    r3[c] = _mm512_fmadd_ps(vp3, vv, r3[c]);
                                }
                            }
                            for c in 0..4 {
                                _mm512_storeu_ps(
                                    o_acc[0].as_mut_ptr().add(col_off + c * 16),
                                    r0[c],
                                );
                                _mm512_storeu_ps(
                                    o_acc[1].as_mut_ptr().add(col_off + c * 16),
                                    r1[c],
                                );
                                _mm512_storeu_ps(
                                    o_acc[2].as_mut_ptr().add(col_off + c * 16),
                                    r2[c],
                                );
                                _mm512_storeu_ps(
                                    o_acc[3].as_mut_ptr().add(col_off + c * 16),
                                    r3[c],
                                );
                            }
                        }
                    }
                    if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(bad, bad) != 0 {
                        fell_back = true;
                        break;
                    }
                }
                k_start += tk;
            }
            if !fell_back {
                for i in 0..4 {
                    let dst = &mut task_buf[(g + i) * stride_head..(g + i + 1) * stride_head];
                    dst[0] = m_vec[i];
                    dst[1] = l_vec[i];
                    dst[2..2 + 128].copy_from_slice(&o_acc[i]);
                }
                g += 4;
                continue;
            }
            // Reset partial output buffer before running exact two-pass fallback.
            for i in 0..4 {
                let dst = &mut task_buf[(g + i) * stride_head..(g + i + 1) * stride_head];
                dst[0] = f32::NEG_INFINITY;
                dst[1] = 0.0;
                dst[2..2 + 128].fill(0.0);
            }
        }

        if scores_heap.len() < 4 * sub_span {
            scores_heap.resize(4 * sub_span, 0.0);
        }
        let scores = &mut scores_heap[..4 * sub_span];
        let (s0, rest) = scores.split_at_mut(sub_span);
        let (s1, rest) = rest.split_at_mut(sub_span);
        let (s2, s3) = rest.split_at_mut(sub_span);
        if simple_score {
            for key in lo..hi {
                let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                let dots =
                    unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
                let idx = key - lo;
                s0[idx] = dots[0];
                s1[idx] = dots[1];
                s2[idx] = dots[2];
                s3[idx] = dots[3];
            }
        } else {
            for key in lo..hi {
                let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                let dots =
                    unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
                let idx = key - lo;
                let rows_s = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
                for i in 0..4 {
                    let mut score = dots[i] * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        score = softcap * (score / softcap).tanh();
                    }
                    if has_bias {
                        score += bias.at(batch, heads[i], 0, key);
                    }
                    if cfg.causal && key > cfg.past_seq {
                        score = cfg.causal_fill;
                    }
                    rows_s[i][idx] = score;
                }
            }
        }
        let score_rows = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
        for i in 0..4 {
            let mut m = f32::NEG_INFINITY;
            for &v in score_rows[i].iter() {
                if v.is_nan() {
                    m = f32::NAN;
                    break;
                }
                if v > m {
                    m = v;
                }
            }
            let sum = if m.is_finite() {
                unsafe { exp_sub_max_sum_avx512(score_rows[i], m) }
            } else {
                score_rows[i].fill(0.0);
                0.0
            };
            task_buf[(g + i) * stride_head] = m;
            task_buf[(g + i) * stride_head + 1] = sum;
        }
        let (b0, rest) = task_buf[g * stride_head..].split_at_mut(stride_head);
        let (b1, rest) = rest.split_at_mut(stride_head);
        let (b2, b3) = rest.split_at_mut(stride_head);
        let o0 = &mut b0[2..2 + v_head_size];
        let o1 = &mut b1[2..2 + v_head_size];
        let o2 = &mut b2[2..2 + v_head_size];
        let o3 = &mut b3[2..2 + v_head_size];
        for key in lo..hi {
            let idx = key - lo;
            let p = [s0[idx], s1[idx], s2[idx], s3[idx]];
            if p[0] != 0.0 && p[1] != 0.0 && p[2] != 0.0 && p[3] != 0.0 {
                let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                unsafe { axpy4_f32_f16_avx512(o0, o1, o2, o3, p, v_f16) };
            } else if p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0 || p[3] != 0.0 {
                let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                if p[0] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o0, p[0], v_f16) };
                }
                if p[1] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o1, p[1], v_f16) };
                }
                if p[2] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o2, p[2], v_f16) };
                }
                if p[3] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o3, p[3], v_f16) };
                }
            }
        }
        g += 4;
    }
    while g < group {
        let head = kv_head * group + g;
        let q_off = (batch * t.num_heads + head) * head_size;
        for col in 0..head_size {
            q_buf[col] = t.q[q_off + col] * operand_scale;
        }
        let q_row = &q_buf[..head_size];
        if scores_heap.len() < sub_span {
            scores_heap.resize(sub_span, 0.0);
        }
        let s0 = &mut scores_heap[..sub_span];
        let mut m = f32::NEG_INFINITY;
        for key in lo..hi {
            let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
            let mut score =
                unsafe { dot_f32_f16_scaled_avx512(q_row, k_f16, operand_scale) } * post_scale;
            if let Some(softcap) = cfg.softcap {
                score = softcap * (score / softcap).tanh();
            }
            if has_bias {
                score += bias.at(batch, head, 0, key);
            }
            if cfg.causal && key > cfg.past_seq {
                score = cfg.causal_fill;
            }
            s0[key - lo] = score;
            if score.is_nan() {
                m = f32::NAN;
            } else if !m.is_nan() && score > m {
                m = score;
            }
        }
        let sum = if m.is_finite() {
            unsafe { exp_sub_max_sum_avx512(s0, m) }
        } else {
            s0.fill(0.0);
            0.0
        };
        let dst = &mut task_buf[g * stride_head..(g + 1) * stride_head];
        dst[0] = m;
        dst[1] = sum;
        let o = &mut dst[2..2 + v_head_size];
        for key in lo..hi {
            let p = s0[key - lo];
            if p != 0.0 {
                let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                unsafe { axpy_f32_f16_avx512(o, p, v_f16) };
            }
        }
        g += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
unsafe fn run_f16_decode_split_kv_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    output: &mut [f32],
    bounds: &[(usize, usize)],
    splits: usize,
) {
    let [batch_size, kv_heads, _, _] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let total_kv_heads = batch_size * kv_heads;
    let total_tasks = total_kv_heads * splits;

    // Per-task partial outputs: `group` heads × (`max`, `sum`, `out[v_head_size]`).
    let stride_head = v_head_size + 2;
    let stride_task = group * stride_head;
    let mut partials_stack = [0.0f32; 16 * 4 * 130];
    let mut partials_heap = Vec::new();
    let partials: &mut [f32] = if total_tasks * stride_task <= partials_stack.len() {
        &mut partials_stack[..total_tasks * stride_task]
    } else {
        partials_heap.resize(total_tasks * stride_task, 0.0);
        &mut partials_heap
    };
    let partials_base = partials.as_mut_ptr() as usize;

    let body = |task: usize| {
        // SAFETY: each `task` owns its disjoint `stride_task` slice of `partials`,
        // and runtime verified `avx512f,avx2,fma,f16c`.
        unsafe {
            let task_buf = std::slice::from_raw_parts_mut(
                (partials_base as *mut f32).add(task * stride_task),
                stride_task,
            );
            run_f16_decode_split_kv_task_avx512(t, cfg, bias, bounds, splits, task, task_buf);
        }
    };

    dispatch_parallel_tasks(total_tasks, body);

    // Merge split-KV partials into `output`.
    output.fill(0.0);
    for kv_idx in 0..total_kv_heads {
        let batch = kv_idx / kv_heads;
        let kv_head = kv_idx % kv_heads;
        for g in 0..group {
            let head = kv_head * group + g;
            let out_row = &mut output[(batch * t.num_heads + head) * v_head_size..][..v_head_size];
            let mut m_all = f32::NEG_INFINITY;
            for split in 0..splits {
                let m = partials[(kv_idx * splits + split) * stride_task + g * stride_head];
                if m.is_nan() {
                    m_all = f32::NAN;
                    break;
                }
                if m > m_all {
                    m_all = m;
                }
            }
            if m_all.is_nan() || m_all == f32::INFINITY {
                out_row.fill(f32::NAN);
                continue;
            }
            if !m_all.is_finite() {
                continue;
            }
            let mut denom = 0.0f32;
            let mut factors = [0.0f32; 8];
            for (split, factor) in factors.iter_mut().enumerate().take(splits) {
                let off = (kv_idx * splits + split) * stride_task + g * stride_head;
                let m = partials[off];
                let s = partials[off + 1];
                if m.is_finite() && s > 0.0 {
                    let f = (m - m_all).exp();
                    *factor = f;
                    denom += s * f;
                }
            }
            if denom == 0.0 || !denom.is_finite() {
                continue;
            }
            let inv_denom = 1.0 / denom;
            for (split, &factor) in factors.iter().enumerate().take(splits) {
                let scale = factor * inv_denom;
                if scale == 0.0 {
                    continue;
                }
                let off = (kv_idx * splits + split) * stride_task + g * stride_head + 2;
                let src = &partials[off..off + v_head_size];
                for j in 0..v_head_size {
                    out_row[j] += scale * src[j];
                }
            }
        }
    }
}

/// Worker-local scratch view for [`run_f16_gqa_prefill_outer_avx512`], carved
/// directly from the executor's governed `WorkspaceView` (no per-thread
/// retained buffers and no per-worker heap allocations).
#[cfg(target_arch = "x86_64")]
struct GqaOuterScratch<'a> {
    q_tile: &'a mut [f32],
    o_tile: &'a mut [f32],
    k_tmp: &'a mut [f32],
    k_t: &'a mut [f32],
    v_f32: &'a mut [f32],
    s_tile: &'a mut [f32],
}

#[cfg(target_arch = "x86_64")]
impl<'a> GqaOuterScratch<'a> {
    const fn slot_floats(max_bq: usize) -> usize {
        // q_tile + o_tile + k_tmp + k_t + v_f32 + s_tile
        max_bq * 128 + max_bq * 128 + 64 * 128 + 4 * 128 * 16 + 64 * 128 + max_bq * 64
    }

    fn from_slot(slot: &'a mut [f32], max_bq: usize) -> Self {
        let (q_tile, rest) = slot.split_at_mut(max_bq * 128);
        let (o_tile, rest) = rest.split_at_mut(max_bq * 128);
        let (k_tmp, rest) = rest.split_at_mut(64 * 128);
        let (k_t, rest) = rest.split_at_mut(4 * 128 * 16);
        let (v_f32, rest) = rest.split_at_mut(64 * 128);
        let (s_tile, _) = rest.split_at_mut(max_bq * 64);
        Self {
            q_tile,
            o_tile,
            k_tmp,
            k_t,
            v_f32,
            s_tile,
        }
    }
}

/// Process one `(batch, kv_head, q_start..q_end)` GQA prefill tile across all
/// `group` query heads (`head_size == 128, v_head_size == 128`) using
/// transpose-packed `8×16` outer-product AVX-512 `QK^T` (zero horizontal
/// reductions) and `4×64` register-resident `PV`.
///
/// Falls back to exact two-pass softmax + `if p != 0.0` isolation for this
/// tile if any V element in any active K/V block is non-finite.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_f16_gqa_prefill_tile_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    bounds: &[(usize, usize)],
    output_base: *mut f32,
    batch: usize,
    kv_head: usize,
    q_start: usize,
    nq: usize,
    scratch: &mut GqaOuterScratch<'_>,
) {
    use std::arch::x86_64::*;
    const BK: usize = 64;
    const D: usize = 128;

    let [_, kv_heads, kv_seq, _] = t.k.shape();
    let group = t.num_heads / kv_heads;
    let bq = group * nq;
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.0f32),
        ScaleMode::SplitSqrt(scale) => (1.0f32, scale.sqrt()),
    };
    let has_bias = !bias.is_identity();
    let has_softcap = cfg.softcap.is_some();
    let simple_score = !has_bias && !has_softcap && !cfg.causal && post_scale == 1.0;

    let mut q_bounds = [(0usize, 0usize); 8];
    let mut b_lo = kv_seq;
    let mut b_hi = 0usize;
    for (qi, slot) in q_bounds.iter_mut().enumerate().take(nq) {
        let query = q_start + qi;
        let (lo, hi) = if bounds.is_empty() {
            (0, kv_seq)
        } else {
            bounds[batch * t.q_seq + query]
        };
        *slot = (lo, hi);
        if lo < hi {
            b_lo = b_lo.min(lo);
            b_hi = b_hi.max(hi);
        }
    }
    if b_lo >= b_hi {
        for g in 0..group {
            let head = kv_head * group + g;
            for qi in 0..nq {
                let base = t.y_row_offset(batch, head, q_start + qi, D);
                // SAFETY: this tile owns `(batch, head, q_start + qi)` exclusively.
                unsafe {
                    std::slice::from_raw_parts_mut(output_base.add(base), D).fill(0.0);
                }
            }
        }
        return;
    }

    // Pack `Q[bq, 128]` ordered as `(g in 0..group, qi in 0..nq)` so each head's
    // `nq` queries are contiguous and scaled by `operand_scale`.
    let vscale = _mm512_set1_ps(operand_scale);
    for g in 0..group {
        let head = kv_head * group + g;
        for qi in 0..nq {
            let q_off = t.q_row_offset(batch, head, q_start + qi, D);
            let dst = unsafe { scratch.q_tile.as_mut_ptr().add((g * nq + qi) * D) };
            let src = unsafe { t.q.as_ptr().add(q_off) };
            for d in (0..D).step_by(16) {
                unsafe {
                    _mm512_storeu_ps(
                        dst.add(d),
                        _mm512_mul_ps(_mm512_loadu_ps(src.add(d)), vscale),
                    );
                }
            }
        }
    }

    scratch.o_tile[..bq * D].fill(0.0);
    let mut m_vec = [f32::NEG_INFINITY; 64];
    let mut l_vec = [0.0f32; 64];
    let mut fell_back = false;

    let mut k_start = b_lo;
    while k_start < b_hi {
        let tk = (b_hi - k_start).min(BK);
        let n_panels = tk.div_ceil(16);

        // 1) Widen F16 K tile once for all `bq` queries across all `group` heads.
        for ki in 0..tk {
            let k_f16 =
                t.k.f16_row(batch, kv_head, k_start + ki)
                    .expect("f16 K cache");
            let dst = unsafe { scratch.k_tmp.as_mut_ptr().add(ki * D) };
            for d in (0..D).step_by(16) {
                unsafe {
                    let kv = _mm512_mul_ps(
                        _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(d).cast())),
                        vscale,
                    );
                    _mm512_storeu_ps(dst.add(d), kv);
                }
            }
        }
        // Zero-pad any partial final 16-key panel so outer-product FMAs never read stale values.
        let padded_tk = n_panels * 16;
        if tk < padded_tk {
            scratch.k_tmp[tk * D..padded_tk * D].fill(0.0);
        }
        // Pack `k_tmp[padded_tk, 128]` into `k_t[n_panels][128][16]`.
        for p in 0..n_panels {
            let base_k = p * 16;
            let dst_p = unsafe { scratch.k_t.as_mut_ptr().add(p * D * 16) };
            for d in 0..D {
                let row = unsafe { dst_p.add(d * 16) };
                for lane in 0..16 {
                    unsafe {
                        *row.add(lane) = *scratch.k_tmp.get_unchecked((base_k + lane) * D + d);
                    }
                }
            }
        }

        // 2) Outer-product AVX-512 `QK^T`: 8 queries × 16 keys per inner loop,
        // zero horizontal reductions.
        let mut qb = 0usize;
        while qb + 8 <= bq {
            let qp = unsafe { scratch.q_tile.as_ptr().add(qb * D) };
            for p in 0..n_panels {
                let kp = unsafe { scratch.k_t.as_ptr().add(p * D * 16) };
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                let mut a4 = _mm512_setzero_ps();
                let mut a5 = _mm512_setzero_ps();
                let mut a6 = _mm512_setzero_ps();
                let mut a7 = _mm512_setzero_ps();
                for d in 0..D {
                    unsafe {
                        let kv = _mm512_loadu_ps(kp.add(d * 16));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(d)), kv, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(D + d)), kv, a1);
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(2 * D + d)), kv, a2);
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(3 * D + d)), kv, a3);
                        a4 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(4 * D + d)), kv, a4);
                        a5 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(5 * D + d)), kv, a5);
                        a6 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(6 * D + d)), kv, a6);
                        a7 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(7 * D + d)), kv, a7);
                    }
                }
                let s_base = unsafe { scratch.s_tile.as_mut_ptr().add(qb * BK + p * 16) };
                unsafe {
                    _mm512_storeu_ps(s_base, a0);
                    _mm512_storeu_ps(s_base.add(BK), a1);
                    _mm512_storeu_ps(s_base.add(2 * BK), a2);
                    _mm512_storeu_ps(s_base.add(3 * BK), a3);
                    _mm512_storeu_ps(s_base.add(4 * BK), a4);
                    _mm512_storeu_ps(s_base.add(5 * BK), a5);
                    _mm512_storeu_ps(s_base.add(6 * BK), a6);
                    _mm512_storeu_ps(s_base.add(7 * BK), a7);
                }
            }
            qb += 8;
        }
        while qb < bq {
            let qp = unsafe { scratch.q_tile.as_ptr().add(qb * D) };
            for p in 0..n_panels {
                let kp = unsafe { scratch.k_t.as_ptr().add(p * D * 16) };
                let mut a0 = _mm512_setzero_ps();
                for d in 0..D {
                    unsafe {
                        let kv = _mm512_loadu_ps(kp.add(d * 16));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(d)), kv, a0);
                    }
                }
                unsafe {
                    _mm512_storeu_ps(scratch.s_tile.as_mut_ptr().add(qb * BK + p * 16), a0);
                }
            }
            qb += 1;
        }

        // 3) Online softmax across `0..tk` for each query in the tile.
        let mut any_nonzero = false;
        for row_idx in 0..bq {
            let g = row_idx / nq;
            let qi = row_idx % nq;
            let head = kv_head * group + g;
            let query = q_start + qi;
            let (lo, hi) = q_bounds[qi];
            let row_s = &mut scratch.s_tile[row_idx * BK..row_idx * BK + tk];
            let mut tile_max = f32::NEG_INFINITY;
            let causal_limit = cfg.past_seq.saturating_add(query);
            for (ki, slot) in row_s.iter_mut().enumerate().take(tk) {
                let key = k_start + ki;
                if key < lo || key >= hi {
                    *slot = f32::NEG_INFINITY;
                    continue;
                }
                let score = if simple_score {
                    *slot
                } else {
                    let mut sc = *slot * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        sc = softcap * (sc / softcap).tanh();
                    }
                    if has_bias {
                        sc += bias.at(batch, head, query, key);
                    }
                    if cfg.causal && key > causal_limit {
                        sc = cfg.causal_fill;
                    }
                    sc
                };
                if score.is_nan() {
                    tile_max = f32::NAN;
                    *slot = score;
                    continue;
                }
                if !tile_max.is_nan() && score > tile_max {
                    tile_max = score;
                }
                *slot = score;
            }
            if tile_max == f32::NEG_INFINITY {
                row_s.fill(0.0);
                continue;
            }
            if !tile_max.is_finite() {
                // Route non-finite scores (+Inf/NaN) through the exact two-pass
                // fallback (`softmax_in_place`) so output never depends on
                // whether another query in this tile saw a non-finite V value.
                fell_back = true;
                break;
            }
            if m_vec[row_idx].is_nan() {
                row_s.fill(0.0);
                continue;
            }
            let m_prev = m_vec[row_idx];
            let m_new = m_prev.max(tile_max);
            if m_prev.is_finite() && m_new > m_prev {
                let alpha = (m_prev - m_new).exp();
                l_vec[row_idx] *= alpha;
                let va = _mm512_set1_ps(alpha);
                let o_ptr = unsafe { scratch.o_tile.as_mut_ptr().add(row_idx * D) };
                for c in 0..8 {
                    unsafe {
                        let p = o_ptr.add(c * 16);
                        _mm512_storeu_ps(p, _mm512_mul_ps(_mm512_loadu_ps(p), va));
                    }
                }
            }
            let tile_sum = unsafe { exp_sub_max_sum_avx512(row_s, m_new) };
            m_vec[row_idx] = m_new;
            l_vec[row_idx] += tile_sum;
            if tile_sum != 0.0 {
                any_nonzero = true;
            }
        }

        if fell_back {
            break;
        }
        // 4) Widen V once + register-resident `4×64` AVX-512 `PV` update.
        if any_nonzero {
            let mut bad = _mm512_setzero_ps();
            for ki in 0..tk {
                let v_f16 =
                    t.v.f16_row(batch, kv_head, k_start + ki)
                        .expect("f16 V cache");
                let dst = unsafe { scratch.v_f32.as_mut_ptr().add(ki * D) };
                for d in (0..D).step_by(16) {
                    unsafe {
                        let vv = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(d).cast()));
                        bad = _mm512_add_ps(bad, _mm512_sub_ps(vv, vv));
                        _mm512_storeu_ps(dst.add(d), vv);
                    }
                }
            }
            if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(bad, bad) != 0 {
                fell_back = true;
                break;
            }
            for half in 0..2 {
                let col_off = half * 64;
                let mut qb = 0usize;
                while qb + 4 <= bq {
                    unsafe {
                        let o0 = scratch.o_tile.as_mut_ptr().add(qb * D + col_off);
                        let o1 = scratch.o_tile.as_mut_ptr().add((qb + 1) * D + col_off);
                        let o2 = scratch.o_tile.as_mut_ptr().add((qb + 2) * D + col_off);
                        let o3 = scratch.o_tile.as_mut_ptr().add((qb + 3) * D + col_off);
                        let mut r0 = [
                            _mm512_loadu_ps(o0),
                            _mm512_loadu_ps(o0.add(16)),
                            _mm512_loadu_ps(o0.add(32)),
                            _mm512_loadu_ps(o0.add(48)),
                        ];
                        let mut r1 = [
                            _mm512_loadu_ps(o1),
                            _mm512_loadu_ps(o1.add(16)),
                            _mm512_loadu_ps(o1.add(32)),
                            _mm512_loadu_ps(o1.add(48)),
                        ];
                        let mut r2 = [
                            _mm512_loadu_ps(o2),
                            _mm512_loadu_ps(o2.add(16)),
                            _mm512_loadu_ps(o2.add(32)),
                            _mm512_loadu_ps(o2.add(48)),
                        ];
                        let mut r3 = [
                            _mm512_loadu_ps(o3),
                            _mm512_loadu_ps(o3.add(16)),
                            _mm512_loadu_ps(o3.add(32)),
                            _mm512_loadu_ps(o3.add(48)),
                        ];
                        let s0 = scratch.s_tile.as_ptr().add(qb * BK);
                        let s1 = scratch.s_tile.as_ptr().add((qb + 1) * BK);
                        let s2 = scratch.s_tile.as_ptr().add((qb + 2) * BK);
                        let s3 = scratch.s_tile.as_ptr().add((qb + 3) * BK);
                        let v_base = scratch.v_f32.as_ptr().add(col_off);
                        for ki in 0..tk {
                            let w0 = *s0.add(ki);
                            let w1 = *s1.add(ki);
                            let w2 = *s2.add(ki);
                            let w3 = *s3.add(ki);
                            if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                                continue;
                            }
                            let vp0 = _mm512_set1_ps(w0);
                            let vp1 = _mm512_set1_ps(w1);
                            let vp2 = _mm512_set1_ps(w2);
                            let vp3 = _mm512_set1_ps(w3);
                            let vr = v_base.add(ki * D);
                            for c in 0..4 {
                                let vv = _mm512_loadu_ps(vr.add(c * 16));
                                r0[c] = _mm512_fmadd_ps(vp0, vv, r0[c]);
                                r1[c] = _mm512_fmadd_ps(vp1, vv, r1[c]);
                                r2[c] = _mm512_fmadd_ps(vp2, vv, r2[c]);
                                r3[c] = _mm512_fmadd_ps(vp3, vv, r3[c]);
                            }
                        }
                        for c in 0..4 {
                            _mm512_storeu_ps(o0.add(c * 16), r0[c]);
                            _mm512_storeu_ps(o1.add(c * 16), r1[c]);
                            _mm512_storeu_ps(o2.add(c * 16), r2[c]);
                            _mm512_storeu_ps(o3.add(c * 16), r3[c]);
                        }
                    }
                    qb += 4;
                }
                while qb < bq {
                    unsafe {
                        let o0 = scratch.o_tile.as_mut_ptr().add(qb * D + col_off);
                        let mut r0 = [
                            _mm512_loadu_ps(o0),
                            _mm512_loadu_ps(o0.add(16)),
                            _mm512_loadu_ps(o0.add(32)),
                            _mm512_loadu_ps(o0.add(48)),
                        ];
                        let s0 = scratch.s_tile.as_ptr().add(qb * BK);
                        let v_base = scratch.v_f32.as_ptr().add(col_off);
                        for ki in 0..tk {
                            let w0 = *s0.add(ki);
                            if w0 == 0.0 {
                                continue;
                            }
                            let vp0 = _mm512_set1_ps(w0);
                            let vr = v_base.add(ki * D);
                            for (c, acc) in r0.iter_mut().enumerate() {
                                *acc = _mm512_fmadd_ps(vp0, _mm512_loadu_ps(vr.add(c * 16)), *acc);
                            }
                        }
                        for (c, &acc) in r0.iter().enumerate() {
                            _mm512_storeu_ps(o0.add(c * 16), acc);
                        }
                    }
                    qb += 1;
                }
            }
        }

        k_start += tk;
    }

    if fell_back {
        // Exact two-pass global-softmax fallback for tiles with non-finite V.
        let mut exact_scores = Vec::new();
        for g in 0..group {
            let head = kv_head * group + g;
            for qi in 0..nq {
                let query = q_start + qi;
                let (lo, hi) = q_bounds[qi];
                let out_off = t.y_row_offset(batch, head, query, D);
                // SAFETY: disjoint query row owned exclusively by this tile.
                let out_row =
                    unsafe { std::slice::from_raw_parts_mut(output_base.add(out_off), D) };
                out_row.fill(0.0);
                let span = hi.saturating_sub(lo);
                if span == 0 {
                    continue;
                }
                let q_row = &scratch.q_tile[(g * nq + qi) * D..(g * nq + qi + 1) * D];
                exact_scores.resize(span, 0.0);
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let mut score =
                        unsafe { dot_f32_f16_scaled_avx512(q_row, k_f16, operand_scale) }
                            * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        score = softcap * (score / softcap).tanh();
                    }
                    if has_bias {
                        score += bias.at(batch, head, query, key);
                    }
                    if cfg.causal && key > cfg.past_seq.saturating_add(query) {
                        score = cfg.causal_fill;
                    }
                    exact_scores[key - lo] = score;
                }
                softmax_in_place(&mut exact_scores[..span], SoftmaxExp::F32);
                for key in lo..hi {
                    let prob = exact_scores[key - lo];
                    if prob != 0.0 {
                        let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                        unsafe { axpy_f32_f16_avx512(out_row, prob, v_f16) };
                    }
                }
            }
        }
        return;
    }

    // 5) Finalize `O / l` directly into `output`.
    for row_idx in 0..bq {
        let g = row_idx / nq;
        let qi = row_idx % nq;
        let head = kv_head * group + g;
        let query = q_start + qi;
        let out_off = t.y_row_offset(batch, head, query, D);
        // SAFETY: disjoint query row owned exclusively by this tile.
        let dst = unsafe { std::slice::from_raw_parts_mut(output_base.add(out_off), D) };
        if m_vec[row_idx].is_nan() {
            dst.fill(f32::NAN);
        } else if l_vec[row_idx] > 0.0 && l_vec[row_idx].is_finite() {
            let inv_l = _mm512_set1_ps(1.0 / l_vec[row_idx]);
            let src = unsafe { scratch.o_tile.as_ptr().add(row_idx * D) };
            for c in 0..8 {
                unsafe {
                    _mm512_storeu_ps(
                        dst.as_mut_ptr().add(c * 16),
                        _mm512_mul_ps(_mm512_loadu_ps(src.add(c * 16)), inv_l),
                    );
                }
            }
        } else {
            dst.fill(0.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
unsafe fn run_f16_gqa_prefill_outer_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    output: &mut [f32],
    bounds: &[(usize, usize)],
    max_workers: usize,
    workspace: Option<WorkspaceView>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const Q_BLOCK: usize = 8;

    let [batch_size, kv_heads, _, _] = t.k.shape();
    let group = t.num_heads / kv_heads;
    let q_blocks = t.q_seq.div_ceil(Q_BLOCK);
    let total_tiles = batch_size * kv_heads * q_blocks;
    if total_tiles == 0 {
        return;
    }
    let active_workers = max_workers.max(1).min(total_tiles);
    let max_bq = group * Q_BLOCK;
    let slot_floats = GqaOuterScratch::slot_floats(max_bq);
    let total_floats = active_workers * slot_floats;
    let total_bytes = total_floats * size_of::<f32>();

    let mut fallback_backing = Vec::new();
    let (scratch_base, needs_zero_init): (usize, bool) = match workspace {
        Some(ws)
            if ws.bytes() >= total_bytes
                && (ws.ptr().0 as usize).is_multiple_of(align_of::<f32>()) =>
        {
            (ws.ptr().0 as usize, true)
        }
        _ => {
            fallback_backing.resize(total_floats, 0.0f32);
            (fallback_backing.as_mut_ptr() as usize, false)
        }
    };

    let next_tile = AtomicUsize::new(0);
    let out_base = output.as_mut_ptr() as usize;

    dispatch_parallel_tasks(active_workers, |worker| {
        // SAFETY: each `worker` in `0..active_workers` owns a strictly disjoint
        // `slot_floats` slice of the exclusively bound `workspace` (or local
        // `fallback_backing`), aligned to `f32`, and initializes it before
        // forming `&mut [f32]`.
        let slot = unsafe {
            let ptr = (scratch_base as *mut f32).add(worker * slot_floats);
            if needs_zero_init {
                std::ptr::write_bytes(ptr, 0, slot_floats);
            }
            std::slice::from_raw_parts_mut(ptr, slot_floats)
        };
        let mut scratch = GqaOuterScratch::from_slot(slot, max_bq);
        loop {
            let tile = next_tile.fetch_add(1, Ordering::Relaxed);
            if tile >= total_tiles {
                break;
            }
            let qb_idx = tile % q_blocks;
            let kv_idx = tile / q_blocks;
            let batch = kv_idx / kv_heads;
            let kv_head = kv_idx % kv_heads;
            let q_start = qb_idx * Q_BLOCK;
            let nq = (t.q_seq - q_start).min(Q_BLOCK);
            // SAFETY: runtime detected `avx512f,avx2,fma,f16c` and each `tile`
            // owns strictly disjoint `(batch, kv_head*group..+group, q_start..+nq)` rows.
            unsafe {
                run_f16_gqa_prefill_tile_avx512(
                    t,
                    cfg,
                    bias,
                    bounds,
                    out_base as *mut f32,
                    batch,
                    kv_head,
                    q_start,
                    nq,
                    &mut scratch,
                );
            }
        }
    });
}

/// AVX-512 4×4 `QK^T` microkernel over pre-widened F32 `Q` and `K` tiles
/// (`head_size` multiple of 16): 16 ZMM accumulators, 4 Q loads + 4 K loads
/// per 16 FMAs, zero F16 conversions inside the inner loop.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn qk_4x4_f32_avx512(
    q_base: *const f32,
    k_base: *const f32,
    head_size: usize,
) -> [[f32; 4]; 4] {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let mut a = [[zero; 4]; 4];
    let mut d = 0usize;
    unsafe {
        while d + 16 <= head_size {
            let k0 = _mm512_loadu_ps(k_base.add(d));
            let k1 = _mm512_loadu_ps(k_base.add(head_size + d));
            let k2 = _mm512_loadu_ps(k_base.add(2 * head_size + d));
            let k3 = _mm512_loadu_ps(k_base.add(3 * head_size + d));

            let q0 = _mm512_loadu_ps(q_base.add(d));
            a[0][0] = _mm512_fmadd_ps(q0, k0, a[0][0]);
            a[0][1] = _mm512_fmadd_ps(q0, k1, a[0][1]);
            a[0][2] = _mm512_fmadd_ps(q0, k2, a[0][2]);
            a[0][3] = _mm512_fmadd_ps(q0, k3, a[0][3]);

            let q1 = _mm512_loadu_ps(q_base.add(head_size + d));
            a[1][0] = _mm512_fmadd_ps(q1, k0, a[1][0]);
            a[1][1] = _mm512_fmadd_ps(q1, k1, a[1][1]);
            a[1][2] = _mm512_fmadd_ps(q1, k2, a[1][2]);
            a[1][3] = _mm512_fmadd_ps(q1, k3, a[1][3]);

            let q2 = _mm512_loadu_ps(q_base.add(2 * head_size + d));
            a[2][0] = _mm512_fmadd_ps(q2, k0, a[2][0]);
            a[2][1] = _mm512_fmadd_ps(q2, k1, a[2][1]);
            a[2][2] = _mm512_fmadd_ps(q2, k2, a[2][2]);
            a[2][3] = _mm512_fmadd_ps(q2, k3, a[2][3]);

            let q3 = _mm512_loadu_ps(q_base.add(3 * head_size + d));
            a[3][0] = _mm512_fmadd_ps(q3, k0, a[3][0]);
            a[3][1] = _mm512_fmadd_ps(q3, k1, a[3][1]);
            a[3][2] = _mm512_fmadd_ps(q3, k2, a[3][2]);
            a[3][3] = _mm512_fmadd_ps(q3, k3, a[3][3]);
            d += 16;
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for qi in 0..4 {
        out[qi] = unsafe { hsum4_512_to_f32x4(a[qi][0], a[qi][1], a[qi][2], a[qi][3]) };
    }
    out
}

/// AVX-512 register-resident `PV` update for 2 queries over a `tk`-key F32 `V`
/// tile when `v_head_size == 128` (16 ZMM accumulators stay in registers across
/// all `tk` keys, zero L1 writes in the inner loop).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn pv_2x128_f32_avx512(
    o0: &mut [f32],
    o1: &mut [f32],
    p0: &[f32],
    p1: &[f32],
    v_tile: &[f32],
    tk: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut r0 = [
            _mm512_loadu_ps(o0.as_ptr()),
            _mm512_loadu_ps(o0.as_ptr().add(16)),
            _mm512_loadu_ps(o0.as_ptr().add(32)),
            _mm512_loadu_ps(o0.as_ptr().add(48)),
            _mm512_loadu_ps(o0.as_ptr().add(64)),
            _mm512_loadu_ps(o0.as_ptr().add(80)),
            _mm512_loadu_ps(o0.as_ptr().add(96)),
            _mm512_loadu_ps(o0.as_ptr().add(112)),
        ];
        let mut r1 = [
            _mm512_loadu_ps(o1.as_ptr()),
            _mm512_loadu_ps(o1.as_ptr().add(16)),
            _mm512_loadu_ps(o1.as_ptr().add(32)),
            _mm512_loadu_ps(o1.as_ptr().add(48)),
            _mm512_loadu_ps(o1.as_ptr().add(64)),
            _mm512_loadu_ps(o1.as_ptr().add(80)),
            _mm512_loadu_ps(o1.as_ptr().add(96)),
            _mm512_loadu_ps(o1.as_ptr().add(112)),
        ];
        let v_ptr = v_tile.as_ptr();
        for ki in 0..tk {
            let w0 = *p0.get_unchecked(ki);
            let w1 = *p1.get_unchecked(ki);
            if w0 == 0.0 && w1 == 0.0 {
                continue;
            }
            let vp0 = _mm512_set1_ps(w0);
            let vp1 = _mm512_set1_ps(w1);
            let row = v_ptr.add(ki * 128);
            for c in 0..8 {
                let vv = _mm512_loadu_ps(row.add(c * 16));
                r0[c] = _mm512_fmadd_ps(vp0, vv, r0[c]);
                r1[c] = _mm512_fmadd_ps(vp1, vv, r1[c]);
            }
        }
        for c in 0..8 {
            _mm512_storeu_ps(o0.as_mut_ptr().add(c * 16), r0[c]);
            _mm512_storeu_ps(o1.as_mut_ptr().add(c * 16), r1[c]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn pv_4x64_f32_avx512(
    o_tile: &mut [f32],
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    p3: &[f32],
    v_tile: &[f32],
    tk: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(o_tile.len() >= 4 * 64);
    unsafe {
        let mut r = [[_mm512_setzero_ps(); 4]; 4];
        for (qi, row) in r.iter_mut().enumerate() {
            let op = o_tile.as_ptr().add(qi * 64);
            *row = [
                _mm512_loadu_ps(op),
                _mm512_loadu_ps(op.add(16)),
                _mm512_loadu_ps(op.add(32)),
                _mm512_loadu_ps(op.add(48)),
            ];
        }
        let v_ptr = v_tile.as_ptr();
        for ki in 0..tk {
            let w0 = *p0.get_unchecked(ki);
            let w1 = *p1.get_unchecked(ki);
            let w2 = *p2.get_unchecked(ki);
            let w3 = *p3.get_unchecked(ki);
            if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                continue;
            }
            let vp = v_ptr.add(ki * 64);
            let v0 = _mm512_loadu_ps(vp);
            let v1 = _mm512_loadu_ps(vp.add(16));
            let v2 = _mm512_loadu_ps(vp.add(32));
            let v3 = _mm512_loadu_ps(vp.add(48));
            for (row, w) in r.iter_mut().zip([w0, w1, w2, w3]) {
                if w != 0.0 {
                    let vw = _mm512_set1_ps(w);
                    row[0] = _mm512_fmadd_ps(vw, v0, row[0]);
                    row[1] = _mm512_fmadd_ps(vw, v1, row[1]);
                    row[2] = _mm512_fmadd_ps(vw, v2, row[2]);
                    row[3] = _mm512_fmadd_ps(vw, v3, row[3]);
                }
            }
        }
        for (qi, row) in r.iter().enumerate() {
            let op = o_tile.as_mut_ptr().add(qi * 64);
            _mm512_storeu_ps(op, row[0]);
            _mm512_storeu_ps(op.add(16), row[1]);
            _mm512_storeu_ps(op.add(32), row[2]);
            _mm512_storeu_ps(op.add(48), row[3]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gqa_decode_d64_f16_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    k_past: Option<&[u16]>,
    k_cur: Option<&[u16]>,
    v_past: Option<&[u16]>,
    v_cur: Option<&[u16]>,
    out_base: *mut f32,
) {
    use std::arch::x86_64::*;
    const D: usize = 64;
    let span = hi.saturating_sub(lo);
    let first_head = kv_head * group;
    if span == 0 {
        for g in 0..group {
            let off = t.y_row_offset(batch, first_head + g, 0, D);
            unsafe { std::slice::from_raw_parts_mut(out_base.add(off), D).fill(0.0) };
        }
        return;
    }
    let past_seq = t.k.past_seq();
    let vscale = _mm512_set1_ps(operand_scale);
    let mut q_scaled = [[0.0f32; D]; 8];
    for (g, q_row) in q_scaled.iter_mut().enumerate().take(group) {
        let q_off = t.q_row_offset(batch, first_head + g, 0, D);
        let qp = unsafe { t.q.as_ptr().add(q_off) };
        let dst = q_row.as_mut_ptr();
        unsafe {
            _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_loadu_ps(qp), vscale));
            _mm512_storeu_ps(
                dst.add(16),
                _mm512_mul_ps(_mm512_loadu_ps(qp.add(16)), vscale),
            );
            _mm512_storeu_ps(
                dst.add(32),
                _mm512_mul_ps(_mm512_loadu_ps(qp.add(32)), vscale),
            );
            _mm512_storeu_ps(
                dst.add(48),
                _mm512_mul_ps(_mm512_loadu_ps(qp.add(48)), vscale),
            );
        }
    }
    let mut scores_stack = [std::mem::MaybeUninit::<f32>::uninit(); 8 * 512];
    let mut scores_heap = Vec::new();
    let scores_ptr: *mut f32 = if group * span <= scores_stack.len() {
        scores_stack.as_mut_ptr().cast::<f32>()
    } else {
        scores_heap.resize(group * span, 0.0);
        scores_heap.as_mut_ptr()
    };

    let dot_k_segment = |k_slice: &[u16], key_base: usize, count: usize| {
        let k_ptr = k_slice.as_ptr();
        for i in 0..count {
            let rp = unsafe { k_ptr.add(i * D) };
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) }),
                vscale,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) }),
                vscale,
            );
            let k2 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) }),
                vscale,
            );
            let k3 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) }),
                vscale,
            );
            let s_idx = key_base + i - lo;
            for (g, q_row) in q_scaled.iter().enumerate().take(group) {
                let qp = q_row.as_ptr();
                let a0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(qp) }, k0);
                let a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(16)) }, k1, a0);
                let a2 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(32)) }, k2, a1);
                let a3 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(48)) }, k3, a2);
                unsafe {
                    scores_ptr
                        .add(g * span + s_idx)
                        .write(_mm512_reduce_add_ps(a3))
                };
            }
        }
    };
    if let Some(kp) = k_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        dot_k_segment(&kp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(kc) = k_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        dot_k_segment(&kc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }
    // SAFETY: `dot_k_segment` initialized every element in `0..group * span`.
    let scores = unsafe { std::slice::from_raw_parts_mut(scores_ptr, group * span) };

    for g in 0..group {
        unsafe { softmax_in_place_avx512(&mut scores[g * span..(g + 1) * span]) };
    }

    let mut o_buf = [[0.0f32; D]; 8];
    let mut acc_v_segment = |v_slice: &[u16], key_base: usize, count: usize| {
        let v_ptr = v_slice.as_ptr();
        for i in 0..count {
            let s_idx = key_base + i - lo;
            let rp = unsafe { v_ptr.add(i * D) };
            let v0 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) });
            let v1 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) });
            let v2 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) });
            let v3 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) });
            for g in 0..group {
                let p = scores[g * span + s_idx];
                if p != 0.0 {
                    let vp = _mm512_set1_ps(p);
                    let op = o_buf[g].as_mut_ptr();
                    unsafe {
                        _mm512_storeu_ps(op, _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(op)));
                        _mm512_storeu_ps(
                            op.add(16),
                            _mm512_fmadd_ps(vp, v1, _mm512_loadu_ps(op.add(16))),
                        );
                        _mm512_storeu_ps(
                            op.add(32),
                            _mm512_fmadd_ps(vp, v2, _mm512_loadu_ps(op.add(32))),
                        );
                        _mm512_storeu_ps(
                            op.add(48),
                            _mm512_fmadd_ps(vp, v3, _mm512_loadu_ps(op.add(48))),
                        );
                    }
                }
            }
        }
    };
    if let Some(vp) = v_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        acc_v_segment(&vp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(vc) = v_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        acc_v_segment(&vc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }

    for (g, o_row) in o_buf.iter().enumerate().take(group) {
        let off = t.y_row_offset(batch, first_head + g, 0, D);
        unsafe { std::ptr::copy_nonoverlapping(o_row.as_ptr(), out_base.add(off), D) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gqa_decode_d128_f16_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    k_past: Option<&[u16]>,
    k_cur: Option<&[u16]>,
    v_past: Option<&[u16]>,
    v_cur: Option<&[u16]>,
    out_base: *mut f32,
) {
    use std::arch::x86_64::*;
    const D: usize = 128;
    let span = hi.saturating_sub(lo);
    let first_head = kv_head * group;
    if span == 0 {
        for g in 0..group {
            let off = t.y_row_offset(batch, first_head + g, 0, D);
            unsafe { std::slice::from_raw_parts_mut(out_base.add(off), D).fill(0.0) };
        }
        return;
    }
    let past_seq = t.k.past_seq();
    let vscale = _mm512_set1_ps(operand_scale);
    let mut q_scaled = [[0.0f32; D]; 8];
    for (g, q_row) in q_scaled.iter_mut().enumerate().take(group) {
        let q_off = t.q_row_offset(batch, first_head + g, 0, D);
        let qp = unsafe { t.q.as_ptr().add(q_off) };
        let dst = q_row.as_mut_ptr();
        for c in 0..8 {
            unsafe {
                _mm512_storeu_ps(
                    dst.add(c * 16),
                    _mm512_mul_ps(_mm512_loadu_ps(qp.add(c * 16)), vscale),
                );
            }
        }
    }
    let mut scores_stack = [std::mem::MaybeUninit::<f32>::uninit(); 8 * 512];
    let mut scores_heap = Vec::new();
    let scores_ptr: *mut f32 = if group * span <= scores_stack.len() {
        scores_stack.as_mut_ptr().cast::<f32>()
    } else {
        scores_heap.resize(group * span, 0.0);
        scores_heap.as_mut_ptr()
    };

    let dot_k_segment = |k_slice: &[u16], key_base: usize, count: usize| {
        let k_ptr = k_slice.as_ptr();
        for i in 0..count {
            let rp = unsafe { k_ptr.add(i * D) };
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) }),
                vscale,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) }),
                vscale,
            );
            let k2 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) }),
                vscale,
            );
            let k3 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) }),
                vscale,
            );
            let k4 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(64).cast()) }),
                vscale,
            );
            let k5 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(80).cast()) }),
                vscale,
            );
            let k6 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(96).cast()) }),
                vscale,
            );
            let k7 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(112).cast()) }),
                vscale,
            );
            let s_idx = key_base + i - lo;
            for (g, q_row) in q_scaled.iter().enumerate().take(group) {
                let qp = q_row.as_ptr();
                let mut a0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(qp) }, k0);
                let mut a1 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(qp.add(16)) }, k1);
                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(32)) }, k2, a0);
                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(48)) }, k3, a1);
                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(64)) }, k4, a0);
                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(80)) }, k5, a1);
                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(96)) }, k6, a0);
                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(112)) }, k7, a1);
                unsafe {
                    scores_ptr
                        .add(g * span + s_idx)
                        .write(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
                }
            }
        }
    };
    if let Some(kp) = k_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        dot_k_segment(&kp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(kc) = k_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        dot_k_segment(&kc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }
    // SAFETY: `dot_k_segment` initialized every element in `0..group * span`.
    let scores = unsafe { std::slice::from_raw_parts_mut(scores_ptr, group * span) };

    for g in 0..group {
        unsafe { softmax_in_place_avx512(&mut scores[g * span..(g + 1) * span]) };
    }

    let mut o_buf = [[0.0f32; D]; 8];
    let mut acc_v_segment = |v_slice: &[u16], key_base: usize, count: usize| {
        let v_ptr = v_slice.as_ptr();
        for i in 0..count {
            let s_idx = key_base + i - lo;
            let rp = unsafe { v_ptr.add(i * D) };
            let v0 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) });
            let v1 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) });
            let v2 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) });
            let v3 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) });
            let v4 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(64).cast()) });
            let v5 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(80).cast()) });
            let v6 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(96).cast()) });
            let v7 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(112).cast()) });
            for g in 0..group {
                let p = scores[g * span + s_idx];
                if p != 0.0 {
                    let vp = _mm512_set1_ps(p);
                    let op = o_buf[g].as_mut_ptr();
                    unsafe {
                        _mm512_storeu_ps(op, _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(op)));
                        _mm512_storeu_ps(
                            op.add(16),
                            _mm512_fmadd_ps(vp, v1, _mm512_loadu_ps(op.add(16))),
                        );
                        _mm512_storeu_ps(
                            op.add(32),
                            _mm512_fmadd_ps(vp, v2, _mm512_loadu_ps(op.add(32))),
                        );
                        _mm512_storeu_ps(
                            op.add(48),
                            _mm512_fmadd_ps(vp, v3, _mm512_loadu_ps(op.add(48))),
                        );
                        _mm512_storeu_ps(
                            op.add(64),
                            _mm512_fmadd_ps(vp, v4, _mm512_loadu_ps(op.add(64))),
                        );
                        _mm512_storeu_ps(
                            op.add(80),
                            _mm512_fmadd_ps(vp, v5, _mm512_loadu_ps(op.add(80))),
                        );
                        _mm512_storeu_ps(
                            op.add(96),
                            _mm512_fmadd_ps(vp, v6, _mm512_loadu_ps(op.add(96))),
                        );
                        _mm512_storeu_ps(
                            op.add(112),
                            _mm512_fmadd_ps(vp, v7, _mm512_loadu_ps(op.add(112))),
                        );
                    }
                }
            }
        }
    };
    if let Some(vp) = v_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        acc_v_segment(&vp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(vc) = v_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        acc_v_segment(&vc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }

    for (g, o_row) in o_buf.iter().enumerate().take(group) {
        let off = t.y_row_offset(batch, first_head + g, 0, D);
        unsafe { std::ptr::copy_nonoverlapping(o_row.as_ptr(), out_base.add(off), D) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gqa_decode_f32_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    out_base: *mut f32,
) {
    use std::arch::x86_64::*;
    let d = t.k.shape()[3];
    debug_assert!(d > 0 && d <= 256 && d.is_multiple_of(16) && (1..=8).contains(&group));
    let span = hi.saturating_sub(lo);
    let first_head = kv_head * group;
    if span == 0 {
        for g in 0..group {
            let off = t.y_row_offset(batch, first_head + g, 0, d);
            unsafe { std::slice::from_raw_parts_mut(out_base.add(off), d).fill(0.0) };
        }
        return;
    }
    let Some(k_slices) = t.k.f32_head_slices(batch, kv_head) else {
        return;
    };
    let Some(v_slices) = t.v.f32_head_slices(batch, kv_head) else {
        return;
    };
    let past_seq = t.k.past_seq();
    let chunks = d / 16;
    let vscale = _mm512_set1_ps(operand_scale);
    let mut q_scaled = [[0.0f32; 256]; 8];
    for (g, q_row) in q_scaled.iter_mut().enumerate().take(group) {
        let q_off = t.q_row_offset(batch, first_head + g, 0, d);
        let qp = unsafe { t.q.as_ptr().add(q_off) };
        let dst = q_row.as_mut_ptr();
        for c in 0..chunks {
            unsafe {
                _mm512_storeu_ps(
                    dst.add(c * 16),
                    _mm512_mul_ps(_mm512_loadu_ps(qp.add(c * 16)), vscale),
                );
            }
        }
    }
    let mut scores_stack = [std::mem::MaybeUninit::<f32>::uninit(); 8 * 512];
    let mut scores_heap = Vec::new();
    let scores_ptr: *mut f32 = if group * span <= scores_stack.len() {
        scores_stack.as_mut_ptr().cast::<f32>()
    } else {
        scores_heap.resize(group * span, 0.0);
        scores_heap.as_mut_ptr()
    };

    let dot_k_segment = |k_slice: &[f32], key_base: usize, count: usize| {
        let k_ptr = k_slice.as_ptr();
        for i in 0..count {
            let rp = unsafe { k_ptr.add(i * d) };
            let s_idx = key_base + i - lo;
            for (g, q_row) in q_scaled.iter().enumerate().take(group) {
                let qp = q_row.as_ptr();
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut c = 0usize;
                while c + 2 <= chunks {
                    let k0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(rp.add(c * 16)) }, vscale);
                    let k1 =
                        _mm512_mul_ps(unsafe { _mm512_loadu_ps(rp.add((c + 1) * 16)) }, vscale);
                    a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(c * 16)) }, k0, a0);
                    a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add((c + 1) * 16)) }, k1, a1);
                    c += 2;
                }
                if c < chunks {
                    let k0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(rp.add(c * 16)) }, vscale);
                    a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(c * 16)) }, k0, a0);
                }
                unsafe {
                    scores_ptr
                        .add(g * span + s_idx)
                        .write(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
                }
            }
        }
    };
    if let Some(kp) = k_slices.past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        dot_k_segment(&kp[lo * d..p_hi * d], lo, p_hi - lo);
    }
    if let Some(kc) = k_slices.cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        dot_k_segment(&kc[c_off * d..(hi - past_seq) * d], c_lo, hi - c_lo);
    }
    // SAFETY: `dot_k_segment` initialized every element in `0..group * span`.
    let scores = unsafe { std::slice::from_raw_parts_mut(scores_ptr, group * span) };

    for g in 0..group {
        unsafe { softmax_in_place_avx512(&mut scores[g * span..(g + 1) * span]) };
    }

    let mut o_buf = [[0.0f32; 256]; 8];
    let mut acc_v_segment = |v_slice: &[f32], key_base: usize, count: usize| {
        let v_ptr = v_slice.as_ptr();
        for i in 0..count {
            let s_idx = key_base + i - lo;
            let rp = unsafe { v_ptr.add(i * d) };
            for (g, o_row) in o_buf.iter_mut().enumerate().take(group) {
                let p = scores[g * span + s_idx];
                if p != 0.0 {
                    let vp = _mm512_set1_ps(p);
                    let op = o_row.as_mut_ptr();
                    for c in 0..chunks {
                        unsafe {
                            let v_vec = _mm512_loadu_ps(rp.add(c * 16));
                            _mm512_storeu_ps(
                                op.add(c * 16),
                                _mm512_fmadd_ps(vp, v_vec, _mm512_loadu_ps(op.add(c * 16))),
                            );
                        }
                    }
                }
            }
        }
    };
    if let Some(vp) = v_slices.past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        acc_v_segment(&vp[lo * d..p_hi * d], lo, p_hi - lo);
    }
    if let Some(vc) = v_slices.cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        acc_v_segment(&vc[c_off * d..(hi - past_seq) * d], c_lo, hi - c_lo);
    }
    for (g, o_row) in o_buf.iter().enumerate().take(group) {
        let off = t.y_row_offset(batch, first_head + g, 0, d);
        unsafe { std::ptr::copy_nonoverlapping(o_row.as_ptr(), out_base.add(off), d) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gqa_decode_f16_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    out_base: *mut f32,
) -> bool {
    let [_, _, _, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    if group == 0 || group > 8 || head_size != v_head_size || (head_size != 64 && head_size != 128)
    {
        return false;
    }
    let Some(k_slices) = t.k.f16_head_slices(batch, kv_head) else {
        return false;
    };
    let Some(v_slices) = t.v.f16_head_slices(batch, kv_head) else {
        return false;
    };
    if head_size == 64 {
        unsafe {
            run_gqa_decode_d64_f16_avx512(
                t,
                batch,
                kv_head,
                group,
                lo,
                hi,
                operand_scale,
                k_slices.past,
                k_slices.cur,
                v_slices.past,
                v_slices.cur,
                out_base,
            );
        }
    } else {
        unsafe {
            run_gqa_decode_d128_f16_avx512(
                t,
                batch,
                kv_head,
                group,
                lo,
                hi,
                operand_scale,
                k_slices.past,
                k_slices.cur,
                v_slices.past,
                v_slices.cur,
                out_base,
            );
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn softmax_in_place_avx512(scores: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = scores.len();
    if n == 0 {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    let mut has_nan = false;
    let mut i = 0usize;
    let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut nan_acc = _mm512_setzero_ps();
    unsafe {
        while i + 16 <= n {
            let v = _mm512_loadu_ps(scores.as_ptr().add(i));
            vmax = _mm512_max_ps(vmax, v);
            nan_acc = _mm512_add_ps(nan_acc, _mm512_sub_ps(v, v));
            i += 16;
        }
    }
    if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(nan_acc, nan_acc) != 0 {
        has_nan = true;
    }
    max = max.max(_mm512_reduce_max_ps(vmax));
    while i < n {
        let s = scores[i];
        if s.is_nan() {
            has_nan = true;
            break;
        }
        if s > max {
            max = s;
        }
        i += 1;
    }
    if has_nan || !max.is_finite() {
        softmax_in_place(scores, SoftmaxExp::F32);
        return;
    }
    let sum = unsafe { exp_sub_max_sum_avx512(scores, max) };
    let inv = 1.0 / sum;
    let vinv = _mm512_set1_ps(inv);
    let mut j = 0usize;
    unsafe {
        while j + 16 <= n {
            let p = _mm512_mul_ps(_mm512_loadu_ps(scores.as_ptr().add(j)), vinv);
            _mm512_storeu_ps(scores.as_mut_ptr().add(j), p);
            j += 16;
        }
    }
    while j < n {
        scores[j] *= inv;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_flash_tiles_f16_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    batch: usize,
    kv_head: usize,
    group: usize,
    group_rows: usize,
    mut r: usize,
    seg_end: usize,
    out_base: *mut f32,
    bounds: &[(usize, usize)],
    post_scale: f32,
    operand_scale: f32,
    has_bias: bool,
    simple_score: bool,
) -> usize {
    use std::arch::x86_64::*;
    const BQ: usize = 16;
    const BK: usize = 64;
    let [_, _, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let out_row_mut = |batch: usize, head: usize, query: usize| -> &mut [f32] {
        let off = t.y_row_offset(batch, head, query, v_head_size);
        // SAFETY: `r..seg_end` owns strictly disjoint `(batch, head, query)` rows in `out_base`.
        unsafe { std::slice::from_raw_parts_mut(out_base.add(off), v_head_size) }
    };

    let mut flash_q_stack = [0.0f32; BQ * 128];
    let mut flash_k_stack = [0.0f32; BK * 128];
    let mut flash_v_stack = [0.0f32; BK * 128];
    let mut flash_o_stack = [0.0f32; BQ * 128];
    let mut flash_q_heap = Vec::new();
    let mut flash_k_heap = Vec::new();
    let mut flash_v_heap = Vec::new();
    let mut flash_o_heap = Vec::new();
    let flash_q: &mut [f32] = if BQ * head_size <= flash_q_stack.len() {
        &mut flash_q_stack[..BQ * head_size]
    } else {
        flash_q_heap.resize(BQ * head_size, 0.0);
        &mut flash_q_heap
    };
    let flash_k: &mut [f32] = if BK * head_size <= flash_k_stack.len() {
        &mut flash_k_stack[..BK * head_size]
    } else {
        flash_k_heap.resize(BK * head_size, 0.0);
        &mut flash_k_heap
    };
    let flash_v: &mut [f32] = if BK * v_head_size <= flash_v_stack.len() {
        &mut flash_v_stack[..BK * v_head_size]
    } else {
        flash_v_heap.resize(BK * v_head_size, 0.0);
        &mut flash_v_heap
    };
    let flash_o: &mut [f32] = if BQ * v_head_size <= flash_o_stack.len() {
        &mut flash_o_stack[..BQ * v_head_size]
    } else {
        flash_o_heap.resize(BQ * v_head_size, 0.0);
        &mut flash_o_heap
    };

    let vscale = _mm512_set1_ps(operand_scale);
    while r + BQ <= seg_end {
        let mut r_bounds = [(0usize, 0usize); BQ];
        let mut r_heads = [0usize; BQ];
        let mut r_queries = [0usize; BQ];
        let mut b_lo = kv_seq;
        let mut b_hi = 0usize;
        for qi in 0..BQ {
            let in_group = (r + qi) % group_rows;
            let head = kv_head * group + in_group / t.q_seq;
            let query = in_group % t.q_seq;
            r_heads[qi] = head;
            r_queries[qi] = query;
            let (lo, hi) = if bounds.is_empty() {
                (0, kv_seq)
            } else {
                bounds[batch * t.q_seq + query]
            };
            r_bounds[qi] = (lo, hi);
            if lo < hi {
                b_lo = b_lo.min(lo);
                b_hi = b_hi.max(hi);
            }
            let q_off = t.q_row_offset(batch, head, query, head_size);
            let dst = &mut flash_q[qi * head_size..(qi + 1) * head_size];
            for col in 0..head_size {
                dst[col] = t.q[q_off + col] * operand_scale;
            }
        }
        if b_lo >= b_hi {
            for qi in 0..BQ {
                out_row_mut(batch, r_heads[qi], r_queries[qi]).fill(0.0);
            }
            r += BQ;
            continue;
        }
        flash_o.fill(0.0);
        let mut m_vec = [f32::NEG_INFINITY; BQ];
        let mut l_vec = [0.0f32; BQ];
        let mut s_tile = [[0.0f32; BK]; BQ];

        let mut k_start = b_lo;
        let mut fell_back_nonfinite_v = false;
        while k_start < b_hi {
            let tk = (b_hi - k_start).min(BK);
            // Widen K tile F16 -> F32 (scaled) once for all 16 queries.
            for ki in 0..tk {
                let k_f16 =
                    t.k.f16_row(batch, kv_head, k_start + ki)
                        .expect("f16 K cache");
                let dst = unsafe { flash_k.as_mut_ptr().add(ki * head_size) };
                let mut d = 0usize;
                while d < head_size {
                    unsafe {
                        let kv = _mm512_mul_ps(
                            _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(d).cast())),
                            vscale,
                        );
                        _mm512_storeu_ps(dst.add(d), kv);
                    }
                    d += 16;
                }
            }

            // 4×4 AVX-512 FMA QK^T over `flash_q[16 × D] × flash_k[tk × D]^T`.
            for qb in (0..BQ).step_by(4) {
                let q_ptr = unsafe { flash_q.as_ptr().add(qb * head_size) };
                let mut kb = 0usize;
                while kb + 4 <= tk {
                    let k_ptr = unsafe { flash_k.as_ptr().add(kb * head_size) };
                    let blk = unsafe { qk_4x4_f32_avx512(q_ptr, k_ptr, head_size) };
                    for qi in 0..4 {
                        s_tile[qb + qi][kb] = blk[qi][0];
                        s_tile[qb + qi][kb + 1] = blk[qi][1];
                        s_tile[qb + qi][kb + 2] = blk[qi][2];
                        s_tile[qb + qi][kb + 3] = blk[qi][3];
                    }
                    kb += 4;
                }
                while kb < tk {
                    let k_ptr = unsafe { flash_k.as_ptr().add(kb * head_size) };
                    for qi in 0..4 {
                        let qp = unsafe { q_ptr.add(qi * head_size) };
                        let mut acc = _mm512_setzero_ps();
                        let mut d = 0usize;
                        while d < head_size {
                            unsafe {
                                acc = _mm512_fmadd_ps(
                                    _mm512_loadu_ps(qp.add(d)),
                                    _mm512_loadu_ps(k_ptr.add(d)),
                                    acc,
                                );
                            }
                            d += 16;
                        }
                        s_tile[qb + qi][kb] = _mm512_reduce_add_ps(acc);
                    }
                    kb += 1;
                }
            }

            // Online softmax over `0..tk` per query.
            let mut any_nonzero = false;
            for qi in 0..BQ {
                let (lo, hi) = r_bounds[qi];
                let row_s = &mut s_tile[qi][..tk];
                let mut tile_max = f32::NEG_INFINITY;
                let causal_limit = cfg.past_seq.saturating_add(r_queries[qi]);
                for (ki, slot) in row_s.iter_mut().enumerate().take(tk) {
                    let key = k_start + ki;
                    if key < lo || key >= hi {
                        *slot = f32::NEG_INFINITY;
                        continue;
                    }
                    let score = if simple_score {
                        *slot
                    } else {
                        let mut sc = *slot * post_scale;
                        if let Some(softcap) = cfg.softcap {
                            sc = softcap * (sc / softcap).tanh();
                        }
                        if has_bias {
                            sc += bias.at(batch, r_heads[qi], r_queries[qi], key);
                        }
                        if cfg.causal && key > causal_limit {
                            sc = cfg.causal_fill;
                        }
                        sc
                    };
                    if score.is_nan() {
                        tile_max = f32::NAN;
                        *slot = score;
                        continue;
                    }
                    if !tile_max.is_nan() && score > tile_max {
                        tile_max = score;
                    }
                    *slot = score;
                }
                if tile_max == f32::NEG_INFINITY {
                    row_s.fill(0.0);
                    continue;
                }
                if !tile_max.is_finite() {
                    m_vec[qi] = f32::NAN;
                    row_s.fill(0.0);
                    continue;
                }
                if m_vec[qi].is_nan() {
                    row_s.fill(0.0);
                    continue;
                }
                let m_prev = m_vec[qi];
                let m_new = m_prev.max(tile_max);
                if m_prev.is_finite() && m_new > m_prev {
                    let alpha = (m_prev - m_new).exp();
                    l_vec[qi] *= alpha;
                    let o_row = &mut flash_o[qi * v_head_size..(qi + 1) * v_head_size];
                    let va = _mm512_set1_ps(alpha);
                    let mut d = 0usize;
                    while d < v_head_size {
                        unsafe {
                            let ov = _mm512_mul_ps(_mm512_loadu_ps(o_row.as_ptr().add(d)), va);
                            _mm512_storeu_ps(o_row.as_mut_ptr().add(d), ov);
                        }
                        d += 16;
                    }
                }
                let tile_sum = unsafe { exp_sub_max_sum_avx512(row_s, m_new) };
                m_vec[qi] = m_new;
                l_vec[qi] += tile_sum;
                if tile_sum != 0.0 {
                    any_nonzero = true;
                }
            }

            if any_nonzero {
                // Widen V tile F16 -> F32 once for all 16 queries, while
                // checking for any NaN/Inf (`v - v` is NaN iff non-finite).
                let mut bad = _mm512_setzero_ps();
                for ki in 0..tk {
                    let v_f16 =
                        t.v.f16_row(batch, kv_head, k_start + ki)
                            .expect("f16 V cache");
                    let dst = unsafe { flash_v.as_mut_ptr().add(ki * v_head_size) };
                    let mut d = 0usize;
                    while d < v_head_size {
                        unsafe {
                            let vv =
                                _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(d).cast()));
                            bad = _mm512_add_ps(bad, _mm512_sub_ps(vv, vv));
                            _mm512_storeu_ps(dst.add(d), vv);
                        }
                        d += 16;
                    }
                }
                let has_non_finite_v = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(bad, bad) != 0;

                if has_non_finite_v {
                    // Fall back to exact two-pass softmax + `if p != 0.0`
                    // isolation for this 16-query block so neither
                    // within-tile nor cross-tile `0 * Inf` rescaling can
                    // diverge from the global-softmax reference.
                    fell_back_nonfinite_v = true;
                    break;
                }
                if v_head_size == 128 {
                    for qb in (0..BQ).step_by(2) {
                        let (o0, o1) = flash_o[qb * 128..(qb + 2) * 128].split_at_mut(128);
                        unsafe {
                            pv_2x128_f32_avx512(
                                o0,
                                o1,
                                &s_tile[qb][..tk],
                                &s_tile[qb + 1][..tk],
                                flash_v,
                                tk,
                            );
                        }
                    }
                } else if v_head_size == 64 {
                    for qb in (0..BQ).step_by(4) {
                        unsafe {
                            pv_4x64_f32_avx512(
                                &mut flash_o[qb * 64..(qb + 4) * 64],
                                &s_tile[qb][..tk],
                                &s_tile[qb + 1][..tk],
                                &s_tile[qb + 2][..tk],
                                &s_tile[qb + 3][..tk],
                                flash_v,
                                tk,
                            );
                        }
                    }
                } else {
                    for qi in 0..BQ {
                        let o_row = &mut flash_o[qi * v_head_size..(qi + 1) * v_head_size];
                        for (ki, &p) in s_tile[qi].iter().enumerate().take(tk) {
                            if p != 0.0 {
                                let vp = _mm512_set1_ps(p);
                                let v_row = unsafe { flash_v.as_ptr().add(ki * v_head_size) };
                                let mut d = 0usize;
                                while d < v_head_size {
                                    unsafe {
                                        let ov = _mm512_fmadd_ps(
                                            vp,
                                            _mm512_loadu_ps(v_row.add(d)),
                                            _mm512_loadu_ps(o_row.as_ptr().add(d)),
                                        );
                                        _mm512_storeu_ps(o_row.as_mut_ptr().add(d), ov);
                                    }
                                    d += 16;
                                }
                            }
                        }
                    }
                }
            }

            k_start += tk;
        }

        if fell_back_nonfinite_v {
            // Leave `r` unchanged so the exact two-pass 4-row loop computes
            // this 16-query block with global normalization.
            break;
        }

        // Finalize `O / l` into `output`.
        for qi in 0..BQ {
            let dst = out_row_mut(batch, r_heads[qi], r_queries[qi]);
            if m_vec[qi].is_nan() {
                dst.fill(f32::NAN);
            } else if l_vec[qi] > 0.0 && l_vec[qi].is_finite() {
                let inv_l = _mm512_set1_ps(1.0 / l_vec[qi]);
                let src = &flash_o[qi * v_head_size..(qi + 1) * v_head_size];
                let mut d = 0usize;
                while d < v_head_size {
                    unsafe {
                        _mm512_storeu_ps(
                            dst.as_mut_ptr().add(d),
                            _mm512_mul_ps(_mm512_loadu_ps(src.as_ptr().add(d)), inv_l),
                        );
                    }
                    d += 16;
                }
            } else {
                dst.fill(0.0);
            }
        }
        r += BQ;
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
unsafe fn run_range_f16_direct_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    range: std::ops::Range<usize>,
    out_base: *mut f32,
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
    let out_row_mut = |batch: usize, head: usize, query: usize| -> &mut [f32] {
        let off = t.y_row_offset(batch, head, query, v_head_size);
        // SAFETY: `range` owns strictly disjoint `(batch, head, query)` rows in `out_base`.
        unsafe { std::slice::from_raw_parts_mut(out_base.add(off), v_head_size) }
    };

    const BQ: usize = 16;
    let can_flash_tile = head_size > 0
        && v_head_size > 0
        && head_size <= 256
        && v_head_size <= 256
        && head_size.is_multiple_of(16)
        && v_head_size.is_multiple_of(16)
        && kv_seq >= 32;

    let mut q_stack = [0.0f32; 4 * 128];
    let mut q_heap = Vec::new();
    let q_scaled: &mut [f32] = if 4 * head_size <= q_stack.len() {
        &mut q_stack[..4 * head_size]
    } else {
        q_heap.resize(4 * head_size, 0.0);
        &mut q_heap
    };
    let mut scores_stack = [0.0f32; 4 * 256];
    let mut scores_heap = Vec::new();

    let mut seg_start = range.start;
    while seg_start < range.end {
        let index = seg_start / group_rows;
        let seg_end = range.end.min((index + 1) * group_rows);
        let batch = index / kv_heads;
        let kv_head = index % kv_heads;

        let mut r = seg_start;
        if t.q_seq == 1
            && simple_score
            && seg_start == index * group_rows
            && seg_end == (index + 1) * group_rows
            && (2..=8).contains(&group)
        {
            let (lo, hi) = if bounds.is_empty() {
                (0, kv_seq)
            } else {
                bounds[batch]
            };
            if unsafe {
                run_gqa_decode_f16_avx512(t, batch, kv_head, group, lo, hi, operand_scale, out_base)
            } {
                seg_start = seg_end;
                continue;
            }
        }
        if can_flash_tile && r + BQ <= seg_end {
            r = unsafe {
                run_flash_tiles_f16_avx512(
                    t,
                    cfg,
                    bias,
                    batch,
                    kv_head,
                    group,
                    group_rows,
                    r,
                    seg_end,
                    out_base,
                    bounds,
                    post_scale,
                    operand_scale,
                    has_bias,
                    simple_score,
                )
            };
        }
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
                let q_off = t.q_row_offset(batch, head, query, head_size);
                let dst = &mut q_scaled[i * head_size..(i + 1) * head_size];
                for col in 0..head_size {
                    dst[col] = t.q[q_off + col] * operand_scale;
                }
            }
            let b_span = b_hi.saturating_sub(b_lo);
            if b_span == 0 {
                for i in 0..4 {
                    out_row_mut(batch, r_heads[i], r_queries[i]).fill(0.0);
                }
                r += 4;
                continue;
            }
            let scores: &mut [f32] = if 4 * b_span <= scores_stack.len() {
                &mut scores_stack[..4 * b_span]
            } else {
                scores_heap.resize(4 * b_span, 0.0);
                &mut scores_heap
            };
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
                    let dots =
                        unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
                    let idx = key - b_lo;
                    s0[idx] = dots[0];
                    s1[idx] = dots[1];
                    s2[idx] = dots[2];
                    s3[idx] = dots[3];
                }
            } else {
                for key in b_lo..b_hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let dots =
                        unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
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
                    unsafe { softmax_in_place_avx512(&mut score_rows[i][lo - b_lo..hi - b_lo]) };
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
            // SAFETY: the 4 `(batch, r_heads[i], r_queries[i])` rows are strictly distinct
            // consecutive entries in `range`, so their output slices do not alias.
            let (o0, o1, o2, o3) = unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[0], r_queries[0], v_head_size)),
                        v_head_size,
                    ),
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[1], r_queries[1], v_head_size)),
                        v_head_size,
                    ),
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[2], r_queries[2], v_head_size)),
                        v_head_size,
                    ),
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[3], r_queries[3], v_head_size)),
                        v_head_size,
                    ),
                )
            };
            o0.fill(0.0);
            o1.fill(0.0);
            o2.fill(0.0);
            o3.fill(0.0);
            for key in b_lo..b_hi {
                let idx = key - b_lo;
                let p = [s0[idx], s1[idx], s2[idx], s3[idx]];
                if p[0] != 0.0 && p[1] != 0.0 && p[2] != 0.0 && p[3] != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    unsafe { axpy4_f32_f16_avx512(o0, o1, o2, o3, p, v_f16) };
                } else if p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0 || p[3] != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    if p[0] != 0.0 {
                        unsafe { axpy_f32_f16_avx512(o0, p[0], v_f16) };
                    }
                    if p[1] != 0.0 {
                        unsafe { axpy_f32_f16_avx512(o1, p[1], v_f16) };
                    }
                    if p[2] != 0.0 {
                        unsafe { axpy_f32_f16_avx512(o2, p[2], v_f16) };
                    }
                    if p[3] != 0.0 {
                        unsafe { axpy_f32_f16_avx512(o3, p[3], v_f16) };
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
            let out_row = out_row_mut(batch, head, query);
            out_row.fill(0.0);
            if span == 0 {
                continue;
            }
            let q_off = t.q_row_offset(batch, head, query, head_size);
            for col in 0..head_size {
                q_scaled[col] = t.q[q_off + col] * operand_scale;
            }
            let q_row = &q_scaled[..head_size];
            let scores: &mut [f32] = if span <= scores_stack.len() {
                &mut scores_stack[..span]
            } else {
                scores_heap.resize(span, 0.0);
                &mut scores_heap
            };
            if simple_score {
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    scores[key - lo] =
                        unsafe { dot_f32_f16_scaled_avx512(q_row, k_f16, operand_scale) };
                }
            } else {
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let mut score =
                        unsafe { dot_f32_f16_scaled_avx512(q_row, k_f16, operand_scale) }
                            * post_scale;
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
            unsafe { softmax_in_place_avx512(&mut scores[..span]) };
            for key in lo..hi {
                let prob = scores[key - lo];
                if prob != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    unsafe { axpy_f32_f16_avx512(out_row, prob, v_f16) };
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
        for (heads, kv_heads, dim, past_seq) in
            [(14usize, 2usize, 64usize, 103usize), (16, 4, 128, 71)]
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
                super::super::sdpa_f32_windowed(
                    &reference,
                    &cfg,
                    &bias,
                    &mut expected,
                    None,
                    &bounds,
                );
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
}
