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
pub(super) fn dispatch_parallel_tasks<F>(count: usize, body: F)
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
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod avx512_gqa_decode;
#[cfg(target_arch = "x86_64")]
mod avx512_tiled;
#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86_64")]
use self::avx2::run_range_f16_direct;
#[cfg(target_arch = "x86_64")]
use self::avx512::run_range_f16_direct_avx512;
#[cfg(target_arch = "x86_64")]
use self::avx512_gqa_decode::{run_gqa_decode_f16_avx512, run_gqa_decode_f32_avx512};
#[cfg(target_arch = "x86_64")]
use self::avx512_tiled::{run_f16_decode_split_kv_avx512, run_f16_gqa_prefill_outer_avx512};
