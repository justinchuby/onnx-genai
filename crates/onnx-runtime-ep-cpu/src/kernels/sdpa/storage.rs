use onnx_runtime_ep_api::{EpError, Result};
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

fn round_compute(values: &mut [f32], bits: &mut Vec<u16>, precision: KvComputePrecision) {
    match precision {
        KvComputePrecision::Float16 => {
            bits.resize(values.len(), 0);
            narrow_f16_slice_into(values, bits);
            widen_f16_slice_into(bits, values);
        }
        KvComputePrecision::BFloat16 => {
            bits.resize(values.len(), 0);
            narrow_bf16_slice_into(values, bits);
            widen_bf16_slice_quieting_into(bits, values);
        }
        KvComputePrecision::Storage | KvComputePrecision::Float32 => {}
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
) -> Result<()> {
    let [batch, kv_heads, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let group_rows = group.checked_mul(t.q_seq).ok_or_else(|| {
        EpError::KernelFailed(
            "StorageAttention: query-group extent overflows addressable storage; reduce query length or head count".into(),
        )
    })?;
    if batch == 0 || group_rows == 0 {
        return Ok(());
    }
    let query_tile = query_rows(head_size, kv_seq, group_rows);
    for (name, rows, width) in [
        ("score", query_tile, kv_seq),
        ("query", query_tile, head_size),
        ("key", tile_rows(head_size).min(kv_seq), head_size),
        ("value", tile_rows(v_head_size).min(kv_seq), v_head_size),
    ] {
        rows.checked_mul(width).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "StorageAttention: {name} scratch extent {rows} x {width} overflows; reduce context or per-head dimensions"
            ))
        })?;
    }
    let group_width = group_rows.checked_mul(v_head_size).ok_or_else(|| {
        EpError::KernelFailed(
            "StorageAttention: grouped output extent overflows; reduce query length or value-head width".into(),
        )
    })?;
    let groups = batch * kv_heads;
    if capture.is_some() || group_width == 0 {
        for index in 0..groups {
            run_group(
                t,
                cfg,
                bias,
                index,
                &mut y[index * group_width..(index + 1) * group_width],
                capture.as_mut(),
                bounds,
            );
        }
        return Ok(());
    }
    let body = |index, output: &mut [f32]| {
        run_group(t, cfg, bias, index, output, None, bounds);
    };
    #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
    {
        let work = group_rows
            .saturating_mul(kv_seq)
            .saturating_mul(head_size.saturating_add(v_head_size));
        if let Some(grain) = super::sdpa_rows_per_task(groups, work) {
            if crate::kernels::matmul_nbits::decode_pool_active() {
                crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
                    y,
                    group_width,
                    groups,
                    body,
                );
            } else {
                crate::task_runtime::chunk_runs_mut(y, group_width, grain, |first, run| {
                    for (offset, output) in run.chunks_mut(group_width).enumerate() {
                        body(first + offset, output);
                    }
                });
            }
            return Ok(());
        }
    }
    for (index, output) in y.chunks_mut(group_width).enumerate() {
        body(index, output);
    }
    Ok(())
}

fn run_group(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    index: usize,
    output: &mut [f32],
    mut capture: Option<&mut QkCapture<'_>>,
    bounds: &[(usize, usize)],
) {
    let [_, kv_heads, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let group_rows = group * t.q_seq;
    let batch = index / kv_heads;
    let kv_head = index % kv_heads;
    let first_head = kv_head * group;
    let query_tile = query_rows(head_size, kv_seq, group_rows);
    let key_tile = tile_rows(head_size);
    let value_tile = tile_rows(v_head_size);
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.),
        ScaleMode::SplitSqrt(scale) => (1., scale.sqrt()),
    };
    let scalar = capture.is_some();
    let mut queries = Vec::new();
    let mut scores = Vec::new();
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut bits = Vec::new();
    output.fill(0.);
    for first in (0..group_rows).step_by(query_tile) {
        let count = query_tile.min(group_rows - first);
        let (lo, hi) = if bounds.is_empty() || scalar {
            (0, kv_seq)
        } else {
            (first..first + count).fold((kv_seq, 0), |(lo, hi), row| {
                let (begin, end) = bounds[batch * t.q_seq + row % t.q_seq];
                (lo.min(begin), hi.max(end))
            })
        };
        let span = hi.saturating_sub(lo);
        queries.resize(count * head_size, 0.);
        for row in 0..count {
            let source = ((batch * t.num_heads + first_head) * t.q_seq + first + row) * head_size;
            for col in 0..head_size {
                queries[row * head_size + col] = t.q[source + col] * operand_scale;
            }
        }
        scores.resize(count * span, 0.);
        for tile in (lo..hi).step_by(key_tile) {
            let width = key_tile.min(hi - tile);
            keys.resize(width * head_size, 0.);
            for token in 0..width {
                t.k.read_row(
                    batch,
                    kv_head,
                    tile + token,
                    &mut keys[token * head_size..(token + 1) * head_size],
                );
            }
            round_compute(&mut keys, &mut bits, t.compute_precision);
            for value in &mut keys {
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
            values.resize(width * v_head_size, 0.);
            for token in 0..width {
                t.v.read_row(
                    batch,
                    kv_head,
                    tile + token,
                    &mut values[token * v_head_size..(token + 1) * v_head_size],
                );
            }
            round_compute(&mut values, &mut bits, t.compute_precision);
            for row in 0..count {
                let out = &mut output[(first + row) * v_head_size..(first + row + 1) * v_head_size];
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
