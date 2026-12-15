use super::*;
use onnx_runtime_session::{PendingHostArray, PendingHostTensor};

/// CPU-owned execution payloads use the actual session domain. CUDA's existing
/// Host staging remains explicitly standalone until its own migration.
pub(crate) fn host_tensors_for_session(
    session: &InferenceSession,
) -> anyhow::Result<onnx_runtime_session::HostTensorAllocator> {
    if session.device_id().is_host_accessible() {
        Ok(session.host_tensor_allocator()?)
    } else {
        Ok(onnx_runtime_session::HostTensorAllocator::standalone())
    }
}
pub(super) fn copy_step_tensor(
    allocator: &onnx_runtime_session::HostTensorAllocator,
    source: &Tensor,
) -> anyhow::Result<Tensor> {
    if source.dtype == DataType::String {
        // Preserve current text operations; admitted text slabs are a later
        // payload migration, not part of this numeric-array capability.
        return Ok(source.try_clone()?);
    }
    anyhow::ensure!(
        source.device().is_host_accessible(),
        "CPU routed input requires explicit Host transfer, got {:?}",
        source.device()
    );
    Ok(allocator.copy_tensor(source)?)
}
pub(super) fn i64_tensor_with(
    allocator: &onnx_runtime_session::HostTensorAllocator,
    shape: Vec<usize>,
    mut value: impl FnMut(usize) -> i64,
) -> anyhow::Result<Tensor> {
    Ok(allocator.fill(DataType::Int64, shape, |bytes| {
        for (index, target) in bytes.chunks_exact_mut(8).enumerate() {
            target.copy_from_slice(&value(index).to_le_bytes());
        }
        Ok(())
    })?)
}

/// Coordinates keep the graph's declared integer dtype. Validate the range
/// before allocating backing, never narrow by wrapping or truncation.
pub(super) fn position_tensor_with(
    allocator: &onnx_runtime_session::HostTensorAllocator,
    shape: Vec<usize>,
    dtype: DataType,
    name: &str,
    start: i64,
    end: i64,
    mut value: impl FnMut(usize) -> i64,
) -> anyhow::Result<Tensor> {
    anyhow::ensure!(
        matches!(dtype, DataType::Int32 | DataType::Int64),
        "Native position input '{name}' requires Int32 or Int64, got {dtype:?}; correct the graph dtype"
    );
    anyhow::ensure!(
        dtype != DataType::Int32 || (i32::try_from(start).is_ok() && i32::try_from(end).is_ok()),
        "Native position input '{name}' declared Int32 cannot represent range [{start}, {end}]; require coordinates within [{}, {}] or use an Int64 graph port",
        i32::MIN,
        i32::MAX
    );
    if dtype == DataType::Int64 {
        return i64_tensor_with(allocator, shape, value);
    }
    Ok(allocator.fill(DataType::Int32, shape, |bytes| {
        for (index, target) in bytes.chunks_exact_mut(4).enumerate() {
            let coordinate = value(index);
            let coordinate = i32::try_from(coordinate).with_context(||
                format!("Native position input '{name}' coordinate {coordinate} exceeds Int32; supply checked coordinates"))?;
            target.copy_from_slice(&coordinate.to_le_bytes());
        }
        Ok(())
    })?)
}

fn owned_f32_values(
    tensor: PendingHostTensor,
    allocator: &onnx_runtime_session::HostTensorAllocator,
) -> anyhow::Result<(
    onnx_runtime_session::OwnedHostArray<f32>,
    Option<PendingHostTensor>,
)> {
    anyhow::ensure!(
        tensor.tensor().layout.is_contiguous(&tensor.tensor().shape),
        "Native owned logits require contiguous output storage; gather the declared output layout first"
    );
    if tensor.tensor().dtype == DataType::Float32 {
        return Ok((
            onnx_runtime_session::OwnedHostArray::from_tensor(tensor.publish())?,
            None,
        ));
    }
    anyhow::ensure!(
        matches!(
            tensor.tensor().dtype,
            DataType::Float16 | DataType::BFloat16
        ),
        "native logits must be Float32, Float16, or BFloat16, got {:?}",
        tensor.tensor().dtype
    );
    let count = onnx_runtime_ir::checked_numel(&tensor.tensor().shape)
        .context("native owned logits shape overflows")?;
    let mut output = PendingHostArray::new(allocator.array::<f32>(count)?);
    let source = tensor.tensor().as_bytes();
    for (target, bytes) in output.as_mut_slice().iter_mut().zip(source.chunks_exact(2)) {
        let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        *target = if tensor.tensor().dtype == DataType::Float16 {
            f16_to_f32(bits)
        } else {
            f32::from_bits(u32::from(bits) << 16)
        };
    }
    Ok((output.publish(), Some(tensor)))
}
pub(super) fn extract_owned_logits(
    tensor: Tensor,
    allocator: &onnx_runtime_session::HostTensorAllocator,
) -> anyhow::Result<LogitsBatch> {
    let tensor = PendingHostTensor::new(tensor);
    let (rows, width) = match tensor.tensor().shape.as_slice() {
        [vocab] if *vocab > 0 => (1, *vocab),
        [seq, vocab] if *seq > 0 && *vocab > 0 => (*seq, *vocab),
        [batch, seq, vocab] if *batch > 0 && *seq > 0 && *vocab > 0 => (*seq, *vocab),
        shape => bail!("unsupported logits tensor shape: {shape:?}"),
    };
    let (values, source) = owned_f32_values(tensor, allocator)?;
    let batch = LogitsBatch::from_array(values, rows, width)?;
    // Converted source belongs to this aggregate until geometry publication.
    // The consumed half tensor is private conversion scratch, not a
    // published result; retire its original backing on success too.
    drop(source);
    Ok(batch)
}
pub(super) fn extract_owned_batch_row_logits(
    tensor: Tensor,
    batch: usize,
    allocator: &onnx_runtime_session::HostTensorAllocator,
) -> anyhow::Result<LogitsBatch> {
    let tensor = PendingHostTensor::new(tensor);
    let width = match tensor.tensor().shape.as_slice() {
        [b, seq, vocab] if *b == batch && *seq == 1 && *vocab > 0 => *vocab,
        [b, vocab] if *b == batch && *vocab > 0 => *vocab,
        shape => bail!(
            "unsupported batched logits tensor shape {shape:?} for batch {batch}; expected [{batch}, 1, vocab] or [{batch}, vocab]"
        ),
    };
    let (values, source) = owned_f32_values(tensor, allocator)?;
    let batch = LogitsBatch::from_array(values, batch, width)?;
    // Converted source belongs to this aggregate until geometry publication.
    // The consumed half tensor is private conversion scratch, not a
    // published result; retire its original backing on success too.
    drop(source);
    Ok(batch)
}

pub(crate) fn extract_logits(tensor: &Tensor) -> anyhow::Result<Vec<Vec<f32>>> {
    let values = tensor_to_f32(tensor)?;
    match tensor.shape.as_slice() {
        [vocab] if *vocab > 0 => Ok(vec![values]),
        [seq, vocab] if *seq > 0 && *vocab > 0 => Ok(values
            .chunks(*vocab)
            .take(*seq)
            .map(<[f32]>::to_vec)
            .collect()),
        [batch, seq, vocab] if *batch > 0 && *seq > 0 && *vocab > 0 => Ok(values
            .chunks(*vocab)
            .take(*seq)
            .map(<[f32]>::to_vec)
            .collect()),
        shape => bail!("unsupported logits tensor shape: {shape:?}"),
    }
}

/// Extract per-*row* logits from a batched single-token forward whose logits
/// tensor is `[batch, 1, vocab]` (batch axis leading, query-seq collapsed to 1),
/// returning one `[vocab]` vector per batch row. Unlike [`extract_logits`],
/// which interprets a rank-3 tensor as `[1, seq, vocab]` and keeps the query-seq
/// rows of a single sequence, this keeps every batch row — the stage 2a
/// batch-N fused-forward result shape.
pub(crate) fn extract_batch_row_logits(
    tensor: &Tensor,
    batch: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let values = tensor_to_f32(tensor)?;
    let vocab = match tensor.shape.as_slice() {
        [b, seq, vocab] if *b == batch && *seq == 1 && *vocab > 0 => *vocab,
        [b, vocab] if *b == batch && *vocab > 0 => *vocab,
        shape => bail!(
            "unsupported batched logits tensor shape {shape:?} for batch {batch}; expected [{batch}, 1, vocab] or [{batch}, vocab]"
        ),
    };
    if values.len() < batch * vocab {
        bail!(
            "batched logits tensor {:?} yielded {} values, need {}",
            tensor.shape,
            values.len(),
            batch * vocab
        );
    }
    Ok(values
        .chunks(vocab)
        .take(batch)
        .map(<[f32]>::to_vec)
        .collect())
}

pub(crate) fn argmax_logits_tensor(tensor: &Tensor) -> anyhow::Result<TokenId> {
    let (value_count, vocab) = match tensor.shape.as_slice() {
        [vocab] if *vocab > 0 => (*vocab, *vocab),
        [seq, vocab] if *seq > 0 && *vocab > 0 => (seq * vocab, *vocab),
        [batch, seq, vocab] if *batch > 0 && *seq > 0 && *vocab > 0 => (seq * vocab, *vocab),
        shape => bail!("unsupported logits tensor shape: {shape:?}"),
    };
    let row_start = value_count - vocab;
    let mut best = f32::NEG_INFINITY;
    let mut best_index = 0;
    let mut seen = 0;
    let mut visit = |value: f32| -> anyhow::Result<()> {
        if !value.is_finite() {
            bail!("native decoder produced non-finite logits");
        }
        if seen >= row_start && value > best {
            best = value;
            best_index = seen - row_start;
        }
        seen += 1;
        Ok(())
    };
    match tensor.dtype {
        DataType::Float32 => {
            if let Some(values) = tensor.try_as_slice_f32() {
                if values.len() < value_count {
                    bail!(
                        "native logits tensor shape {:?} requires {value_count} values, but only {} were readable",
                        tensor.shape,
                        values.len()
                    );
                }
                if row_start > 0 && values[..row_start].iter().any(|value| !value.is_finite()) {
                    bail!("native decoder produced non-finite logits");
                }
                let row = &values[row_start..value_count];
                // Single-pass 4-way unrolled finiteness check + argmax so greedy
                // decode touches the 1 MiB vocab slice once instead of twice.
                let mut b0 = f32::NEG_INFINITY;
                let mut b1 = f32::NEG_INFINITY;
                let mut b2 = f32::NEG_INFINITY;
                let mut b3 = f32::NEG_INFINITY;
                let mut i0 = 0usize;
                let mut i1 = 0usize;
                let mut i2 = 0usize;
                let mut i3 = 0usize;
                let mut non_finite = false;
                let chunks = row.chunks_exact(4);
                let rem = chunks.remainder();
                for (ci, chunk) in chunks.enumerate() {
                    let base = ci * 4;
                    let v0 = chunk[0];
                    let v1 = chunk[1];
                    let v2 = chunk[2];
                    let v3 = chunk[3];
                    non_finite |=
                        !(v0.is_finite() & v1.is_finite() & v2.is_finite() & v3.is_finite());
                    if v0 > b0 {
                        b0 = v0;
                        i0 = base;
                    }
                    if v1 > b1 {
                        b1 = v1;
                        i1 = base + 1;
                    }
                    if v2 > b2 {
                        b2 = v2;
                        i2 = base + 2;
                    }
                    if v3 > b3 {
                        b3 = v3;
                        i3 = base + 3;
                    }
                }
                let rem_base = row.len() - rem.len();
                let mut best_val = b0;
                let mut best_idx = i0;
                for (val, idx) in [(b1, i1), (b2, i2), (b3, i3)] {
                    if val > best_val || (val == best_val && idx < best_idx) {
                        best_val = val;
                        best_idx = idx;
                    }
                }
                for (offset, &val) in rem.iter().enumerate() {
                    non_finite |= !val.is_finite();
                    if val > best_val {
                        best_val = val;
                        best_idx = rem_base + offset;
                    }
                }
                if non_finite {
                    bail!("native decoder produced non-finite logits");
                }
                return Ok(best_idx as TokenId);
            }
            for bytes in tensor
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .take(value_count)
            {
                visit(f32::from_le_bytes(*bytes))?;
            }
        }
        DataType::Float16 => {
            if let Some(bits) = tensor.try_as_slice_u16() {
                use half::slice::HalfBitsSliceExt;
                let halves: &[half::f16] = bits.reinterpret_cast();
                return argmax_finite_half_values(halves, value_count, row_start)
                    .map(|index| index as TokenId);
            }
            for bytes in tensor
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .take(value_count)
            {
                visit(f16_to_f32(u16::from_le_bytes(*bytes)))?;
            }
        }
        DataType::BFloat16 => {
            if let Some(bits) = tensor.try_as_slice_u16() {
                use half::slice::HalfBitsSliceExt;
                let halves: &[half::bf16] = bits.reinterpret_cast();
                return argmax_finite_half_values(halves, value_count, row_start)
                    .map(|index| index as TokenId);
            }
            for bytes in tensor
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .take(value_count)
            {
                visit(f32::from_bits(u32::from(u16::from_le_bytes(*bytes)) << 16))?;
            }
        }
        dtype => bail!("native logits must be Float32, Float16, or BFloat16, got {dtype:?}"),
    }
    if seen != value_count {
        bail!(
            "native logits tensor shape {:?} requires {value_count} values, but only {seen} were readable",
            tensor.shape
        );
    }
    Ok(best_index as TokenId)
}

/// Adaptive top-k threshold used for zero-copy single-pass sampling when
/// `top_k == 0` (matching `llama.cpp`'s 256-entry adaptive partial sort).
pub(crate) const MAX_FAST_SAMPLE_TOP_K: usize = 256;

/// Zero-copy single-pass sampler over a logits [`Tensor`] matching BOTH:
/// - `temperature_last == true` (`llama.cpp` / `SamplerSequence::DEFAULT`:
///   `TopK -> TopP -> MinP -> Temperature -> sample_categorical`), and
/// - `temperature_last == false` (`Temperature -> TopK -> TopP -> MinP -> sample_categorical`),
///
/// without allocating a vocabulary-sized copy.
///
/// Supports greedy, bounded `top_k`, and full-vocab `top_k == 0` (via adaptive
/// top-256 partial-sort / `min_p` threshold).
pub(crate) fn supports_fast_sample(_params: &onnx_genai_ort::DeviceSampleParams) -> bool {
    true
}

pub(crate) fn sample_logits_tensor(
    tensor: &Tensor,
    params: &onnx_genai_ort::DeviceSampleParams,
) -> anyhow::Result<TokenId> {
    if params.greedy
        || params.temperature <= 0.0
        || (params.top_k == 1 && (params.temperature_last || params.temperature == 1.0))
    {
        return argmax_logits_tensor(tensor);
    }
    let (value_count, vocab) = match tensor.shape.as_slice() {
        [vocab] if *vocab > 0 => (*vocab, *vocab),
        [seq, vocab] if *seq > 0 && *vocab > 0 => (seq * vocab, *vocab),
        [batch, seq, vocab] if *batch > 0 && *seq > 0 && *vocab > 0 => (seq * vocab, *vocab),
        shape => bail!("unsupported logits tensor shape: {shape:?}"),
    };
    let row_start = value_count - vocab;
    if tensor.dtype == DataType::Float32
        && let Some(values) = tensor.try_as_slice_f32()
    {
        if values.len() < value_count {
            bail!(
                "native logits tensor shape {:?} requires {value_count} values, but only {} were readable",
                tensor.shape,
                values.len()
            );
        }
        let all = &values[..value_count];
        if has_non_finite_slice(all) {
            bail!("native decoder produced non-finite logits");
        }
        return Ok(sample_slice_f32(&all[row_start..], params));
    }
    // Fallback for F16/BF16 or unaligned F32: widen once to f32.
    let mut row = Vec::with_capacity(vocab);
    let mut seen = 0usize;
    let mut push = |v: f32| -> anyhow::Result<()> {
        if !v.is_finite() {
            bail!("native decoder produced non-finite logits");
        }
        if seen >= row_start {
            row.push(v);
        }
        seen += 1;
        Ok(())
    };
    match tensor.dtype {
        DataType::Float32 => {
            for bytes in tensor
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .take(value_count)
            {
                push(f32::from_le_bytes(*bytes))?;
            }
        }
        DataType::Float16 => {
            for bytes in tensor
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .take(value_count)
            {
                push(half::f16::from_le_bytes(*bytes).to_f32())?;
            }
        }
        DataType::BFloat16 => {
            for bytes in tensor
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .take(value_count)
            {
                push(half::bf16::from_le_bytes(*bytes).to_f32())?;
            }
        }
        dtype => bail!("native logits must be Float32, Float16, or BFloat16, got {dtype:?}"),
    }
    if seen != value_count {
        bail!(
            "native logits tensor shape {:?} requires {value_count} values, but only {seen} were readable",
            tensor.shape
        );
    }
    Ok(sample_slice_f32(&row, params))
}

#[inline]
fn has_non_finite_slice(values: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    let (chunks, tail) = values.as_chunks::<8>();
    for chunk in chunks {
        let mut bad = false;
        for &v in chunk {
            bad |= (v.to_bits() & EXP_MASK) == EXP_MASK;
        }
        if bad {
            return true;
        }
    }
    tail.iter().any(|&v| (v.to_bits() & EXP_MASK) == EXP_MASK)
}

#[inline]
fn topk_min_heap_f32(row: &[f32], k: usize, scale: Option<f32>) -> Vec<(f32, usize)> {
    use std::cmp::Ordering;
    #[inline]
    fn worse_than(a: (f32, usize), b: (f32, usize)) -> bool {
        a.0 < b.0 || (a.0 == b.0 && a.1 > b.1)
    }
    #[inline]
    fn sift_down(heap: &mut [(f32, usize)], mut i: usize) {
        let len = heap.len();
        loop {
            let left = i * 2 + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let smallest = if right < len && worse_than(heap[right], heap[left]) {
                right
            } else {
                left
            };
            if worse_than(heap[smallest], heap[i]) {
                heap.swap(i, smallest);
                i = smallest;
            } else {
                break;
            }
        }
    }
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k);
    for (idx, &raw) in row.iter().enumerate().take(k) {
        let v = match scale {
            Some(t) => raw / t,
            None => raw,
        };
        heap.push((v, idx));
    }
    for i in (0..heap.len() / 2).rev() {
        sift_down(&mut heap, i);
    }
    let mut thresh = heap[0];
    if let Some(t) = scale {
        for (idx, &raw) in row.iter().enumerate().skip(k) {
            let v = raw / t;
            if v > thresh.0 || (v == thresh.0 && idx < thresh.1) {
                heap[0] = (v, idx);
                sift_down(&mut heap, 0);
                thresh = heap[0];
            }
        }
    } else {
        for (idx, &v) in row.iter().enumerate().skip(k) {
            if v > thresh.0 || (v == thresh.0 && idx < thresh.1) {
                heap[0] = (v, idx);
                sift_down(&mut heap, 0);
                thresh = heap[0];
            }
        }
    }
    heap.sort_unstable_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    heap
}

/// Compute normalized `(token_id, weight)` survivors for `TopP -> MinP ->
/// (optional Temperature if temperature_last)` from descending-sorted `(logit, id)` pairs.
/// Survivors are returned sorted by ascending `token_id`.
fn sorted_candidate_survivors(
    candidates: &[(f32, usize)],
    full_exp_sum: Option<f32>,
    params: &onnx_genai_ort::DeviceSampleParams,
) -> Vec<(TokenId, f32)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let max_v = candidates[0].0;
    let weights: Vec<f32> = candidates.iter().map(|&(v, _)| (v - max_v).exp()).collect();
    let sum_w: f32 = full_exp_sum.unwrap_or_else(|| weights.iter().sum());
    let mut p_count = candidates.len();
    if params.top_p < 1.0 && sum_w > 0.0 {
        let mut cum = 0.0_f32;
        for (i, &w) in weights.iter().enumerate() {
            cum += w / sum_w;
            if cum >= params.top_p {
                p_count = i + 1;
                break;
            }
        }
    }
    // MinP over post-TopP renormalized distribution (matching `MinPProcessor` and `llama.cpp`).
    let p_sum: f32 = weights[..p_count].iter().sum();
    let min_p_thresh = if params.min_p > 0.0 && p_sum > 0.0 {
        params.min_p.min(1.0) * (weights[0] / p_sum)
    } else {
        0.0
    };
    let mut survivors: Vec<(usize, f32, f32)> = Vec::with_capacity(p_count);
    for i in 0..p_count {
        let w = weights[i];
        let prob = if p_sum > 0.0 { w / p_sum } else { 0.0 };
        if params.min_p <= 0.0 || prob >= min_p_thresh || survivors.is_empty() {
            survivors.push((candidates[i].1, candidates[i].0, w));
        }
    }
    if params.temperature_last && params.temperature != 1.0 {
        let t = params.temperature;
        // Subtract max logit BEFORE dividing by `t` so tiny temperatures
        // (e.g. `1e-37`) never overflow to `inf - inf = NaN`.
        let max_logit = survivors[0].1;
        for item in &mut survivors {
            item.2 = ((item.1 - max_logit) / t).exp();
        }
    }
    // Sort survivors by ascending token ID to match `sample_categorical`.
    survivors.sort_unstable_by_key(|&(id, _, _)| id);
    survivors
        .into_iter()
        .map(|(id, _, w)| (id as TokenId, w))
        .collect()
}

fn draw_from_weights(survivors: &[(TokenId, f32)], rng_value: f32) -> TokenId {
    let final_sum: f32 = survivors.iter().map(|&(_, w)| w).sum();
    let target = rng_value.clamp(0.0, 1.0);
    if final_sum > 0.0 {
        let mut cum = 0.0_f32;
        for &(id, w) in survivors {
            cum += w / final_sum;
            if target < cum {
                return id;
            }
        }
    }
    survivors.last().map_or(0, |&(id, _)| id)
}

/// Apply `TopP -> MinP -> (optional Temperature if temperature_last) -> sample_categorical`
/// to descending-sorted candidate `(logit, token_id)` pairs.
fn finish_sorted_candidates(
    candidates: &[(f32, usize)],
    full_exp_sum: Option<f32>,
    params: &onnx_genai_ort::DeviceSampleParams,
) -> TokenId {
    let survivors = sorted_candidate_survivors(candidates, full_exp_sum, params);
    draw_from_weights(&survivors, params.rng_value)
}

/// Sparse surviving `(token_id, unnormalized_weight)` list for portable
/// stochastic sampling, or `None` for full-vocab pure temperature (handled
/// zero-allocation by callers).
fn filtered_survivors_f32(
    row: &[f32],
    params: &onnx_genai_ort::DeviceSampleParams,
) -> Option<Vec<(TokenId, f32)>> {
    use std::cmp::Ordering;
    let vocab = row.len();
    if vocab == 0 {
        return Some(Vec::new());
    }
    let pre_scale =
        (!params.temperature_last && params.temperature != 1.0).then_some(params.temperature);

    if params.top_k > 0 && params.top_k < vocab {
        let k = params.top_k;
        let sorted = if k <= MAX_FAST_SAMPLE_TOP_K {
            topk_min_heap_f32(row, k, pre_scale)
        } else {
            let mut pairs: Vec<(f32, usize)> = row
                .iter()
                .enumerate()
                .map(|(i, &raw)| (pre_scale.map_or(raw, |t| raw / t), i))
                .collect();
            let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            };
            pairs.select_nth_unstable_by(k - 1, cmp);
            pairs.truncate(k);
            pairs.sort_unstable_by(cmp);
            pairs
        };
        return Some(sorted_candidate_survivors(&sorted, None, params));
    }

    if params.top_p >= 1.0 && params.min_p <= 0.0 {
        return None;
    }

    if params.top_p >= 1.0 && params.min_p > 0.0 {
        let max_v = row
            .iter()
            .copied()
            .map(|v| pre_scale.map_or(v, |t| v / t))
            .fold(f32::NEG_INFINITY, f32::max);
        let mp = params.min_p.min(1.0);
        let logit_floor = max_v + mp.ln() - 1e-4;
        let mut exp_sum = 0.0_f32;
        let mut filtered: Vec<(f32, usize)> = Vec::new();
        for (i, &raw) in row.iter().enumerate() {
            let v = pre_scale.map_or(raw, |t| raw / t);
            exp_sum += (v - max_v).exp();
            if v >= logit_floor {
                filtered.push((v, i));
            }
        }
        let thresh = mp * (1.0 / exp_sum);
        let mut survivors: Vec<(usize, f32, f32)> = filtered
            .into_iter()
            .filter_map(|(v, i)| {
                let w = (v - max_v).exp();
                let prob = w / exp_sum;
                (prob >= thresh || v == max_v).then_some((i, v, w))
            })
            .collect();
        if params.temperature_last && params.temperature != 1.0 {
            let t = params.temperature;
            for item in &mut survivors {
                item.2 = ((item.1 - max_v) / t).exp();
            }
        }
        return Some(
            survivors
                .into_iter()
                .map(|(id, _, w)| (id as TokenId, w))
                .collect(),
        );
    }

    let probe_k = MAX_FAST_SAMPLE_TOP_K.min(vocab);
    let top_probe = topk_min_heap_f32(row, probe_k, pre_scale);
    let max_v = top_probe[0].0;
    let full_exp_sum: f32 = row
        .iter()
        .copied()
        .map(|raw| (pre_scale.map_or(raw, |t| raw / t) - max_v).exp())
        .sum();
    if full_exp_sum > 0.0 {
        let mut cum = 0.0_f32;
        for &(v, _) in &top_probe {
            cum += (v - max_v).exp() / full_exp_sum;
            if cum >= params.top_p {
                return Some(sorted_candidate_survivors(
                    &top_probe,
                    Some(full_exp_sum),
                    params,
                ));
            }
        }
    }
    let mut all: Vec<(f32, usize)> = row
        .iter()
        .enumerate()
        .map(|(i, &raw)| (pre_scale.map_or(raw, |t| raw / t), i))
        .collect();
    all.sort_unstable_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    Some(sorted_candidate_survivors(&all, Some(full_exp_sum), params))
}

/// Outcome of lossless Dirac stochastic speculative verification for one
/// deterministic draft token `d_i` against target logits `row`:
/// - Accepts `d_i` with exact target probability `p(d_i)`.
/// - On rejection, resamples `bonus` from the exact residual distribution
///   `p'(x) = p(x) / (1 - p(d_i))` for `x != d_i`.
///
/// Proof of exactness:
/// `P(emit = d_i) = p(d_i)` and for `x != d_i`,
/// `P(emit = x) = (1 - p(d_i)) * p(x) / (1 - p(d_i)) = p(x)`.
pub(crate) enum StochasticVerifyOutcome {
    Accepted,
    Rejected { bonus: TokenId },
}

pub(crate) fn verify_draft_stochastic_f32(
    row: &[f32],
    draft_token: TokenId,
    params: &onnx_genai_ort::DeviceSampleParams,
    accept_draw: f32,
    resample_draw: f32,
) -> StochasticVerifyOutcome {
    if params.greedy
        || params.temperature <= 0.0
        || (params.top_k == 1 && (params.temperature_last || params.temperature == 1.0))
    {
        let target = sample_greedy(row);
        return if target == draft_token {
            StochasticVerifyOutcome::Accepted
        } else {
            StochasticVerifyOutcome::Rejected { bonus: target }
        };
    }

    let accept_u = accept_draw.clamp(0.0, 1.0);
    if let Some(survivors) = filtered_survivors_f32(row, params) {
        let total: f32 = survivors.iter().map(|&(_, w)| w).sum();
        if !total.is_finite() || total <= 0.0 {
            let fallback = draw_from_weights(&survivors, resample_draw);
            return if fallback == draft_token {
                StochasticVerifyOutcome::Accepted
            } else {
                StochasticVerifyOutcome::Rejected { bonus: fallback }
            };
        }
        let draft_w: f32 = survivors
            .iter()
            .find(|&&(id, _)| id == draft_token)
            .map_or(0.0, |&(_, w)| w);
        let p_d = draft_w / total;
        if accept_u < p_d {
            return StochasticVerifyOutcome::Accepted;
        }
        // Sum strictly over `id != draft_token` to avoid float cancellation when p_d ≈ 1.
        let rem_sum: f32 = survivors
            .iter()
            .filter(|&&(id, _)| id != draft_token)
            .map(|&(_, w)| w)
            .sum();
        if !rem_sum.is_finite() || rem_sum <= 0.0 {
            return StochasticVerifyOutcome::Accepted;
        }
        let target = resample_draw.clamp(0.0, 1.0);
        let mut cum = 0.0_f32;
        let mut last_other = draft_token;
        for &(id, w) in &survivors {
            if id == draft_token {
                continue;
            }
            last_other = id;
            cum += w / rem_sum;
            if target < cum {
                return StochasticVerifyOutcome::Rejected { bonus: id };
            }
        }
        return StochasticVerifyOutcome::Rejected { bonus: last_other };
    }

    // Pure full-vocab temperature (O(V), zero allocation).
    let scale = (params.temperature != 1.0).then_some(params.temperature);
    let max_v = row
        .iter()
        .copied()
        .map(|v| scale.map_or(v, |t| v / t))
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exp_sum = 0.0_f32;
    let mut draft_w = 0.0_f32;
    for (i, &raw) in row.iter().enumerate() {
        let w = (scale.map_or(raw, |t| raw / t) - max_v).exp();
        exp_sum += w;
        if i as TokenId == draft_token {
            draft_w = w;
        }
    }
    if !exp_sum.is_finite() || exp_sum <= 0.0 {
        let target = sample_greedy(row);
        return if target == draft_token {
            StochasticVerifyOutcome::Accepted
        } else {
            StochasticVerifyOutcome::Rejected { bonus: target }
        };
    }
    if accept_u < draft_w / exp_sum {
        return StochasticVerifyOutcome::Accepted;
    }
    let rem_sum: f32 = row
        .iter()
        .enumerate()
        .filter(|&(i, _)| i as TokenId != draft_token)
        .map(|(_, &raw)| (scale.map_or(raw, |t| raw / t) - max_v).exp())
        .sum();
    if !rem_sum.is_finite() || rem_sum <= 0.0 {
        return StochasticVerifyOutcome::Accepted;
    }
    let target = resample_draw.clamp(0.0, 1.0);
    let mut cum = 0.0_f32;
    let mut last_other = draft_token;
    for (i, &raw) in row.iter().enumerate() {
        let id = i as TokenId;
        if id == draft_token {
            continue;
        }
        last_other = id;
        cum += (scale.map_or(raw, |t| raw / t) - max_v).exp() / rem_sum;
        if target < cum {
            return StochasticVerifyOutcome::Rejected { bonus: id };
        }
    }
    StochasticVerifyOutcome::Rejected { bonus: last_other }
}

/// Zero-copy sampler over a finite `f32` logits row supporting both
/// `llama.cpp` default (`temperature_last == true`) and `TemperatureFirst`
/// orders, with bounded `top_k` or full-vocab `top_k == 0`.
pub(crate) fn sample_slice_f32(
    row: &[f32],
    params: &onnx_genai_ort::DeviceSampleParams,
) -> TokenId {
    use std::cmp::Ordering;
    let vocab = row.len();
    if vocab == 0 {
        return 0;
    }
    let pre_scale =
        (!params.temperature_last && params.temperature != 1.0).then_some(params.temperature);

    // 1. Bounded top_k (2..=256): threshold-skipping single-pass min-heap.
    if params.top_k > 0 && params.top_k < vocab {
        let k = params.top_k;
        let sorted = if k <= MAX_FAST_SAMPLE_TOP_K {
            topk_min_heap_f32(row, k, pre_scale)
        } else {
            let mut pairs: Vec<(f32, usize)> = row
                .iter()
                .enumerate()
                .map(|(i, &raw)| (pre_scale.map_or(raw, |t| raw / t), i))
                .collect();
            let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            };
            pairs.select_nth_unstable_by(k - 1, cmp);
            pairs.truncate(k);
            pairs.sort_unstable_by(cmp);
            pairs
        };
        return finish_sorted_candidates(&sorted, None, params);
    }

    // 2. Full-vocab (`top_k == 0` or `top_k >= vocab`):
    // 2a. Pure temperature (no top_p, no min_p): O(V) zero-allocation categorical draw.
    if params.top_p >= 1.0 && params.min_p <= 0.0 {
        let scale = (params.temperature != 1.0).then_some(params.temperature);
        let max_v = row
            .iter()
            .copied()
            .map(|v| scale.map_or(v, |t| v / t))
            .fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = row
            .iter()
            .copied()
            .map(|v| (scale.map_or(v, |t| v / t) - max_v).exp())
            .sum();
        if !exp_sum.is_finite() || exp_sum <= 0.0 {
            return sample_greedy(row);
        }
        let target = params.rng_value.clamp(0.0, 1.0);
        let mut cum = 0.0_f32;
        for (i, &raw) in row.iter().enumerate() {
            let v = scale.map_or(raw, |t| raw / t);
            cum += (v - max_v).exp() / exp_sum;
            if target < cum {
                return i as TokenId;
            }
        }
        return (vocab - 1) as TokenId;
    }

    // 2b. MinP only (no top_p): llama.cpp O(V) logit threshold `max_v + ln(min_p)`.
    if params.top_p >= 1.0 && params.min_p > 0.0 {
        let max_v = row
            .iter()
            .copied()
            .map(|v| pre_scale.map_or(v, |t| v / t))
            .fold(f32::NEG_INFINITY, f32::max);
        let mp = params.min_p.min(1.0);
        // Conservative lower bound (margin 1e-4) to guarantee exact `prob >= mp * p_max` parity.
        let logit_floor = max_v + mp.ln() - 1e-4;
        let mut exp_sum = 0.0_f32;
        let mut filtered: Vec<(f32, usize)> = Vec::new();
        for (i, &raw) in row.iter().enumerate() {
            let v = pre_scale.map_or(raw, |t| raw / t);
            exp_sum += (v - max_v).exp();
            if v >= logit_floor {
                filtered.push((v, i));
            }
        }
        let thresh = mp * (1.0 / exp_sum);
        let mut survivors: Vec<(usize, f32, f32)> = filtered
            .into_iter()
            .filter_map(|(v, i)| {
                let w = (v - max_v).exp();
                let prob = w / exp_sum;
                (prob >= thresh || v == max_v).then_some((i, v, w))
            })
            .collect();
        if params.temperature_last && params.temperature != 1.0 {
            let t = params.temperature;
            for item in &mut survivors {
                item.2 = ((item.1 - max_v) / t).exp();
            }
        }
        let final_sum: f32 = survivors.iter().map(|&(_, _, w)| w).sum();
        let target = params.rng_value.clamp(0.0, 1.0);
        if final_sum > 0.0 {
            let mut cum = 0.0_f32;
            for &(id, _, w) in &survivors {
                cum += w / final_sum;
                if target < cum {
                    return id as TokenId;
                }
            }
        }
        return survivors.last().map_or(0, |&(id, _, _)| id as TokenId);
    }

    // 2c. Full-vocab TopP (with optional MinP): llama.cpp adaptive top-256 heuristic!
    // Try top-256 heap first; if its cumulative mass covers `top_p`, skip full-vocab sort!
    let probe_k = MAX_FAST_SAMPLE_TOP_K.min(vocab);
    let top_probe = topk_min_heap_f32(row, probe_k, pre_scale);
    let max_v = top_probe[0].0;
    let full_exp_sum: f32 = row
        .iter()
        .copied()
        .map(|raw| (pre_scale.map_or(raw, |t| raw / t) - max_v).exp())
        .sum();
    if full_exp_sum > 0.0 {
        let mut cum = 0.0_f32;
        for &(v, _) in &top_probe {
            cum += (v - max_v).exp() / full_exp_sum;
            if cum >= params.top_p {
                return finish_sorted_candidates(&top_probe, Some(full_exp_sum), params);
            }
        }
    }
    // Rare flat-distribution fallback: sort full vocabulary.
    let mut all: Vec<(f32, usize)> = row
        .iter()
        .enumerate()
        .map(|(i, &raw)| (pre_scale.map_or(raw, |t| raw / t), i))
        .collect();
    all.sort_unstable_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    finish_sorted_candidates(&all, Some(full_exp_sum), params)
}

#[cfg(test)]
mod sample_logits_tests {
    use super::*;
    use crate::logits::{
        MinPProcessor, ProcessorContext, TemperatureProcessor, TopKProcessor, TopPProcessor,
    };
    use crate::sampling::sample_categorical;

    #[test]
    fn argmax_logits_tensor_single_pass_tie_breaks_remainder_and_checks_all_rows() {
        // Non-multiple-of-4 vocab with tie across lanes and max in remainder.
        let t = Tensor::from_f32(&[1, 1, 7], &[1.0, 5.0, 2.0, 5.0, 3.0, 5.0, 4.0]).unwrap();
        assert_eq!(argmax_logits_tensor(&t).unwrap(), 1);
        let t_rem = Tensor::from_f32(&[1, 1, 7], &[1.0, 5.0, 2.0, 5.0, 3.0, 5.0, 9.0]).unwrap();
        assert_eq!(argmax_logits_tensor(&t_rem).unwrap(), 6);
        // Multi-row: picks from final row but still rejects non-finite in prefix rows.
        let multi = Tensor::from_f32(
            &[1, 2, 5],
            &[99.0, 1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 7.5, 7.5, 2.0],
        )
        .unwrap();
        assert_eq!(argmax_logits_tensor(&multi).unwrap(), 2);
        let bad_prefix = Tensor::from_f32(
            &[1, 2, 5],
            &[f32::NAN, 1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 7.5, 2.0, 2.0],
        )
        .unwrap();
        assert!(argmax_logits_tensor(&bad_prefix).is_err());
        let bad_rem =
            Tensor::from_f32(&[1, 1, 6], &[1.0, 2.0, 3.0, 4.0, 5.0, f32::INFINITY]).unwrap();
        assert!(argmax_logits_tensor(&bad_rem).is_err());
    }

    #[test]
    fn sample_logits_tensor_matches_processor_chain_and_rejects_nan() {
        let vocab = 4_096usize;
        let mut logits: Vec<f32> = (0..vocab)
            .map(|i| (((i * 37 + 13) % 503) as f32) * 0.02 - 5.0)
            .collect();
        logits[123] = 14.25;
        logits[2_999] = 14.25; // exact tie: lower index 123 must win
        logits[777] = 13.9;
        logits[2_048] = 13.5;
        let tensor = Tensor::from_f32(&[1, 1, vocab], &logits).unwrap();

        // 1. Greedy tie-break
        let greedy_params = onnx_genai_ort::DeviceSampleParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            greedy: true,
            rng_value: 0.5,
            temperature_last: false,
        };
        assert_eq!(sample_logits_tensor(&tensor, &greedy_params).unwrap(), 123);

        let ctx = ProcessorContext::default();

        // 2. Both TemperatureFirst and llama.cpp default (TemperatureLast),
        //    with both bounded top_k=40 and full-vocab top_k=0!
        for (temperature_last, top_k, top_p, min_p) in [
            (false, 40usize, 0.95_f32, 0.05_f32),
            (true, 40usize, 0.95_f32, 0.05_f32),
            (true, 0usize, 0.95_f32, 0.05_f32),
            (true, 0usize, 1.0_f32, 0.05_f32),
            (false, 0usize, 0.95_f32, 0.0_f32),
        ] {
            let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
            let mut chain = crate::logits::ProcessorChain::new(scope);
            if !temperature_last {
                chain.add(Box::new(TemperatureProcessor {
                    temperature: 0.7,
                    dynamic: None,
                }));
            }
            if top_k > 0 {
                chain.add(Box::new(TopKProcessor { top_k }));
            }
            if top_p < 1.0 {
                chain.add(Box::new(TopPProcessor { top_p }));
            }
            if min_p > 0.0 {
                chain.add(Box::new(MinPProcessor { min_p }));
            }
            if temperature_last {
                chain.add(Box::new(TemperatureProcessor {
                    temperature: 0.7,
                    dynamic: None,
                }));
            }
            for rng_value in [0.0_f32, 0.12, 0.37, 0.68, 0.99] {
                let params = onnx_genai_ort::DeviceSampleParams {
                    temperature: 0.7,
                    top_k,
                    top_p,
                    min_p,
                    greedy: false,
                    rng_value,
                    temperature_last,
                };
                let got = sample_logits_tensor(&tensor, &params).unwrap();
                let mut work = logits.clone();
                chain.process(&mut work, &ctx).unwrap();
                let expected = sample_categorical(&work, rng_value);
                assert_eq!(
                    got, expected,
                    "mismatch at temp_last={temperature_last} top_k={top_k} top_p={top_p} min_p={min_p} rng={rng_value}"
                );
            }
        }

        // 3. Non-finite rejection
        logits[1_024] = f32::NAN;
        let nan_tensor = Tensor::from_f32(&[1, 1, vocab], &logits).unwrap();
        let params = onnx_genai_ort::DeviceSampleParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            greedy: false,
            rng_value: 0.5,
            temperature_last: true,
        };
        assert!(sample_logits_tensor(&nan_tensor, &params).is_err());
    }

    #[test]
    fn verify_draft_stochastic_preserves_exact_target_distribution() {
        let logits = vec![2.4_f32, 2.0, 1.3, 0.2, -0.5, -2.0];
        for (top_k, top_p, min_p, temperature_last) in [
            (4usize, 0.95_f32, 0.05_f32, true),
            (4usize, 0.95_f32, 0.05_f32, false),
            (0usize, 1.0_f32, 0.0_f32, false),
            (0usize, 0.9_f32, 0.0_f32, true),
        ] {
            let params = onnx_genai_ort::DeviceSampleParams {
                temperature: 0.8,
                top_k,
                top_p,
                min_p,
                greedy: false,
                rng_value: 0.0,
                temperature_last,
            };
            // Reference empirical distribution via dense 1D midpoint grid over sample_slice_f32.
            let grid = 200usize;
            let mut ref_probs = vec![0.0_f64; logits.len()];
            for g in 0..grid {
                let u = (g as f32 + 0.5) / grid as f32;
                let mut p = params;
                p.rng_value = u;
                ref_probs[sample_slice_f32(&logits, &p) as usize] += 1.0 / grid as f64;
            }
            // Test every possible draft token (including truncated-out low-prob token 5).
            for draft in [0u32, 1, 2, 5] {
                let mut got_probs = vec![0.0_f64; logits.len()];
                let n = 100usize;
                for i in 0..n {
                    let u_acc = (i as f32 + 0.5) / n as f32;
                    for j in 0..n {
                        let u_res = (j as f32 + 0.5) / n as f32;
                        let emitted = match verify_draft_stochastic_f32(
                            &logits, draft, &params, u_acc, u_res,
                        ) {
                            StochasticVerifyOutcome::Accepted => draft,
                            StochasticVerifyOutcome::Rejected { bonus } => bonus,
                        };
                        got_probs[emitted as usize] += 1.0 / (n * n) as f64;
                    }
                }
                for tok in 0..logits.len() {
                    assert!(
                        (got_probs[tok] - ref_probs[tok]).abs() < 0.02,
                        "distribution drift for tok={tok} draft={draft} top_k={top_k} top_p={top_p}: got={} ref={}",
                        got_probs[tok],
                        ref_probs[tok]
                    );
                }
            }
        }

        // Tiny temperature (`1e-37`) must never overflow to NaN or emit a
        // token that `sample_slice_f32` never selects.
        let extreme_logits = vec![10.0_f32, 40.0, 50.0];
        let extreme_params = onnx_genai_ort::DeviceSampleParams {
            temperature: 1e-37,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            greedy: false,
            rng_value: 0.5,
            temperature_last: true,
        };
        assert_eq!(sample_slice_f32(&extreme_logits, &extreme_params), 2);
        assert!(matches!(
            verify_draft_stochastic_f32(&extreme_logits, 2, &extreme_params, 0.5, 0.5),
            StochasticVerifyOutcome::Accepted
        ));
    }
}

fn argmax_finite_half_values<H>(
    halves: &[H],
    value_count: usize,
    row_start: usize,
) -> anyhow::Result<usize>
where
    [H]: half::slice::HalfFloatSliceExt,
{
    use half::slice::HalfFloatSliceExt;

    if halves.len() < value_count {
        bail!(
            "native logits tensor requires {value_count} values, but only {} were readable",
            halves.len()
        );
    }
    const CHUNK: usize = 4096;
    let mut scratch = [0.0f32; CHUNK];
    let mut best = f32::NEG_INFINITY;
    let mut best_index = 0;
    for (chunk_index, chunk) in halves[..value_count].chunks(CHUNK).enumerate() {
        let widened = &mut scratch[..chunk.len()];
        chunk.convert_to_f32_slice(widened);
        if widened.iter().any(|value| !value.is_finite()) {
            bail!("native decoder produced non-finite logits");
        }
        let chunk_start = chunk_index * CHUNK;
        let candidate_start = row_start.saturating_sub(chunk_start).min(chunk.len());
        if candidate_start == chunk.len() {
            continue;
        }
        let candidates = &widened[candidate_start..];
        let chunk_max = candidates.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if chunk_max > best {
            best = chunk_max;
            best_index = chunk_start
                + candidate_start
                + candidates
                    .iter()
                    .position(|&value| value == chunk_max)
                    .expect("finite non-empty chunk has a maximum");
        }
    }
    Ok(best_index - row_start)
}

pub(super) fn last_row_values(
    tensor: &Tensor,
) -> anyhow::Result<impl ExactSizeIterator<Item = f32> + '_> {
    row_values_at(tensor, None)
}

pub(super) fn row_values_at(
    tensor: &Tensor,
    row_index: Option<usize>,
) -> anyhow::Result<impl ExactSizeIterator<Item = f32> + '_> {
    let width = *tensor
        .shape
        .last()
        .context("tensor has no final feature dimension")?;
    if width == 0 {
        bail!("tensor final feature dimension must be positive");
    }
    let count = onnx_runtime_ir::checked_numel(&tensor.shape)
        .context("native hidden output shape overflows")?;
    if count < width || !count.is_multiple_of(width) {
        bail!(
            "tensor element count {count} is not a positive multiple of final feature width {width}"
        );
    }
    let rows = count / width;
    let selected_row = match row_index {
        Some(_) if rows == 1 => 0,
        Some(row) => {
            anyhow::ensure!(
                row < rows,
                "selected hidden row {row} exceeds available rows {rows}"
            );
            row
        }
        None => rows - 1,
    };
    let element_bytes = match tensor.dtype {
        DataType::Float32 => 4,
        DataType::Float16 | DataType::BFloat16 => 2,
        dtype => bail!("native logits must be Float32, Float16, or BFloat16, got {dtype:?}"),
    };
    let row_bytes = width
        .checked_mul(element_bytes)
        .context("native hidden row byte width overflows")?;
    let start = selected_row
        .checked_mul(row_bytes)
        .context("native hidden row offset overflows")?;
    let end = start
        .checked_add(row_bytes)
        .context("native hidden row end overflows")?;
    let row = tensor
        .as_bytes()
        .get(start..end)
        .context("native hidden row exceeds output backing")?;
    Ok(row
        .chunks_exact(element_bytes)
        .map(move |bytes| match tensor.dtype {
            DataType::Float32 => f32::from_le_bytes(bytes.try_into().expect("f32 row element")),
            DataType::Float16 => f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
            DataType::BFloat16 => {
                f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16)
            }
            _ => unreachable!("dtype checked above"),
        }))
}

pub(crate) fn extract_last_row(tensor: &Tensor) -> anyhow::Result<Vec<f32>> {
    Ok(last_row_values(tensor)?.collect())
}

#[cfg(test)]
pub(super) fn extract_owned_last_row(
    tensor: &Tensor,
    allocator: &onnx_runtime_session::HostTensorAllocator,
) -> anyhow::Result<onnx_runtime_session::OwnedHostArray<f32>> {
    extract_owned_row_at(tensor, allocator, None)
}

pub(super) fn extract_owned_row_at(
    tensor: &Tensor,
    allocator: &onnx_runtime_session::HostTensorAllocator,
    row_index: Option<usize>,
) -> anyhow::Result<onnx_runtime_session::OwnedHostArray<f32>> {
    let values = row_values_at(tensor, row_index)?;
    let mut owned = allocator.array::<f32>(values.len()).context(
        "admit Native hidden final row before copying output values; release Host headroom",
    )?;
    for (destination, value) in owned.as_mut_slice().iter_mut().zip(values) {
        *destination = value;
    }
    Ok(owned)
}

pub(super) fn tensor_to_f32(tensor: &Tensor) -> anyhow::Result<Vec<f32>> {
    match tensor.dtype {
        DataType::Float32 => Ok(tensor.to_vec_f32()),
        DataType::Float16 => Ok(tensor
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])))
            .collect()),
        DataType::BFloat16 => Ok(tensor
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16))
            .collect()),
        dtype => bail!("native logits must be Float32, Float16, or BFloat16, got {dtype:?}"),
    }
}

/// Materialize `values` as a native tensor of `dtype`.
///
/// Only the dtype-parity tests below need this now that the shared-KV proposer's
/// embedding input is gone; the encoder it wraps is still the production path.
#[cfg(test)]
pub(crate) fn tensor_from_f32_as(
    dtype: DataType,
    shape: &[usize],
    values: &[f32],
) -> anyhow::Result<Tensor> {
    match dtype {
        DataType::Float32 => Ok(Tensor::from_f32(shape, values)?),
        DataType::Float16 | DataType::BFloat16 => {
            let bytes = f32_slice_to_dtype_bytes(dtype, values)?;
            Ok(Tensor::from_raw(dtype, shape.to_vec(), &bytes)?)
        }
        other => bail!("native tensor must be Float32, Float16, or BFloat16, got {other:?}"),
    }
}

/// Encode `values` as the little-endian storage bytes for `dtype`, using the
/// `half` crate for the 16-bit narrowing so the result is bit-identical to the
/// ORT KV-inject path (`onnx_genai_model_io::Value::from_f32_slice_as`,
/// `crates/onnx-genai-ort/src/value.rs`). Sharing this one encoder keeps the
/// native embedding-input encoders and the device paged
/// present-KV seed (`DecodeCudaState::seed_prefix`, GAP-3 Inc-D.1) byte-for-byte
/// aligned with ORT — the whole basis of the paged-KV byte-equality oracle.
pub(crate) fn f32_slice_to_dtype_bytes(dtype: DataType, values: &[f32]) -> anyhow::Result<Vec<u8>> {
    match dtype {
        DataType::Float32 => Ok(values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()),
        DataType::Float16 => Ok(values
            .iter()
            .flat_map(|value| half::f16::from_f32(*value).to_bits().to_le_bytes())
            .collect()),
        DataType::BFloat16 => Ok(values
            .iter()
            .flat_map(|value| half::bf16::from_f32(*value).to_bits().to_le_bytes())
            .collect()),
        other => bail!(
            "cannot encode f32 values as {other:?} storage bytes; expected Float32, Float16, or BFloat16"
        ),
    }
}

/// Widen a device-resident KV read-out to `f32` using the `half` crate's
/// vectorized slice conversion (hardware F16C when available), matching ORT's
/// present-KV mirror path (`onnx_genai_model_io::Value::to_vec_f32_lossy`,
/// `crates/onnx-genai-ort/src/value.rs`) bit-for-bit. IEEE f16→f32 is an exact
/// widening, so both paths land identical `f32` bits in the shared host paged
/// store — the paged-KV byte-equality oracle (GAP-3 Inc-C/D/D.1) depends on this
/// convert being the *same* routine ORT uses, not a hand-rolled bit-twiddle.
///
/// Only `f32` (Inc-D) and `f16` (Inc-D.1) rank-4 CUDA GQA caches reach here;
/// `bf16` and other dtypes stay gated to the non-paged fallback
/// ([`DecodeCudaState::kv_bindings_paged_rank4`]) and are rejected defensively.
#[allow(dead_code)]
pub(crate) fn kv_dtype_to_f32(tensor: &Tensor) -> anyhow::Result<Vec<f32>> {
    match tensor.dtype {
        DataType::Float32 => Ok(tensor.to_vec_f32()),
        DataType::Float16 => {
            use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
            if let Some(bits) = tensor.try_as_slice_u16() {
                let halves: &[half::f16] = bits.reinterpret_cast();
                Ok(halves.to_f32_vec())
            } else {
                Ok(tensor
                    .as_bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|bytes| {
                        half::f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
                    })
                    .collect())
            }
        }
        other => bail!(
            "device present KV must be Float32 or Float16 to mirror into the f32 paged store \
             (bf16 / non-rank-4 stay gated to the non-paged path), got {other:?}"
        ),
    }
}

/// A native "past" input is a fixed-size recurrent state (e.g. the hybrid
/// linear-attention `conv_state` / `recurrent_state`) rather than a growable
/// key/value cache when its sequence axis — the penultimate axis, where the
/// decoder grows KV — is statically sized. Growable KV caches carry a symbolic
/// `past_sequence_length` on that axis and are concatenated each step; recurrent
/// states carry a concrete feature dimension there and are replaced wholesale.
/// This is a purely structural signal (RULES.md §2) — never a model-name gate.
pub(crate) fn is_recurrent_state_shape(shape: &[Dim]) -> bool {
    shape.len() >= 2 && shape[shape.len() - 2].is_static()
}

/// Bytes of fixed-size recurrent state one sequence needs.
///
/// The hybrid decoders (`conv_state`, `recurrent_state`) keep one of these per
/// recurrent layer for as long as a sequence lives, which makes it a
/// per-sequence cost that scales exactly the way KV does -- and unlike KV it was
/// never charged to anything. Admission decides how many sequences fit while
/// this is invisible to it, so the governor can admit a batch that does not fit
/// and the failure lands as an allocation error mid-generation.
///
/// Counted from the graph's own metadata, so a model with no recurrent layers
/// answers zero without being asked about by name (RULES.md §2).
///
/// The batch axis is counted as one: the reservation is per sequence, and the
/// scheduler multiplies. A symbolic non-batch axis means the export did not pin
/// a geometry this can size, and is reported rather than guessed at.
pub(crate) fn recurrent_state_bytes_per_sequence(
    session: &InferenceSession,
    present_to_past: &std::collections::HashMap<String, String>,
) -> anyhow::Result<u64> {
    // Only inputs the resolved I/O actually declares as loop-carried state.
    // Rediscovering that from shape alone -- "the penultimate axis is static" --
    // also matches a fixed-length KV input and any unrelated fixed-shape input,
    // which would charge memory the decoder never keeps, multiplied by the batch
    // size. `is_recurrent_state_shape` is the right test for *classifying* a
    // declared state input; it is not a test for *finding* them.
    let declared: std::collections::HashSet<&str> =
        present_to_past.values().map(String::as_str).collect();
    let mut total: u64 = 0;
    for meta in session.inputs() {
        if !declared.contains(meta.name.as_str()) || !is_recurrent_state_shape(&meta.shape) {
            continue;
        }
        total = total.saturating_add(recurrent_state_tensor_bytes(
            &meta.name,
            meta.dtype,
            &meta.shape,
        )?);
    }
    Ok(total)
}

#[cfg(feature = "native-cuda")]
pub(crate) fn recurrent_state_bytes_from_graph(
    graph: &onnx_runtime_ir::Graph,
    io: Option<&onnx_genai_metadata::DecoderAbi>,
) -> anyhow::Result<u64> {
    let declared: std::collections::HashSet<&str> = io
        .and_then(|io| io.state_pairs.as_deref())
        .unwrap_or_default()
        .iter()
        .map(|pair| pair.input.as_str())
        .collect();
    let mut total = 0_u64;
    for &input in graph.inputs() {
        let value = graph.value(input);
        let Some(name) = value.name.as_deref() else {
            continue;
        };
        if !declared.contains(name) || !is_recurrent_state_shape(value.shape()) {
            continue;
        }
        total = total.saturating_add(recurrent_state_tensor_bytes(
            name,
            value.dtype(),
            value.shape(),
        )?);
    }
    Ok(total)
}

fn recurrent_state_tensor_bytes(name: &str, dtype: DataType, shape: &[Dim]) -> anyhow::Result<u64> {
    let mut elements: u64 = 1;
    for (axis, dim) in shape.iter().copied().enumerate() {
        let extent = match dim {
            Dim::Static(value) => u64::try_from(value).unwrap_or(0),
            Dim::Symbolic(_) if axis == 0 => 1,
            Dim::Symbolic(_) => bail!(
                "cannot size recurrent state '{name}': dimension {axis} of {shape:?} is symbolic \
                 and is not the batch axis, so the export did not pin a geometry to reserve for"
            ),
        };
        elements = elements.saturating_mul(extent);
    }
    let bytes = dtype
        .checked_storage_bytes(usize::try_from(elements).unwrap_or(usize::MAX))
        .with_context(|| format!("unsupported recurrent-state dtype {dtype:?} for '{name}'"))?;
    Ok(u64::try_from(bytes).unwrap_or(u64::MAX))
}

/// Bytes of KV cache one sequence holds at full context, from the declared
/// `present_to_past` pairs.
///
/// # Why this is charged at all
///
/// On the ONNX Runtime path the KV pool leases its capacity at construction, so
/// the ledger sees it. The native path's page table is deliberately bookkeeping
/// only -- without per-layer geometry a page carries no storage -- and the real
/// KV lives in the session's own past/present tensors, which are allocated
/// through the execution provider and never reach the ledger. So the tier that
/// admission and every other consumer read was understated by the largest
/// per-sequence cost the decoder has.
///
/// # Why full context rather than current length
///
/// A lease is a reservation, and the point of reserving is that the memory is
/// there when the sequence grows into it. Charging the current length would
/// admit a sequence the device cannot actually carry to its context limit, and
/// discover that at a `cuMemAlloc` mid-generation -- which is the failure the
/// ledger exists to convert into a refusal at admission.
///
/// # Why the declared pairs rather than shape discovery
///
/// Same reason as [`recurrent_state_bytes_per_sequence`]: `present_to_past` is
/// what the resolved I/O says is loop-carried. Anything else that happens to
/// look like a KV tensor is not one, and charging it would reserve memory the
/// decoder never keeps.
pub(crate) fn kv_cache_bytes_per_sequence(
    session: &InferenceSession,
    present_to_past: &std::collections::HashMap<String, String>,
    compressed_records: &super::csa::CompressedStatePlan,
    max_context: usize,
) -> anyhow::Result<u64> {
    let declared: std::collections::HashSet<&str> =
        present_to_past.values().map(String::as_str).collect();
    let compressed_state_enabled = !compressed_records.is_empty();
    let mut tensors = Vec::new();
    for meta in session.inputs() {
        // Recurrent state is loop-carried too, and is charged separately at its
        // own fixed size. Sizing it by context would be wrong by orders of
        // magnitude -- its whole point is that it does not grow.
        if !declared.contains(meta.name.as_str())
            || is_recurrent_state_shape(&meta.shape)
            || (compressed_state_enabled && compressed_records.contains_past(&meta.name))
        {
            continue;
        }
        tensors.push(crate::kv_sizing::KvTensorSpec {
            name: meta.name.clone(),
            dtype: match meta.dtype {
                DataType::Float32 => crate::kv_sizing::KvStorageType::Float32,
                DataType::Float16 => crate::kv_sizing::KvStorageType::Float16,
                DataType::BFloat16 => crate::kv_sizing::KvStorageType::BFloat16,
                DataType::Float8E4M3FN => crate::kv_sizing::KvStorageType::Float8E4M3Fn,
                dtype => bail!("unsupported KV dtype {dtype:?} for '{}'", meta.name),
            },
            shape: meta
                .shape
                .iter()
                .copied()
                .enumerate()
                .map(|(axis, dim)| match dim {
                    Dim::Static(value) => {
                        crate::kv_sizing::KvDimension::Fixed(u64::try_from(value).unwrap_or(0))
                    }
                    Dim::Symbolic(_) if axis == 0 => {
                        crate::kv_sizing::KvDimension::PerSequenceBatch
                    }
                    Dim::Symbolic(_) => crate::kv_sizing::KvDimension::Context,
                })
                .collect(),
        });
    }
    let dense = crate::kv_sizing::kv_cache_bytes_for_tensors(
        &tensors,
        u64::try_from(max_context).unwrap_or(0),
    )?;
    let mut compressed = 0_u64;
    for spec in compressed_records.records() {
        let name = &spec.input;
        let meta = session
            .inputs()
            .iter()
            .find(|meta| meta.name == *name)
            .with_context(|| format!("missing compressed state input metadata for '{name}'"))?;
        if spec.sequence_axis >= meta.shape.len() {
            bail!(
                "compressed state input '{name}' sequence axis {} is outside rank {}",
                spec.sequence_axis,
                meta.shape.len()
            );
        }
        let records = max_context / spec.ratio.tokens_per_record();
        let mut elements = 1_usize;
        for (axis, dim) in meta.shape.iter().copied().enumerate() {
            let extent = if axis == 0 {
                1
            } else if axis == spec.sequence_axis {
                records
            } else if let Dim::Static(value) = dim {
                value
            } else {
                bail!(
                    "cannot size compressed state '{name}': dimension {axis} of {:?} is symbolic \
                     and is neither batch nor the declared record axis",
                    meta.shape
                );
            };
            elements = elements.saturating_mul(extent);
        }
        let bytes = meta
            .dtype
            .checked_storage_bytes(elements)
            .with_context(|| {
                format!(
                    "unsupported compressed-state dtype {:?} for '{name}'",
                    meta.dtype
                )
            })?;
        compressed = compressed.saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
    }
    Ok(dense.saturating_add(compressed))
}

pub(crate) fn make_empty_input_tensor(
    session: &InferenceSession,
    name: &str,
) -> anyhow::Result<Tensor> {
    make_empty_input_tensor_batched(session, name, 1)
}

/// Batch-aware variant of [`make_empty_input_tensor`]: builds an empty (zero
/// sequence-length) past-KV / recurrent-state tensor with the batch axis (axis
/// 0) set to `batch` rows instead of the single-sequence default of `1`.
///
/// Stage 2a uses this for the stateless batch-N fused-forward probe
/// ([`NativeDecodeSession::run_fused_batch_prefill`]): a genuine batch axis with
/// an empty past, so weight streaming is exercised across `N` independent rows
/// without a batched KV *layout* (stage 2b). `batch == 1` is byte-identical to
/// [`make_empty_input_tensor`]. For a non-empty past see
/// [`make_past_input_tensor_batched`].
pub(crate) fn make_empty_input_tensor_batched(
    session: &InferenceSession,
    name: &str,
    batch: usize,
) -> anyhow::Result<Tensor> {
    make_past_input_tensor_batched(session, name, batch, 0)
}

/// Batch-aware past-KV builder that seeds a **non-empty** sequence axis of
/// `past_len` zero-filled positions (batch axis 0 = `batch` rows).
///
/// Stage 2b (#750) uses this to drive the batch-N fused forward with a genuine
/// length-`L` batched KV past ([`NativeDecodeSession::run_fused_batch_forward`]):
/// unlike the stage 2a empty-past probe, this exercises the ONNX attention
/// **batch coupling across QKV / mask / past-KV** at `N > 1` with real past
/// content, and — crucially for the memory trade — commits `batch × past_len`
/// worth of KV so the weight-residency reclaim under the elastic budget (#866)
/// becomes observable in `htod_bytes_per_token`. Growable seq axes are seeded to
/// `past_len`; fixed-size recurrent feature axes keep their static extent and
/// ignore `past_len`. `past_len == 0` is byte-identical to
/// [`make_empty_input_tensor_batched`].
pub(crate) fn make_past_input_tensor_batched(
    session: &InferenceSession,
    name: &str,
    batch: usize,
    past_len: usize,
) -> anyhow::Result<Tensor> {
    let meta = session
        .inputs()
        .iter()
        .find(|meta| meta.name == name)
        .with_context(|| format!("missing native KV metadata for '{name}'"))?;
    if meta.shape.len() < 3 {
        bail!(
            "native KV input '{name}' has unsupported shape {:?}; expected rank at least 3 with sequence on the penultimate axis",
            meta.shape
        );
    }
    let seq_axis = meta.shape.len() - 2;
    let mut shape = Vec::with_capacity(meta.shape.len());
    for (axis, dim) in meta.shape.iter().copied().enumerate() {
        let value = if axis == 0 {
            batch
        } else if axis == seq_axis {
            // Growable KV caches carry the requested `past_len` on the sequence
            // axis; fixed-size recurrent states (hybrid linear-attention
            // conv_state / recurrent_state) carry a static feature dim here and
            // must be seeded at full extent so the first forward sees a
            // zero-filled state.
            match dim {
                Dim::Static(value) => value,
                Dim::Symbolic(_) => past_len,
            }
        } else if let Dim::Static(value) = dim {
            value
        } else {
            bail!(
                "cannot create empty native KV input '{name}': dimension {axis} in shape {:?} is symbolic and is neither batch nor sequence; export a static cache geometry",
                meta.shape
            );
        };
        shape.push(value);
    }
    let numel = shape
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .context("native KV element count overflow")?;
    // Sized rather than built: `from_raw` with a zeroed `Vec` allocates these
    // bytes twice and memcpys between them, and a hybrid decoder seeds one of
    // these per recurrent layer per sequence.
    meta.dtype
        .checked_storage_bytes(numel)
        .with_context(|| format!("unsupported KV dtype {:?} for '{name}'", meta.dtype))?;
    host_tensors_for_session(session)?
        .zeros(meta.dtype, shape)
        .with_context(|| format!("create empty native KV tensor '{name}'"))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let fraction = u32::from(bits & 0x03ff);
    let value = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let shift = fraction.leading_zeros() - 21;
            let normalized = (fraction << (shift + 1)) & 0x03ff;
            sign | ((127 - 15 - shift) << 23) | (normalized << 13)
        }
        0x1f => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((u32::from(exponent) + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(value)
}

pub(crate) fn prefix_slice(
    allocator: &onnx_runtime_session::HostTensorAllocator,
    tensor: &Tensor,
    axis: usize,
    len: usize,
) -> anyhow::Result<Tensor> {
    if !tensor.layout.is_contiguous(&tensor.shape) {
        bail!(
            "native KV prefix slicing requires contiguous row-major storage, got layout {:?} for \
             shape {:?}",
            tensor.layout,
            tensor.shape
        );
    }
    let axis_len = *tensor
        .shape
        .get(axis)
        .context("native KV slice axis out of bounds")?;
    if len > axis_len {
        bail!("native KV slice length {len} exceeds axis length {axis_len}");
    }

    let inner = tensor.shape[axis + 1..]
        .iter()
        .try_fold(1usize, |product, &extent| product.checked_mul(extent))
        .context("native KV prefix inner extent overflow")?;
    let outer = tensor.shape[..axis]
        .iter()
        .try_fold(1usize, |product, &extent| product.checked_mul(extent))
        .context("native KV prefix outer extent overflow")?;
    let elem_bytes = tensor
        .dtype
        .checked_storage_bytes(1)
        .context("native KV dtype has no fixed storage size")?;
    let source_stride = axis_len
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_bytes))
        .context("native KV prefix source stride overflow")?;
    let kept_stride = len
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_bytes))
        .context("native KV prefix retained stride overflow")?;
    let retained_bytes = outer
        .checked_mul(kept_stride)
        .context("native KV prefix retained byte count overflow")?;
    let source = tensor.as_bytes();
    let required_source = outer
        .checked_mul(source_stride)
        .context("native KV prefix source byte count overflow")?;
    if required_source > source.len() {
        bail!(
            "native KV source geometry needs {required_source} bytes but backing has {}; match the declared cache shape",
            source.len()
        );
    }
    let mut shape = tensor.shape.clone();
    shape[axis] = len;
    allocator.fill(tensor.dtype, shape, |destination| {
        if destination.len() != retained_bytes { return Err(onnx_runtime_session::SessionError::Internal("native KV prefix dtype requires different byte packing; use a byte-addressable cache representation".into()).into()); }
        for index in 0..outer {
            // Geometry above checked all products before backing admission.
            let start = index * source_stride;
            let end = start + kept_stride;
            let row = source.get(start..end).ok_or_else(|| onnx_runtime_session::SessionError::Internal(format!("native KV prefix source range {start}..{end} exceeds {} bytes; match the cache geometry", source.len())))?;
            destination[index * kept_stride..(index + 1) * kept_stride].copy_from_slice(row);
        }
        Ok(())
    }).context("create sliced native KV tensor")
}

/// Whether the model's decode dispatches work through the shared CPU decode
/// pool -- i.e. it contains quantized `MatMulNBits` / `QMoE` projections whose
/// row-sharding runs on the persistent SPMD (or numa-split) decode workers.
///
/// A dense-f32 graph (no such nodes) instead has its dominant `MatMul`s serviced
/// by the multi-threaded MLAS GEMM, which gains nothing from the SPMD pool's
/// pinned, spinning workers and is slowed by them; such models take the bounded
/// dense decode pool instead (see
/// `onnx_runtime_ep_cpu::with_decode_pool_scope`). The check keys off a
/// structural graph property, never off a specific model, so it generalizes
/// across every quantized and f32 model. Subgraphs (e.g. `If` branches) are
/// scanned too so control-flow-wrapped decoders are classified correctly.
pub(crate) fn graph_uses_decode_pool(graph: &onnx_runtime_ir::Graph) -> bool {
    for (_, node) in graph.nodes().iter() {
        if onnx_runtime_session::plugin_interop::is_plugin_fused_node(node) {
            return false;
        }
        if matches!(node.op_type.as_str(), "MatMulNBits" | "QMoE") {
            return true;
        }
        for attr in node.attributes.values() {
            if let onnx_runtime_ir::Attribute::Graph(subgraph) = attr
                && graph_uses_decode_pool(subgraph)
            {
                return true;
            }
        }
    }
    false
}

pub(crate) fn graph_has_plugin_fused(graph: &onnx_runtime_ir::Graph) -> bool {
    graph.nodes().iter().any(|(_, node)| {
        onnx_runtime_session::plugin_interop::is_plugin_fused_node(node)
            || node.attributes.values().any(|attr| {
                matches!(attr, onnx_runtime_ir::Attribute::Graph(subgraph) if graph_has_plugin_fused(subgraph))
            })
    })
}

pub(crate) fn diagnose_native_failure(session: &InferenceSession, error: &str) -> String {
    if error.contains("f32 kernel input requires Float32, got Int64") {
        for (_, node) in session.graph().nodes().iter() {
            if node.op_type == "Gather"
                && let Some(data) = node.inputs().first().copied().flatten()
                && session.graph().value(data).dtype() == DataType::Int64
            {
                return " (native CPU Gather lacks Int64 data support)".to_string();
            }
        }
    }
    String::new()
}

#[cfg(test)]
mod kv_convert_tests {
    use super::{f32_slice_to_dtype_bytes, kv_dtype_to_f32};
    use onnx_runtime_ir::DataType;
    use onnx_runtime_session::Tensor;

    fn f16_tensor(bits: &[u16]) -> Tensor {
        let bytes: Vec<u8> = bits.iter().flat_map(|bit| bit.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float16, vec![bits.len()], &bytes)
            .expect("build f16 tensor from bits")
    }

    /// The device f16 present-KV read-out ([`kv_dtype_to_f32`]) must widen with
    /// the exact same `half` routine ORT's paged mirror uses
    /// (`onnx_genai_model_io::Value::to_vec_f32_lossy`,
    /// `crates/onnx-genai-ort/src/value.rs`, whose Float16 arm calls
    /// `half::slice::HalfFloatSliceExt::to_f32_vec`). Asserting equality against
    /// the reference `half::f16::to_f32` pins the native read-out to ORT's exact
    /// rounding — the whole basis of the paged-KV byte-equality oracle. A
    /// hand-rolled bit-twiddle that diverged on a subnormal / max-normal would
    /// fail here.
    #[test]
    fn kv_f16_widen_matches_half_reference() {
        // 0, ±small dyadics, a subnormal, and the f16 max-normal (65504).
        let seeds = [0.0f32, 0.5, 1.0, -2.25, 65504.0, 6.103_515_6e-5];
        let bits: Vec<u16> = seeds
            .iter()
            .map(|value| half::f16::from_f32(*value).to_bits())
            .collect();
        let widened = kv_dtype_to_f32(&f16_tensor(&bits)).expect("widen f16 KV");
        let reference: Vec<f32> = bits
            .iter()
            .map(|bit| half::f16::from_bits(*bit).to_f32())
            .collect();
        assert_eq!(
            widened, reference,
            "f16 KV widening must match the half crate (== ORT to_vec_f32_lossy) exactly"
        );
    }

    /// f16 -> f32 (read) -> f16 (seed) must be bit-exact for every finite f16
    /// value, because the source IS f16: widening is exact and the subsequent
    /// narrowing (`f32_slice_to_dtype_bytes`, the same `half::f16::from_f32` ORT
    /// injects with) reproduces the original bits. Covers all subnormals,
    /// normals, ±0, and ±inf; NaN payloads are excluded (narrowing canonicalizes
    /// them). Guards the reuse-seed path from a lossy round-trip.
    #[test]
    fn kv_f16_roundtrip_is_bit_exact() {
        let bits: Vec<u16> = (0..=u16::MAX)
            .filter(|bit| !half::f16::from_bits(*bit).is_nan())
            .collect();
        let source_bytes: Vec<u8> = bits.iter().flat_map(|bit| bit.to_le_bytes()).collect();
        let widened = kv_dtype_to_f32(&f16_tensor(&bits)).expect("widen f16 KV");
        let reencoded =
            f32_slice_to_dtype_bytes(DataType::Float16, &widened).expect("narrow f32 back to f16");
        assert_eq!(
            reencoded, source_bytes,
            "f16 -> f32 -> f16 round-trip must be bit-exact for f16-origin values"
        );
    }

    /// f32 KV stays a pass-through (no dtype change) so the Inc-D f32 device path
    /// is unaffected by the Inc-D.1 dtype branch.
    #[test]
    fn kv_f32_widen_is_identity() {
        let values = [1.5f32, -0.25, 12345.0];
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let tensor = Tensor::from_raw(DataType::Float32, vec![values.len()], &bytes)
            .expect("build f32 tensor");
        assert_eq!(
            kv_dtype_to_f32(&tensor).expect("widen f32 KV"),
            values.to_vec()
        );
        assert_eq!(
            f32_slice_to_dtype_bytes(DataType::Float32, &values).expect("encode f32 KV"),
            bytes
        );
    }
}
