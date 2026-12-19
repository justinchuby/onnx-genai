//! The gate and state update shared by full and projection-independent short convolution.
use super::*;
pub const OP_GATED: &str = "GatedCausalConvWithState";

pub(super) struct GatedConv {
    pub(super) h: usize,
    pub(super) conv_kernel: usize,
    pub(super) pad: usize,
    dilation: usize,
    piece_order: [usize; 3],
    conv_activation: ShortConvActivation,
}

impl GatedConv {
    pub(super) fn parse(node: &Node, op: &str) -> Result<Self> {
        let h = required_positive_attr(node, "H").map_err(|e| op_err(op, e))?;
        let conv_kernel = required_positive_attr(node, "conv_kernel").map_err(|e| op_err(op, e))?;
        let _three_h = h
            .checked_mul(3)
            .ok_or_else(|| op_err(op, "3 * H overflows usize"))?;

        let order_raw = node
            .attr("piece_order")
            .and_then(Attribute::as_ints)
            .unwrap_or(&[0, 2, 1]);
        let [p0, p1, p2] = order_raw else {
            return Err(op_err(
                op,
                format!(
                    "attribute 'piece_order' must have length 3, got {}",
                    order_raw.len()
                ),
            ));
        };
        let mut sorted = [*p0, *p1, *p2];
        sorted.sort_unstable();
        if sorted != [0, 1, 2] {
            return Err(op_err(
                op,
                format!(
                    "attribute 'piece_order' must be a permutation of [0, 1, 2], got {order_raw:?}"
                ),
            ));
        }
        let piece_order = [*p0 as usize, *p1 as usize, *p2 as usize];

        let raw_dil = optional_int_attr(node, "dilation")
            .map_err(|e| op_err(op, e))?
            .unwrap_or(1);
        let dil = Dilation::from_value(raw_dil).map_err(|d| op_err(op, d))?;
        let pad = dil.history_usize(conv_kernel).map_err(|d| op_err(op, d))?;
        let dilation = if conv_kernel == 1 {
            1
        } else {
            dil.value() as usize
        };

        let conv_activation = match node.attr("conv_activation").and_then(Attribute::as_str) {
            None | Some("none") => ShortConvActivation::None,
            Some("silu") | Some("swish") => ShortConvActivation::Silu,
            Some(other) => {
                return Err(op_err(
                    op,
                    format!(
                        "attribute 'conv_activation' must be 'none', 'silu', or 'swish'; got {other:?}"
                    ),
                ));
            }
        };

        Ok(Self {
            h,
            conv_kernel,
            pad,
            dilation,
            piece_order,
            conv_activation,
        })
    }

    /// # Safety
    /// The two output pointers must be disjoint from each other and all
    /// inputs, aligned and writable for [B,S,H] and [B,H,pad] respectively.
    /// All dimensions, products and the padded sequence length are checked by the caller.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run(
        &self,
        batch: usize,
        seq_len: usize,
        bcx_ref: &[f32],
        conv_w: &[f32],
        b_conv_ref: Option<&[f32]>,
        past_ref: Option<&[f32]>,
        gated_send: SendMutPtr,
        present_ptr: Option<SendMutPtr>,
        shard_limit: usize,
    ) {
        let h = self.h;
        let rows = batch * seq_len;
        let three_h = 3 * h;
        let [pre_a_off, pre_b_off, post_off] = self.piece_order.map(|v| v * h);
        let pad = self.pad;
        let k_conv = self.conv_kernel;
        let dil = self.dilation;
        let conv_act = self.conv_activation;
        let process_channel_strip = |b_idx: usize, c_start: usize, c_len: usize| {
            let gated_ptr = gated_send;
            let pres_ptr_opt = present_ptr;
            // Walk runs of adjacent channels in token-major storage. Two
            // 4 KiB tiles hold the filter and gated input history. The ring
            // includes the current token, so no live tap is overwritten.
            const RING: usize = 16;
            if seq_len > 1 && pad < RING && conv_act == ShortConvActivation::None {
                let mut history = [[0f32; CHAN_TILE]; RING];
                let mut weights = [[0f32; CHAN_TILE]; RING];
                let mut bias = [0f32; CHAN_TILE];
                if let Some(v) = b_conv_ref {
                    bias[..c_len].copy_from_slice(&v[c_start..c_start + c_len]);
                }
                for i in 0..c_len {
                    let c = c_start + i;
                    for (tap, w) in weights[..k_conv].iter_mut().enumerate() {
                        w[i] = conv_w[c * k_conv + tap];
                    }
                    if let Some(state) = past_ref {
                        let offset = (b_idx * h + c) * pad;
                        for (p, slot) in history[..pad].iter_mut().enumerate() {
                            slot[i] = state[offset + p];
                        }
                    }
                }
                for t in 0..seq_len {
                    let row = b_idx * seq_len + t;
                    let base = row * three_h + c_start;
                    let strip = |offset: usize| &bcx_ref[base + offset..base + offset + c_len];
                    let a = strip(pre_a_off);
                    let b = strip(pre_b_off);
                    let post = strip(post_off);
                    let newest = &mut history[(t + pad) % RING];
                    for i in 0..c_len {
                        newest[i] = a[i] * b[i];
                    }
                    let mut acc = bias;
                    for (j, w) in weights[..k_conv].iter().enumerate() {
                        let values = &history[(t + j * dil) % RING];
                        for i in 0..c_len {
                            acc[i] += w[i] * values[i];
                        }
                    }
                    // SAFETY: this strip owns exactly these channels of the row.
                    let dst = unsafe { gated_ptr.0.add(row * h + c_start) };
                    for i in 0..c_len {
                        unsafe {
                            dst.add(i).write(post[i] * acc[i]);
                        }
                    }
                }
                if let Some(pres) = pres_ptr_opt {
                    for p in 0..pad {
                        let retained = &history[(seq_len + p) % RING][..c_len];
                        for (i, &value) in retained.iter().enumerate() {
                            let off = (b_idx * h + c_start + i) * pad;
                            // SAFETY: every channel has a disjoint history row.
                            unsafe {
                                pres.0.add(off + p).write(value);
                            }
                        }
                    }
                }
                return;
            }

            for c in c_start..(c_start + c_len) {
                let w_row = &conv_w[c * k_conv..(c + 1) * k_conv];
                let bias_c = b_conv_ref.map_or(0.0, |bv| bv[c]);
                let state_row = past_ref.map(|sv| {
                    let st_off = (b_idx * h + c) * pad;
                    &sv[st_off..st_off + pad]
                });

                let input_at = |pos: usize| {
                    if pos < pad {
                        return state_row.map_or(0., |state| state[pos]);
                    }
                    let row = (b_idx * seq_len + (pos - pad)) * three_h + c;
                    bcx_ref[row + pre_a_off] * bcx_ref[row + pre_b_off]
                };
                // Keep the original per-channel activation grouping. For a
                // short decode, a dilated window or a wider history we can
                // read the needed positions directly without a sequence buffer.
                let convolve = |t: usize| {
                    let mut acc = bias_c;
                    for (j, &w) in w_row.iter().enumerate() {
                        acc += w * input_at(t + j * dil);
                    }
                    acc
                };
                let write = |t: usize, v: f32| {
                    let row = b_idx * seq_len + t;
                    let post = bcx_ref[row * three_h + post_off + c];
                    // SAFETY: each channel strip owns its columns across all tokens.
                    unsafe {
                        gated_ptr.0.add(row * h + c).write(post * v);
                    }
                };
                if conv_act == ShortConvActivation::Silu {
                    let mut pre = [0f32; 256];
                    let mut act = [0f32; 256];
                    for start in (0..seq_len).step_by(256) {
                        let n = (seq_len - start).min(256);
                        for (i, slot) in pre[..n].iter_mut().enumerate() {
                            *slot = convolve(start + i);
                        }
                        silu_f32_chunk(&pre[..n], &mut act[..n]);
                        for (i, &value) in act[..n].iter().enumerate() {
                            write(start + i, value);
                        }
                    }
                } else {
                    for t in 0..seq_len {
                        write(t, convolve(t));
                    }
                }
                if let Some(pres) = pres_ptr_opt {
                    let off = (b_idx * h + c) * pad;
                    for p in 0..pad {
                        // SAFETY: the channel owns exactly this state row.
                        unsafe {
                            pres.0.add(off + p).write(input_at(seq_len + p));
                        }
                    }
                }
            }
        };

        const CHAN_TILE: usize = 64; // 256B cache-line-aligned channel tile.
        let chan_tiles_per_batch = h.div_ceil(CHAN_TILE);
        let total_chan_tiles = batch * chan_tiles_per_batch;
        let conv_work = rows.saturating_mul(h).saturating_mul(k_conv + 4);
        if shard_limit > 1 && total_chan_tiles > 1 && conv_work >= 8_192 {
            run_bounded_fused_tiles(shard_limit, total_chan_tiles, |tile_idx| {
                let b_idx = tile_idx / chan_tiles_per_batch;
                let c_tile = tile_idx % chan_tiles_per_batch;
                let c_start = c_tile * CHAN_TILE;
                let c_len = (h - c_start).min(CHAN_TILE);
                process_channel_strip(b_idx, c_start, c_len);
            });
        } else {
            for b_idx in 0..batch {
                for start in (0..h).step_by(CHAN_TILE) {
                    process_channel_strip(b_idx, start, (h - start).min(CHAN_TILE));
                }
            }
        }
    }
}

pub struct GatedConvFactory;
impl KernelFactory for GatedConvFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        if dtypes
            .iter()
            .any(|&d| !matches!(d, DataType::Float32 | DataType::Undefined))
        {
            return Some("GatedCausalConvWithState requires F32 inputs".into());
        }
        GatedConv::parse(node, OP_GATED)
            .err()
            .map(|e| e.to_string())
    }
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatedConv::parse(node, OP_GATED)?))
    }
}

impl Kernel for GatedConv {
    fn uses_workspace(&self) -> bool {
        false
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        use nxrt_ep_api::tensor::host;
        check_arity(OP_GATED, inputs, outputs, 2, 4, 1)?;
        let invalid = || {
            op_err(
                OP_GATED,
                "expected token-major [B,S,3H], depthwise [H,K] or [H,1,K], optional bias [H] and history [B,H,(K-1)*dilation]",
            )
        };
        let [batch, seq, width] = inputs[0].shape else {
            return Err(invalid());
        };
        let (batch, seq) = (*batch, *seq);
        let h = self.h;
        let state_shape = [batch, h, self.pad];
        let y_shape = [batch, seq, h];
        let bias = inputs.get(2).filter(|v| !v.is_absent());
        let past = inputs.get(3).filter(|v| !v.is_absent());
        if *width != 3 * h
            || seq.checked_add(self.pad).is_none()
            || !(inputs[1].shape == [h, self.conv_kernel]
                || inputs[1].shape == [h, 1, self.conv_kernel])
            || bias.is_some_and(|v| v.shape != [h])
            || past.is_some_and(|v| v.shape != state_shape)
            || outputs.len() > 2
            || outputs[0].shape != y_shape
            || outputs.get(1).is_some_and(|v| v.shape != state_shape)
            || batch.checked_mul(h).is_none()
        {
            return Err(invalid());
        }
        let x = host::contiguous_f32_slice(&inputs[0])?;
        let w = host::contiguous_f32_slice(&inputs[1])?;
        let bias = bias.map(host::contiguous_f32_slice).transpose()?;
        let past = past.map(host::contiguous_f32_slice).transpose()?;
        let mut ranges = [
            slice_byte_range(x),
            slice_byte_range(w),
            slice_byte_range(bias.unwrap_or_default()),
            slice_byte_range(past.unwrap_or_default()),
            0..0,
        ];
        let mut ptrs = [SendMutPtr(std::ptr::null_mut()); 2];
        for (i, out) in outputs.iter_mut().enumerate() {
            host::validate_host_output(OP_GATED, out)?;
            let len = nxrt_ir::checked_numel(out.shape).ok_or_else(invalid)?;
            if out.dtype != DataType::Float32
                || (len > 0 && !output_direct_write_eligible(out, len, &ranges[..4 + i]))
            {
                return Err(op_err(
                    OP_GATED,
                    "bind disjoint dense aligned F32 gate and state outputs",
                ));
            }
            if len > 0 {
                ptrs[i] = SendMutPtr(out.data_ptr_mut());
                if i == 0 {
                    let start = ptrs[i].0 as usize;
                    ranges[4] = start..start + len * 4;
                }
            }
        }
        // SAFETY: checked geometry and disjoint writable storage above. An
        // empty sequence retains only the incoming history.
        unsafe {
            self.run(
                batch,
                seq,
                x,
                w,
                bias,
                past,
                ptrs[0],
                (!ptrs[1].0.is_null()).then_some(ptrs[1]),
                current_shard_limit(),
            );
        }
        Ok(())
    }
}
