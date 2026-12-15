//! DFlash2 parallel block-diffusion speculative drafter ONNX graphs.
//!
//! Produces two stateless, whole-graph-fusable ONNX graphs sharing the same
//! 5-layer SWA context KV buffers managed by the Engine's `DFlash2Runner`:
//!
//! 1. **Inject graph**: projects concatenated trunk hidden tap features
//!    `[1, M, n_taps * hidden]` through `fc` + `enc.output_norm` and per-layer
//!    `(attn_k, attn_k_norm, RoPE)` and `attn_v`, returning `inject_k.{l}` and
//!    `inject_v.{l}` (`[1, kv_heads, M, head_dim]`).
//! 2. **Draft graph**: fixed static block shape `B = block_size` (8) and fixed
//!    SWA ring capacity `C = sliding_window` (2048). Runs the 5-layer dense
//!    Transformer with dynamic local causal convolution (`k = 2, g = 16`),
//!    cache-aware non-causal GQA `Attention` over `[ctx_kv, block_kv]`, shared
//!    trunk LM head, `selector_hidden`, and native `TopK(k = selector_top_k)`,
//!    emitting only `cand_vals [1, B, K]`, `cand_ids [1, B, K]`, and
//!    `gate [1, B, rank]` (~9 KiB readback).

use onnx_runtime_ir::{Attribute, DataType, Graph, TensorData};

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    gguf::dflash::{DFlash2ConvRoles, DFlash2Facts, DFlash2Metadata},
    nn::{Activation, Linear, RmsNorm, read_parameter, read_parameter_rows},
};

fn invalid(msg: impl Into<String>) -> MobiusError {
    MobiusError::InvalidArgument(msg.into())
}

pub struct BuiltDFlash2Models {
    pub inject_graph: Graph,
    pub inject_bindings: Vec<TensorBinding>,
    pub draft_graph: Graph,
    pub draft_bindings: Vec<TensorBinding>,
    pub metadata: DFlash2Metadata,
    pub cache_dtype: DataType,
}

fn slice_axis(
    op: &mut OpBuilder<'_>,
    value: &Value,
    start: i64,
    end: i64,
    axis: i64,
) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            value.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}

fn build_rope_cos_sin(
    op: &mut OpBuilder<'_>,
    positions: &Value,
    rope_dim: usize,
    rope_base: f64,
) -> Result<(Value, Value)> {
    let pos_f32 = op.cast(positions, DataType::Float32)?;
    let pos_f32 = op.onnx("Unsqueeze", &[(&pos_f32).into(), Input::Ints(&[-1])], &[])?;
    let half = rope_dim / 2;
    let mut freqs = Vec::with_capacity(half * std::mem::size_of::<f32>());
    for j in 0..half {
        let f = rope_base.powf(-2.0 * j as f64 / rope_dim as f64) as f32;
        freqs.extend_from_slice(&f.to_le_bytes());
    }
    let freq_tensor = TensorData::from_raw(DataType::Float32, vec![half], freqs);
    let angle = op.onnx(
        "Mul",
        &[(&pos_f32).into(), Input::Tensor(&freq_tensor)],
        &[],
    )?;
    let angle = op.onnx(
        "Concat",
        &[(&angle).into(), (&angle).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let cos = op.unary("Cos", &angle)?;
    let sin = op.unary("Sin", &angle)?;
    // Unsqueeze head axis so cos/sin broadcast with [1, S, heads, rope_dim].
    let cos = op.onnx("Unsqueeze", &[(&cos).into(), Input::Ints(&[2])], &[])?;
    let sin = op.onnx("Unsqueeze", &[(&sin).into(), Input::Ints(&[2])], &[])?;
    Ok((cos, sin))
}

/// Apply NeoX half-split rotary embedding to `x: [1, S, heads, head_dim]`.
fn apply_rope(
    op: &mut OpBuilder<'_>,
    x: &Value,
    cos: &Value,
    sin: &Value,
    head_dim: usize,
    rope_dim: usize,
) -> Result<Value> {
    let r = rope_dim as i64;
    let rotating = if rope_dim == head_dim {
        x.clone()
    } else {
        slice_axis(op, x, 0, r, -1)?
    };
    let left = slice_axis(op, &rotating, 0, r / 2, -1)?;
    let right = slice_axis(op, &rotating, r / 2, r, -1)?;
    let neg_right = op.unary("Neg", &right)?;
    let swapped = op.onnx(
        "Concat",
        &[(&neg_right).into(), (&left).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let a = op.onnx("Mul", &[(&rotating).into(), cos.into()], &[])?;
    let b = op.onnx("Mul", &[(&swapped).into(), sin.into()], &[])?;
    let rotated = op.add(&a, &b)?;
    if rope_dim == head_dim {
        Ok(rotated)
    } else {
        let pass = slice_axis(op, x, r, head_dim as i64, -1)?;
        op.onnx(
            "Concat",
            &[(&rotated).into(), (&pass).into()],
            &[("axis", Attribute::Int(-1))],
        )
    }
}

/// DFlash2 dynamic local causal convolution within one `block_size`-token block.
///
/// Exact ONNX equivalent of `llama_model_dflash::build_dflash2_conv`:
/// - `hidden`: `[1, B, H]`
/// - `dynamic`: `[1, B, 2 * K * G]` where `G = H / group_size`
/// - `base`: `[2, K, H]` (plain F32)
/// - `side`: `0` (pre-op conv) or `1` (post-op conv)
#[allow(clippy::too_many_arguments)]
fn build_dflash2_conv(
    op: &mut OpBuilder<'_>,
    hidden: &Value,
    dynamic: &Value,
    base_param: &Parameter,
    side: usize,
    block_size: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
) -> Result<Value> {
    let b = block_size as i64;
    let h = hidden_size as i64;
    let k = kernel_size as i64;
    let g = (hidden_size / group_size) as i64;
    let gs = group_size as i64;

    // dynamic [1, B, 2*K*G] -> rank-4 [B, 2, K, G] -> slice side -> [B, K, G, 1]
    // -> Expand [B, K, G, GS] -> [1, B, K, H] (stays <= 4D for Drift Metal whole-graph).
    let coeffs = op.reshape_to(dynamic, &[b, 2, k, g])?;
    let coeffs_side = slice_axis(op, &coeffs, side as i64, side as i64 + 1, 1)?;
    let coeffs_side = op.reshape_to(&coeffs_side, &[b, k, g, 1])?;
    let coeff_expanded = op.onnx(
        "Expand",
        &[(&coeffs_side).into(), Input::Ints(&[b, k, g, gs])],
        &[],
    )?;
    let coeff_all = op.reshape_to(&coeff_expanded, &[1, b, k, h])?;

    // base [2, K, H] -> slice side -> [1, 1, K, H]
    let base_val = read_parameter(op, base_param, DataType::Float32)?;
    let base_side = slice_axis(op, &base_val, side as i64, side as i64 + 1, 0)?;
    let base_side = op.reshape_to(&base_side, &[1, 1, k, h])?;

    let weight_all = op.add(&coeff_all, &base_side)?;
    let n_taps = kernel_size.min(block_size);

    let mut result: Option<Value> = None;
    for tap in 0..n_taps {
        let values = if tap == 0 {
            hidden.clone()
        } else {
            let prev = slice_axis(op, hidden, 0, (block_size - tap) as i64, 1)?;
            let zeros = TensorData::from_raw(
                DataType::Float32,
                vec![1, tap, hidden_size],
                vec![0u8; tap * hidden_size * std::mem::size_of::<f32>()],
            );
            op.onnx(
                "Concat",
                &[Input::Tensor(&zeros), (&prev).into()],
                &[("axis", Attribute::Int(1))],
            )?
        };
        let w_tap = slice_axis(op, &weight_all, tap as i64, tap as i64 + 1, 2)?;
        let w_tap = op.reshape_to(&w_tap, &[1, b, h])?;
        let term = op.onnx("Mul", &[(&w_tap).into(), (&values).into()], &[])?;
        result = Some(match result {
            Some(acc) => op.add(&acc, &term)?,
            None => term,
        });
    }
    result.ok_or_else(|| invalid("DFlash2 conv requires at least 1 tap"))
}

fn build_inject_graph(
    facts: &DFlash2Facts,
    limits: Limits,
    cache_dtype: DataType,
) -> Result<Graph> {
    let m = &facts.metadata;
    let enc_in = m.target_layers.len() * m.hidden_size;
    let mut graph = GraphBuilder::new(limits);
    let seq = graph.symbol("inject_tokens")?;
    let target_features = graph.input(
        "target_features",
        DataType::Float32,
        vec![1.into(), seq, enc_in.into()],
    )?;
    let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), seq])?;

    let mut op = graph.ops();
    let (cos, sin) = build_rope_cos_sin(&mut op, &positions, m.rope_dim, m.rope_base)?;

    let fc = Linear::new(Parameter::new(facts.fc.clone()), None, DataType::Float32)?;
    let enc_norm = RmsNorm::new(
        Parameter::new(facts.enc_output_norm.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let inp_g = fc.forward(&mut op, target_features)?;
    let inp_g = enc_norm.forward(&mut op, inp_g)?;

    let mut outs = Vec::with_capacity(m.num_layers * 2);
    for (i, layer) in facts.layers.iter().enumerate() {
        let wk = Linear::new(
            Parameter::new(layer.attn_k.clone()),
            None,
            DataType::Float32,
        )?;
        let wv = Linear::new(
            Parameter::new(layer.attn_v.clone()),
            None,
            DataType::Float32,
        )?;
        let k_norm = RmsNorm::new(
            Parameter::new(layer.attn_k_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let k = wk.forward(&mut op, inp_g.clone())?;
        let v = wv.forward(&mut op, inp_g.clone())?;
        let k = op.reshape_to(&k, &[0, 0, m.num_kv_heads as i64, m.head_dim as i64])?;
        let v = op.reshape_to(&v, &[0, 0, m.num_kv_heads as i64, m.head_dim as i64])?;
        let k = k_norm.forward(&mut op, k)?;
        let k = apply_rope(&mut op, &k, &cos, &sin, m.head_dim, m.rope_dim)?;
        let k = op.onnx(
            "Transpose",
            &[(&k).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let v = op.onnx(
            "Transpose",
            &[(&v).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let k = if cache_dtype != DataType::Float32 {
            op.cast(&k, cache_dtype)?
        } else {
            k
        };
        let v = if cache_dtype != DataType::Float32 {
            op.cast(&v, cache_dtype)?
        } else {
            v
        };
        outs.push((format!("inject_k.{i}"), k));
        outs.push((format!("inject_v.{i}"), v));
    }
    drop(op);
    for (name, val) in outs {
        graph.output(&name, &val)?;
    }
    graph.finish()
}

fn build_draft_graph(facts: &DFlash2Facts, limits: Limits, cache_dtype: DataType) -> Result<Graph> {
    let m = &facts.metadata;
    let b = m.block_size as i64;
    let q_width = (m.num_heads * m.head_dim) as i64;
    let kq_scale = 1.0f32 / (m.head_dim as f32).sqrt();

    let mut graph = GraphBuilder::new(limits);
    let ctx_seq = graph.symbol("ctx_tokens")?;
    let total_seq = graph.symbol("total_tokens")?;
    let input_ids = graph.input(
        "input_ids",
        DataType::Int64,
        vec![1.into(), m.block_size.into()],
    )?;
    let positions = graph.input(
        "position_ids",
        DataType::Int64,
        vec![1.into(), m.block_size.into()],
    )?;
    let attn_mask = graph.input(
        "attention_mask",
        DataType::Float32,
        vec![1.into(), 1.into(), m.block_size.into(), total_seq],
    )?;
    let mut ctx_kv = Vec::with_capacity(m.num_layers);
    for i in 0..m.num_layers {
        let ck = graph.input(
            &format!("ctx_k.{i}"),
            cache_dtype,
            vec![1.into(), m.num_kv_heads.into(), ctx_seq, m.head_dim.into()],
        )?;
        let cv = graph.input(
            &format!("ctx_v.{i}"),
            cache_dtype,
            vec![1.into(), m.num_kv_heads.into(), ctx_seq, m.head_dim.into()],
        )?;
        ctx_kv.push((ck, cv));
    }

    let mut op = graph.ops();
    let (cos, sin) = build_rope_cos_sin(&mut op, &positions, m.rope_dim, m.rope_base)?;

    let embd_param = Parameter::new(facts.token_embd.clone());
    let mut hidden = read_parameter_rows(&mut op, &embd_param, &input_ids, DataType::Float32)?;

    for (i, layer) in facts.layers.iter().enumerate() {
        let attn_norm = RmsNorm::new(
            Parameter::new(layer.attn_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let mut x = attn_norm.forward(&mut op, hidden.clone())?;

        let attn_dyn = if let Some(DFlash2ConvRoles { base, proj }) = &layer.attn_conv {
            let proj_lin = Linear::new(Parameter::new(proj.clone()), None, DataType::Float32)?;
            let dyn_val = proj_lin.forward(&mut op, x.clone())?;
            let base_p = Parameter::new(base.clone());
            x = build_dflash2_conv(
                &mut op,
                &x,
                &dyn_val,
                &base_p,
                0,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
            Some((dyn_val, base_p))
        } else {
            None
        };

        let wq = Linear::new(
            Parameter::new(layer.attn_q.clone()),
            None,
            DataType::Float32,
        )?;
        let wk = Linear::new(
            Parameter::new(layer.attn_k.clone()),
            None,
            DataType::Float32,
        )?;
        let wv = Linear::new(
            Parameter::new(layer.attn_v.clone()),
            None,
            DataType::Float32,
        )?;
        let wo = Linear::new(
            Parameter::new(layer.attn_output.clone()),
            None,
            DataType::Float32,
        )?;
        let q_norm = RmsNorm::new(
            Parameter::new(layer.attn_q_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let k_norm = RmsNorm::new(
            Parameter::new(layer.attn_k_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;

        let q = wq.forward(&mut op, x.clone())?;
        let k = wk.forward(&mut op, x.clone())?;
        let v = wv.forward(&mut op, x)?;
        let q = op.reshape_to(&q, &[1, b, m.num_heads as i64, m.head_dim as i64])?;
        let k = op.reshape_to(&k, &[1, b, m.num_kv_heads as i64, m.head_dim as i64])?;
        let v = op.reshape_to(&v, &[1, b, m.num_kv_heads as i64, m.head_dim as i64])?;
        let q = q_norm.forward(&mut op, q)?;
        let k = k_norm.forward(&mut op, k)?;
        let q = apply_rope(&mut op, &q, &cos, &sin, m.head_dim, m.rope_dim)?;
        let k = apply_rope(&mut op, &k, &cos, &sin, m.head_dim, m.rope_dim)?;

        let q = op.onnx(
            "Transpose",
            &[(&q).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let k = op.onnx(
            "Transpose",
            &[(&k).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let v = op.onnx(
            "Transpose",
            &[(&v).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;

        let (ck, cv) = &ctx_kv[i];
        let ck_f32 = if cache_dtype != DataType::Float32 {
            op.cast(ck, DataType::Float32)?
        } else {
            ck.clone()
        };
        let cv_f32 = if cache_dtype != DataType::Float32 {
            op.cast(cv, DataType::Float32)?
        } else {
            cv.clone()
        };
        let k_all = op.onnx(
            "Concat",
            &[(&ck_f32).into(), (&k).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let v_all = op.onnx(
            "Concat",
            &[(&cv_f32).into(), (&v).into()],
            &[("axis", Attribute::Int(2))],
        )?;

        let context = op.onnx(
            "Attention",
            &[
                (&q).into(),
                (&k_all).into(),
                (&v_all).into(),
                (&attn_mask).into(),
            ],
            &[("scale", Attribute::Float(kq_scale))],
        )?;
        let context = op.onnx(
            "Transpose",
            &[(&context).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let context = op.reshape_to(&context, &[1, b, q_width])?;
        let mut attn_out = wo.forward(&mut op, context)?;
        if let Some((dyn_val, base_p)) = attn_dyn {
            attn_out = build_dflash2_conv(
                &mut op,
                &attn_out,
                &dyn_val,
                &base_p,
                1,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
        }
        let ffn_inp = op.add(&attn_out, &hidden)?;

        let ffn_norm = RmsNorm::new(
            Parameter::new(layer.ffn_norm.clone()),
            m.rms_epsilon,
            DataType::Float32,
        )?;
        let mut h = ffn_norm.forward(&mut op, ffn_inp.clone())?;
        let ffn_dyn = if let Some(DFlash2ConvRoles { base, proj }) = &layer.ffn_conv {
            let proj_lin = Linear::new(Parameter::new(proj.clone()), None, DataType::Float32)?;
            let dyn_val = proj_lin.forward(&mut op, h.clone())?;
            let base_p = Parameter::new(base.clone());
            h = build_dflash2_conv(
                &mut op,
                &h,
                &dyn_val,
                &base_p,
                0,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
            Some((dyn_val, base_p))
        } else {
            None
        };

        let w_gate = Linear::new(
            Parameter::new(layer.ffn_gate.clone()),
            None,
            DataType::Float32,
        )?;
        let w_up = Linear::new(
            Parameter::new(layer.ffn_up.clone()),
            None,
            DataType::Float32,
        )?;
        let w_down = Linear::new(
            Parameter::new(layer.ffn_down.clone()),
            None,
            DataType::Float32,
        )?;
        let gate_act = w_gate.forward(&mut op, h.clone())?;
        let gate_act = Activation::Silu.forward(&mut op, gate_act)?;
        let up_act = w_up.forward(&mut op, h)?;
        let gated = op.onnx("Mul", &[(&gate_act).into(), (&up_act).into()], &[])?;
        let mut ffn_out = w_down.forward(&mut op, gated)?;
        if let Some((dyn_val, base_p)) = ffn_dyn {
            ffn_out = build_dflash2_conv(
                &mut op,
                &ffn_out,
                &dyn_val,
                &base_p,
                1,
                m.block_size,
                m.hidden_size,
                m.conv_kernel_size,
                m.conv_group_size,
            )?;
        }
        hidden = op.add(&ffn_out, &ffn_inp)?;
    }

    let final_norm = RmsNorm::new(
        Parameter::new(facts.output_norm.clone()),
        m.rms_epsilon,
        DataType::Float32,
    )?;
    let final_h = final_norm.forward(&mut op, hidden)?;
    // Only positions 1..block_size predict draft tokens; skip projecting row 0 (anchor).
    let pred_h = slice_axis(&mut op, &final_h, 1, b, 1)?;

    let lm_head = Linear::new(
        Parameter::new(facts.output_head.clone()),
        None,
        DataType::Float32,
    )?;
    let mut logits = lm_head.forward(&mut op, pred_h.clone())?;
    if (m.logit_scale - 1.0).abs() > f32::EPSILON && m.logit_scale != 0.0 {
        logits = op.onnx("Mul", &[(&logits).into(), Input::F32(m.logit_scale)], &[])?;
    }

    let sel_hidden = Linear::new(
        Parameter::new(facts.selector_hidden.clone()),
        None,
        DataType::Float32,
    )?;
    let gate = sel_hidden.forward(&mut op, pred_h)?;

    let topk_out = op.onnx_multi(
        "TopK",
        2,
        &[(&logits).into(), Input::Ints(&[m.selector_top_k as i64])],
        &[("axis", Attribute::Int(-1))],
    )?;
    let cand_vals = topk_out[0].clone();
    let cand_ids = topk_out[1].clone();

    drop(op);
    graph.output("cand_vals", &cand_vals)?;
    graph.output("cand_ids", &cand_ids)?;
    graph.output("gate", &gate)?;
    graph.finish()
}

pub fn build_dflash2_models(
    facts: &DFlash2Facts,
    limits: Limits,
    cache_dtype: DataType,
) -> Result<BuiltDFlash2Models> {
    if !matches!(cache_dtype, DataType::Float16 | DataType::Float32) {
        return Err(invalid(format!(
            "DFlash2 KV cache requires Float16 or Float32, got {cache_dtype:?}"
        )));
    }
    let inject_graph = build_inject_graph(facts, limits, cache_dtype)?;
    let draft_graph = build_draft_graph(facts, limits, cache_dtype)?;
    Ok(BuiltDFlash2Models {
        inject_graph,
        inject_bindings: facts.inject_bindings(),
        draft_graph,
        draft_bindings: facts.draft_bindings(),
        metadata: facts.metadata.clone(),
        cache_dtype,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::dflash::DFlash2LayerRoles;

    fn b_f32(name: &str, shape: &[usize]) -> TensorBinding {
        TensorBinding {
            name: name.to_owned(),
            storage_dtype: DataType::Float32,
            storage_shape: shape.to_vec(),
            logical_shape: shape.to_vec(),
            packed_format: None,
        }
    }

    #[test]
    fn builds_dflash2_inject_and_draft_graphs_with_shared_trunk_weights() {
        let metadata = DFlash2Metadata {
            num_layers: 2,
            hidden_size: 32,
            ffn_size: 64,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rope_dim: 8,
            rope_base: 10_000_000.0,
            rms_epsilon: 1e-6,
            block_size: 8,
            conv_kernel_size: 2,
            conv_group_size: 8,
            selector_rank: 16,
            selector_top_k: 4,
            logit_scale: 1.0,
            sliding_window: 64,
            causal_attn: true,
            mask_token_id: 63,
            vocab_size: 64,
            target_layers: vec![4, 8],
            shared_token_embd: true,
            shared_output_head: true,
            shared_tied_output_head: false,
        };
        let mut layers = Vec::new();
        for i in 0..2 {
            layers.push(DFlash2LayerRoles {
                attn_norm: b_f32(&format!("blk.{i}.attn_norm.weight"), &[32]),
                attn_q: b_f32(&format!("blk.{i}.attn_q.weight"), &[32, 32]),
                attn_k: b_f32(&format!("blk.{i}.attn_k.weight"), &[16, 32]),
                attn_v: b_f32(&format!("blk.{i}.attn_v.weight"), &[16, 32]),
                attn_output: b_f32(&format!("blk.{i}.attn_output.weight"), &[32, 32]),
                attn_q_norm: b_f32(&format!("blk.{i}.attn_q_norm.weight"), &[8]),
                attn_k_norm: b_f32(&format!("blk.{i}.attn_k_norm.weight"), &[8]),
                attn_conv: Some(DFlash2ConvRoles {
                    base: b_f32(&format!("blk.{i}.attn_conv_base"), &[2, 2, 32]),
                    proj: b_f32(&format!("blk.{i}.attn_conv_proj.weight"), &[16, 32]),
                }),
                ffn_norm: b_f32(&format!("blk.{i}.ffn_norm.weight"), &[32]),
                ffn_gate: b_f32(&format!("blk.{i}.ffn_gate.weight"), &[64, 32]),
                ffn_up: b_f32(&format!("blk.{i}.ffn_up.weight"), &[64, 32]),
                ffn_down: b_f32(&format!("blk.{i}.ffn_down.weight"), &[32, 64]),
                ffn_conv: Some(DFlash2ConvRoles {
                    base: b_f32(&format!("blk.{i}.ffn_conv_base"), &[2, 2, 32]),
                    proj: b_f32(&format!("blk.{i}.ffn_conv_proj.weight"), &[16, 32]),
                }),
            });
        }
        let facts = DFlash2Facts {
            metadata,
            token_embd: b_f32("token_embd.weight", &[64, 32]),
            output_head: b_f32("output.weight", &[64, 32]),
            fc: b_f32("fc.weight", &[32, 64]),
            enc_output_norm: b_f32("enc.output_norm.weight", &[32]),
            output_norm: b_f32("output_norm.weight", &[32]),
            selector_hidden: b_f32("selector_hidden.weight", &[16, 32]),
            selector_predecessor: b_f32("selector_predecessor.weight", &[64, 16]),
            selector_successor: b_f32("selector_successor.weight", &[64, 16]),
            layers,
        };
        let limits = Limits {
            max_nodes: 4096,
            max_inline_bytes: 1 << 20,
        };
        let built = build_dflash2_models(&facts, limits, DataType::Float16).unwrap();
        assert_eq!(built.inject_graph.inputs.len(), 2);
        assert_eq!(built.inject_graph.outputs.len(), 4);
        assert_eq!(built.draft_graph.inputs.len(), 3 + 4);
        assert_eq!(built.draft_graph.outputs.len(), 3);
        assert!(
            built
                .draft_graph
                .nodes
                .values()
                .any(|n| n.op_type == "TopK")
        );
        assert!(
            built
                .draft_graph
                .nodes
                .values()
                .any(|n| n.op_type == "Attention")
        );
    }
}
