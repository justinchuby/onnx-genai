#!/usr/bin/env python3
"""Build a runnable ONNX IR 14 / opset 29 ACE-Music-V1-Flash test package.

Uses `onnx_ir` and `onnxscript` (with `onnxruntime/mobius` conventions) to emit
opset-29 ONNX TextFormat models (`*.onnx.textproto`) for components of
ACE-Music/ACE-Music-V1-Flash at compact dimensions so it runs end-to-end on the
pure-Rust Native CPU backend in milliseconds:

- text_tower.onnx         : Qwen3.5 text encoder (Gather + RMSNormalization + projection)
- lm_prelude.onnx         : Prelude block with hybrid full KV + GatedDeltaNet SSM + causal conv
- lm_recurrent_block.onnx : Shared recurrent block with real `orthoinj` boundary injection
                            (acemusic/backend/pytorch/loop_boundary.py) + RMSNorm + SiLU MLP +
                            hybrid KV / SSM / causal conv state, invoked across multiple passes
                            using the exact same weights and independent per-pass state groups
- lm_coda.onnx            : Coda block + LM head projection with hybrid coda state
- window_gate.onnx        : Overlapping streaming audio window ring buffer & trigger
- dit_step.onnx           : Flow-matching DiT step conditioned on music tokens + text_cond + step
- audio_decoder.onnx      : EAR-VAE2 SnakeBeta + ConvTranspose 48 kHz stereo PCM decoder
- inference_metadata.yaml : Unified v1 metadata with compact port_templates, state_groups,
                            carried_groups, and an advisory DSpark extension
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
from onnxscript import BOOL, FLOAT, INT64, script
from onnxscript.values import Opset

op = Opset("", 29)

OPSET = 29
IR_VERSION = 14

# Compact dimensions preserving every rank, dtype, and architectural invariant.
VOCAB = 32
TEXT_HIDDEN = 16
HIDDEN = 16
KV_HEADS = 2
HEAD_DIM = 8
SSM_HEADS = 2
SSM_DIM = 4
CONV_K = 4
WINDOW_FRAMES = 4
LATENT_CH = 8
SAMPLES_PER_FRAME = 4  # stereo output: [batch, 2, WINDOW_FRAMES * SAMPLES_PER_FRAME]


def _const_f32(arr: np.ndarray, name: str) -> ir.Value:
    return ir.val(name, const_value=ir.tensor(arr.astype(np.float32)))


def _finalize_opset29(proto: onnx.ModelProto, path: Path) -> None:
    proto.ir_version = IR_VERSION
    del proto.opset_import[:]
    imp = proto.opset_import.add()
    imp.domain = ""
    imp.version = OPSET
    onnx.checker.check_model(proto, full_check=True)
    onnx.save(proto, str(path), format="textproto")


def build_text_tower(rng: np.random.Generator, out_dir: Path) -> None:
    embed_w = (rng.standard_normal((VOCAB, TEXT_HIDDEN)) * 0.1).astype(np.float32)
    norm_w = np.ones((TEXT_HIDDEN,), dtype=np.float32)
    proj_w = (rng.standard_normal((TEXT_HIDDEN, TEXT_HIDDEN)) * 0.1).astype(np.float32)

    @script(opset=op)
    def text_tower(text_ids):
        emb_tbl = op.Constant(value=onnx.numpy_helper.from_array(embed_w, "embed_w"))
        nw = op.Constant(value=onnx.numpy_helper.from_array(norm_w, "norm_w"))
        pw = op.Constant(value=onnx.numpy_helper.from_array(proj_w, "proj_w"))
        h = op.Gather(emb_tbl, text_ids, axis=0)
        h = op.RMSNormalization(h, nw, axis=-1, epsilon=1e-6)
        text_cond = op.MatMul(h, pw)
        return text_cond

    proto = text_tower.to_model_proto(
        input_types=[INT64["batch", "text_seq"]],
        output_types=[FLOAT["batch", "text_seq", TEXT_HIDDEN]],
    )
    _finalize_opset29(proto, out_dir / "text_tower.onnx.textproto")


def build_lm_prelude(rng: np.random.Generator, out_dir: Path) -> None:
    embed_w = (rng.standard_normal((VOCAB, HIDDEN)) * 0.25).astype(np.float32)
    norm_w = np.ones((HIDDEN,), dtype=np.float32)
    proj_w = (rng.standard_normal((HIDDEN, HIDDEN)) * 0.15).astype(np.float32)
    init_w = (rng.standard_normal((HIDDEN, HIDDEN)) * 0.25).astype(np.float32)
    kv_w = (rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)) * 0.15).astype(np.float32)
    v_w = (rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)) * 0.15).astype(np.float32)
    ssm_decay = np.array(0.95, dtype=np.float32)

    @script(opset=op)
    def lm_prelude(input_ids, past_key, past_value, ssm_in, conv_in):
        emb_tbl = op.Constant(value=onnx.numpy_helper.from_array(embed_w, "embed_w"))
        nw = op.Constant(value=onnx.numpy_helper.from_array(norm_w, "norm_w"))
        pw = op.Constant(value=onnx.numpy_helper.from_array(proj_w, "proj_w"))
        iw = op.Constant(value=onnx.numpy_helper.from_array(init_w, "init_w"))
        kvw = op.Constant(value=onnx.numpy_helper.from_array(kv_w, "kv_w"))
        vw = op.Constant(value=onnx.numpy_helper.from_array(v_w, "v_w"))
        decay = op.Constant(value=onnx.numpy_helper.from_array(ssm_decay, "ssm_decay"))
        c1 = op.Constant(value_ints=[1])
        c2 = op.Constant(value_ints=[2])
        c3 = op.Constant(value_ints=[3])
        c_neg1 = op.Constant(value_ints=[-1])
        c_heads = op.Constant(value_ints=[KV_HEADS, HEAD_DIM])
        c_conv_end = op.Constant(value_ints=[CONV_K])
        c_ctx_shape = op.Constant(value_ints=[1, HIDDEN])
        c_ssm_ctx_shape = op.Constant(value_ints=[1, SSM_HEADS * SSM_DIM])

        h = op.Gather(emb_tbl, input_ids, axis=0)
        h_norm = op.RMSNormalization(h, nw, axis=-1, epsilon=1e-6)
        hidden_base = op.Add(h, op.MatMul(h_norm, pw))

        # Produce K/V and append along sequence axis=2; fold KV history back into hidden.
        b_dim = op.Shape(hidden_base, start=0, end=1)
        s_dim = op.Shape(hidden_base, start=1, end=2)
        k_4d = op.Transpose(op.Reshape(op.MatMul(h_norm, kvw), op.Concat(b_dim, s_dim, c_heads, axis=0)), perm=[0, 2, 1, 3])
        v_4d = op.Transpose(op.Reshape(op.MatMul(h_norm, vw), op.Concat(b_dim, s_dim, c_heads, axis=0)), perm=[0, 2, 1, 3])
        present_key = op.Concat(past_key, k_4d, axis=2)
        present_value = op.Concat(past_value, v_4d, axis=2)
        kv_ctx = op.Reshape(
            op.Add(op.ReduceMean(present_key, c2, keepdims=0), op.ReduceMean(present_value, c2, keepdims=0)),
            op.Concat(b_dim, c_ctx_shape, axis=0),
        )

        # GatedDeltaNet recurrent SSM state update + readout.
        last_h = op.Slice(hidden_base, c_neg1, op.Constant(value_ints=[999999]), c1, c1)  # [B, 1, H]
        ssm_delta = op.Reshape(last_h, op.Concat(b_dim, op.Constant(value_ints=[SSM_HEADS, SSM_DIM, 2]), axis=0))
        ssm_pad = op.Concat(ssm_delta, ssm_delta, axis=3)  # [B, SSM_HEADS, SSM_DIM, SSM_DIM]
        ssm_out = op.Add(op.Mul(ssm_in, decay), op.Mul(ssm_pad, op.Constant(value_float=0.15)))
        ssm_half = op.Reshape(op.ReduceMean(ssm_out, c3, keepdims=0), op.Concat(b_dim, c_ssm_ctx_shape, axis=0))
        ssm_ctx = op.Concat(ssm_half, ssm_half, axis=2)

        # Causal conv ring buffer update [B, HIDDEN, CONV_K] + readout.
        conv_tail = op.Slice(conv_in, c1, c_conv_end, c2, c1)
        new_col = op.Transpose(last_h, perm=[0, 2, 1])
        conv_out = op.Concat(conv_tail, new_col, axis=2)
        conv_ctx = op.Reshape(op.ReduceMean(conv_out, c2, keepdims=0), op.Concat(b_dim, c_ctx_shape, axis=0))

        # Combine prior state readouts into prelude_write, and emit a distinct
        # non-collinear init_state for pass-0 orthoinj (matching upstream's
        # separate initial recurrent state vs projected prelude write).
        state_ctx = op.Mul(op.Add(op.Add(kv_ctx, ssm_ctx), conv_ctx), op.Constant(value_float=0.25))
        hidden = op.Add(hidden_base, state_ctx)
        init_state = op.Add(op.MatMul(h_norm, iw), state_ctx)

        return hidden, init_state, present_key, present_value, ssm_out, conv_out

    proto = lm_prelude.to_model_proto(
        input_types=[
            INT64["batch", "sequence"],
            FLOAT["batch", KV_HEADS, "past_seq", HEAD_DIM],
            FLOAT["batch", KV_HEADS, "past_seq", HEAD_DIM],
            FLOAT["batch", SSM_HEADS, SSM_DIM, SSM_DIM],
            FLOAT["batch", HIDDEN, CONV_K],
        ],
        output_types=[
            FLOAT["batch", "sequence", HIDDEN],
            FLOAT["batch", "sequence", HIDDEN],
            FLOAT["batch", KV_HEADS, "total_seq", HEAD_DIM],
            FLOAT["batch", KV_HEADS, "total_seq", HEAD_DIM],
            FLOAT["batch", SSM_HEADS, SSM_DIM, SSM_DIM],
            FLOAT["batch", HIDDEN, CONV_K],
        ],
    )
    # Rename graph I/O to exact dot-separated port names matching port_templates.
    in_names = ["input_ids", "past_key.0", "past_value.0", "ssm_in.0", "conv_in.0"]
    out_names = ["hidden", "init_state", "present_key.0", "present_value.0", "ssm_out.0", "conv_out.0"]
    _rename_graph_io(proto, in_names, out_names)
    _finalize_opset29(proto, out_dir / "lm_prelude.onnx.textproto")


def build_lm_recurrent_block(rng: np.random.Generator, out_dir: Path) -> None:
    """Shared recurrent transformer block implementing exact `orthoinj` loop boundary."""
    norm_w = np.ones((HIDDEN,), dtype=np.float32)
    gate_w = (rng.standard_normal((HIDDEN, HIDDEN)) * 0.15).astype(np.float32)
    up_w = (rng.standard_normal((HIDDEN, HIDDEN)) * 0.15).astype(np.float32)
    down_w = (rng.standard_normal((HIDDEN, HIDDEN)) * 0.15).astype(np.float32)
    kv_w = (rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)) * 0.15).astype(np.float32)
    v_w = (rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)) * 0.15).astype(np.float32)
    decay_val = np.array(0.9, dtype=np.float32)
    ortho_eps = np.array(1e-6, dtype=np.float32)

    @script(opset=op)
    def lm_recurrent_block(state_in, prelude_write, past_key, past_value, ssm_in, conv_in):
        nw = op.Constant(value=onnx.numpy_helper.from_array(norm_w, "norm_w"))
        gw = op.Constant(value=onnx.numpy_helper.from_array(gate_w, "gate_w"))
        uw = op.Constant(value=onnx.numpy_helper.from_array(up_w, "up_w"))
        dw = op.Constant(value=onnx.numpy_helper.from_array(down_w, "down_w"))
        kvw = op.Constant(value=onnx.numpy_helper.from_array(kv_w, "kv_w"))
        vw = op.Constant(value=onnx.numpy_helper.from_array(v_w, "v_w"))
        decay = op.Constant(value=onnx.numpy_helper.from_array(decay_val, "decay"))
        eps = op.Constant(value=onnx.numpy_helper.from_array(ortho_eps, "ortho_eps"))
        axis_last = op.Constant(value_ints=[-1])
        c1 = op.Constant(value_ints=[1])
        c2 = op.Constant(value_ints=[2])
        c3 = op.Constant(value_ints=[3])
        c_neg1 = op.Constant(value_ints=[-1])
        c_heads = op.Constant(value_ints=[KV_HEADS, HEAD_DIM])
        c_conv_end = op.Constant(value_ints=[CONV_K])
        c_ctx_shape = op.Constant(value_ints=[1, HIDDEN])
        c_ssm_ctx_shape = op.Constant(value_ints=[1, SSM_HEADS * SSM_DIM])

        # Exact ACE-Music-V1-Flash orthogonal injection (`loop_boundary.py::inject`):
        #   retained = state * decay
        #   coeff = sum(retained * write, -1) / (sum(write^2, -1) + eps)
        #   h = (retained - coeff * write) + write
        retained = op.Mul(state_in, decay)
        dot_rw = op.ReduceSum(op.Mul(retained, prelude_write), axis_last, keepdims=1)
        dot_ww = op.ReduceSum(op.Mul(prelude_write, prelude_write), axis_last, keepdims=1)
        coeff = op.Div(dot_rw, op.Add(dot_ww, eps))
        injected = op.Add(op.Sub(retained, op.Mul(coeff, prelude_write)), prelude_write)

        # RMSNorm + SwiGLU MLP + residual.
        h_norm = op.RMSNormalization(injected, nw, axis=-1, epsilon=1e-6)
        gate = op.MatMul(h_norm, gw)
        silu_gate = op.Mul(gate, op.Sigmoid(gate))
        mlp_out = op.MatMul(op.Mul(silu_gate, op.MatMul(h_norm, uw)), dw)
        hidden_base = op.Add(injected, mlp_out)

        # Per-pass hybrid state updates (KV + SSM + conv) folded back into hidden
        # so cross-pass state corruption directly alters downstream activations.
        b_dim = op.Shape(hidden_base, start=0, end=1)
        s_dim = op.Shape(hidden_base, start=1, end=2)
        k_4d = op.Transpose(op.Reshape(op.MatMul(h_norm, kvw), op.Concat(b_dim, s_dim, c_heads, axis=0)), perm=[0, 2, 1, 3])
        v_4d = op.Transpose(op.Reshape(op.MatMul(h_norm, vw), op.Concat(b_dim, s_dim, c_heads, axis=0)), perm=[0, 2, 1, 3])
        present_key = op.Concat(past_key, k_4d, axis=2)
        present_value = op.Concat(past_value, v_4d, axis=2)
        kv_ctx = op.Reshape(
            op.Add(op.ReduceMean(present_key, c2, keepdims=0), op.ReduceMean(present_value, c2, keepdims=0)),
            op.Concat(b_dim, c_ctx_shape, axis=0),
        )

        last_h = op.Slice(hidden_base, c_neg1, op.Constant(value_ints=[999999]), c1, c1)
        ssm_delta = op.Reshape(last_h, op.Concat(b_dim, op.Constant(value_ints=[SSM_HEADS, SSM_DIM, 2]), axis=0))
        ssm_pad = op.Concat(ssm_delta, ssm_delta, axis=3)
        ssm_out = op.Add(op.Mul(ssm_in, decay), op.Mul(ssm_pad, op.Constant(value_float=0.15)))
        ssm_half = op.Reshape(op.ReduceMean(ssm_out, c3, keepdims=0), op.Concat(b_dim, c_ssm_ctx_shape, axis=0))
        ssm_ctx = op.Concat(ssm_half, ssm_half, axis=2)

        conv_tail = op.Slice(conv_in, c1, c_conv_end, c2, c1)
        new_col = op.Transpose(last_h, perm=[0, 2, 1])
        conv_out = op.Concat(conv_tail, new_col, axis=2)
        conv_ctx = op.Reshape(op.ReduceMean(conv_out, c2, keepdims=0), op.Concat(b_dim, c_ctx_shape, axis=0))

        state_ctx = op.Mul(op.Add(op.Add(kv_ctx, ssm_ctx), conv_ctx), op.Constant(value_float=0.25))
        hidden = op.Add(hidden_base, state_ctx)

        return hidden, present_key, present_value, ssm_out, conv_out

    proto = lm_recurrent_block.to_model_proto(
        input_types=[
            FLOAT["batch", "sequence", HIDDEN],
            FLOAT["batch", "sequence", HIDDEN],
            FLOAT["batch", KV_HEADS, "past_seq", HEAD_DIM],
            FLOAT["batch", KV_HEADS, "past_seq", HEAD_DIM],
            FLOAT["batch", SSM_HEADS, SSM_DIM, SSM_DIM],
            FLOAT["batch", HIDDEN, CONV_K],
        ],
        output_types=[
            FLOAT["batch", "sequence", HIDDEN],
            FLOAT["batch", KV_HEADS, "total_seq", HEAD_DIM],
            FLOAT["batch", KV_HEADS, "total_seq", HEAD_DIM],
            FLOAT["batch", SSM_HEADS, SSM_DIM, SSM_DIM],
            FLOAT["batch", HIDDEN, CONV_K],
        ],
    )
    _rename_graph_io(
        proto,
        ["state_in", "prelude_write", "past_key.0", "past_value.0", "ssm_in.0", "conv_in.0"],
        ["hidden", "present_key.0", "present_value.0", "ssm_out.0", "conv_out.0"],
    )
    _finalize_opset29(proto, out_dir / "lm_recurrent_block.onnx.textproto")


def build_lm_coda(rng: np.random.Generator, out_dir: Path) -> None:
    norm_w = np.ones((HIDDEN,), dtype=np.float32)
    lm_head_w = (rng.standard_normal((HIDDEN, VOCAB)) * 0.25).astype(np.float32)
    kv_w = (rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)) * 0.15).astype(np.float32)
    v_w = (rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)) * 0.15).astype(np.float32)
    decay_val = np.array(0.95, dtype=np.float32)

    @script(opset=op)
    def lm_coda(hidden, past_key, past_value, ssm_in, conv_in):
        nw = op.Constant(value=onnx.numpy_helper.from_array(norm_w, "norm_w"))
        hw = op.Constant(value=onnx.numpy_helper.from_array(lm_head_w, "lm_head_w"))
        kvw = op.Constant(value=onnx.numpy_helper.from_array(kv_w, "kv_w"))
        vw = op.Constant(value=onnx.numpy_helper.from_array(v_w, "v_w"))
        decay = op.Constant(value=onnx.numpy_helper.from_array(decay_val, "decay"))
        c1 = op.Constant(value_ints=[1])
        c2 = op.Constant(value_ints=[2])
        c3 = op.Constant(value_ints=[3])
        c_neg1 = op.Constant(value_ints=[-1])
        c_heads = op.Constant(value_ints=[KV_HEADS, HEAD_DIM])
        c_conv_end = op.Constant(value_ints=[CONV_K])
        c_ctx_shape = op.Constant(value_ints=[1, HIDDEN])
        c_ssm_ctx_shape = op.Constant(value_ints=[1, SSM_HEADS * SSM_DIM])

        h_norm = op.RMSNormalization(hidden, nw, axis=-1, epsilon=1e-6)

        b_dim = op.Shape(hidden, start=0, end=1)
        s_dim = op.Shape(hidden, start=1, end=2)
        k_4d = op.Transpose(op.Reshape(op.MatMul(h_norm, kvw), op.Concat(b_dim, s_dim, c_heads, axis=0)), perm=[0, 2, 1, 3])
        v_4d = op.Transpose(op.Reshape(op.MatMul(h_norm, vw), op.Concat(b_dim, s_dim, c_heads, axis=0)), perm=[0, 2, 1, 3])
        present_key = op.Concat(past_key, k_4d, axis=2)
        present_value = op.Concat(past_value, v_4d, axis=2)
        kv_ctx = op.Reshape(
            op.Add(op.ReduceMean(present_key, c2, keepdims=0), op.ReduceMean(present_value, c2, keepdims=0)),
            op.Concat(b_dim, c_ctx_shape, axis=0),
        )

        last_h = op.Slice(hidden, c_neg1, op.Constant(value_ints=[999999]), c1, c1)
        ssm_delta = op.Reshape(last_h, op.Concat(b_dim, op.Constant(value_ints=[SSM_HEADS, SSM_DIM, 2]), axis=0))
        ssm_pad = op.Concat(ssm_delta, ssm_delta, axis=3)
        ssm_out = op.Add(op.Mul(ssm_in, decay), op.Mul(ssm_pad, op.Constant(value_float=0.15)))
        ssm_half = op.Reshape(op.ReduceMean(ssm_out, c3, keepdims=0), op.Concat(b_dim, c_ssm_ctx_shape, axis=0))
        ssm_ctx = op.Concat(ssm_half, ssm_half, axis=2)

        conv_tail = op.Slice(conv_in, c1, c_conv_end, c2, c1)
        new_col = op.Transpose(last_h, perm=[0, 2, 1])
        conv_out = op.Concat(conv_tail, new_col, axis=2)
        conv_ctx = op.Reshape(op.ReduceMean(conv_out, c2, keepdims=0), op.Concat(b_dim, c_ctx_shape, axis=0))

        state_ctx = op.Mul(op.Add(op.Add(kv_ctx, ssm_ctx), conv_ctx), op.Constant(value_float=0.25))
        logits = op.MatMul(op.Add(h_norm, state_ctx), hw)

        return logits, present_key, present_value, ssm_out, conv_out

    proto = lm_coda.to_model_proto(
        input_types=[
            FLOAT["batch", "sequence", HIDDEN],
            FLOAT["batch", KV_HEADS, "past_seq", HEAD_DIM],
            FLOAT["batch", KV_HEADS, "past_seq", HEAD_DIM],
            FLOAT["batch", SSM_HEADS, SSM_DIM, SSM_DIM],
            FLOAT["batch", HIDDEN, CONV_K],
        ],
        output_types=[
            FLOAT["batch", "sequence", VOCAB],
            FLOAT["batch", KV_HEADS, "total_seq", HEAD_DIM],
            FLOAT["batch", KV_HEADS, "total_seq", HEAD_DIM],
            FLOAT["batch", SSM_HEADS, SSM_DIM, SSM_DIM],
            FLOAT["batch", HIDDEN, CONV_K],
        ],
    )
    _rename_graph_io(
        proto,
        ["hidden", "past_key.0", "past_value.0", "ssm_in.0", "conv_in.0"],
        ["logits", "present_key.0", "present_value.0", "ssm_out.0", "conv_out.0"],
    )
    _finalize_opset29(proto, out_dir / "lm_coda.onnx.textproto")


def build_window_gate(out_dir: Path) -> None:
    """Overlapping streaming window buffer & trigger (first window at 4 frames, then every +2)."""

    @script(opset=op)
    def window_gate(token, buffer_in, cursor_in):
        c1 = op.Constant(value_ints=[1])
        c_end = op.Constant(value_ints=[WINDOW_FRAMES])
        c_one = op.Constant(value_int=1)
        c_win = op.Constant(value_int=WINDOW_FRAMES)
        c_hop = op.Constant(value_int=2)
        c_zero = op.Constant(value_int=0)

        # Shift buffer left by 1 and append the newly sampled token [B, 1].
        tail = op.Slice(buffer_in, c1, c_end, c1, c1)
        last_tok = op.Slice(token, op.Constant(value_ints=[-1]), op.Constant(value_ints=[999999]), c1, c1)
        buffer_out = op.Concat(tail, last_tok, axis=1)
        cursor_out = op.Add(cursor_in, c_one)

        # Trigger at frame >= WINDOW_FRAMES and (cursor - WINDOW_FRAMES) % hop == 0.
        first_row = op.Squeeze(op.Slice(cursor_out, op.Constant(value_ints=[0]), c1, op.Constant(value_ints=[0]), c1), op.Constant(value_ints=[0]))
        ge_win = op.GreaterOrEqual(first_row, c_win)
        rem = op.Mod(op.Sub(first_row, c_win), c_hop)
        on_hop = op.Equal(rem, c_zero)
        window_ready = op.And(ge_win, on_hop)
        return buffer_out, cursor_out, window_ready

    proto = window_gate.to_model_proto(
        input_types=[
            INT64["batch", "sequence"],
            INT64["batch", WINDOW_FRAMES],
            INT64["batch"],
        ],
        output_types=[
            INT64["batch", WINDOW_FRAMES],
            INT64["batch"],
            BOOL[()],
        ],
    )
    _finalize_opset29(proto, out_dir / "window_gate.onnx.textproto")


def build_dit_step(rng: np.random.Generator, out_dir: Path) -> None:
    """Flow-matching DiT Euler step conditioned on music tokens, text_cond, and step_index."""
    tok_emb = (rng.standard_normal((VOCAB, LATENT_CH)) * 0.1).astype(np.float32)
    text_proj = (rng.standard_normal((TEXT_HIDDEN, LATENT_CH)) * 0.1).astype(np.float32)
    vel_w = (rng.standard_normal((LATENT_CH, LATENT_CH)) * 0.05).astype(np.float32)

    @script(opset=op)
    def dit_step(latent_in, music_tokens, text_cond, step_index):
        te = op.Constant(value=onnx.numpy_helper.from_array(tok_emb, "tok_emb"))
        tp = op.Constant(value=onnx.numpy_helper.from_array(text_proj, "text_proj"))
        vw = op.Constant(value=onnx.numpy_helper.from_array(vel_w, "vel_w"))
        dt = op.Constant(value_float=0.25)

        # Music token conditioning [B, WINDOW_FRAMES, LATENT_CH] -> [B, LATENT_CH, WINDOW_FRAMES]
        m_cond = op.Transpose(op.Gather(te, music_tokens, axis=0), perm=[0, 2, 1])
        # Pooled text conditioning [B, TEXT_HIDDEN] -> [B, LATENT_CH, 1]
        t_pool = op.ReduceMean(text_cond, op.Constant(value_ints=[1]), keepdims=0)
        t_cond = op.Unsqueeze(op.MatMul(t_pool, tp), op.Constant(value_ints=[2]))
        # Timestep modulation scalar
        t_scale = op.Mul(op.Cast(step_index, to=onnx.TensorProto.FLOAT), op.Constant(value_float=0.1))

        x = op.Add(op.Add(latent_in, m_cond), t_cond)
        x_t = op.Transpose(x, perm=[0, 2, 1])
        v = op.Transpose(op.MatMul(x_t, vw), perm=[0, 2, 1])
        v = op.Mul(v, op.Add(op.Constant(value_float=1.0), t_scale))
        latent_out = op.Add(latent_in, op.Mul(v, dt))
        return latent_out

    proto = dit_step.to_model_proto(
        input_types=[
            FLOAT["batch", LATENT_CH, WINDOW_FRAMES],
            INT64["batch", WINDOW_FRAMES],
            FLOAT["batch", "text_seq", TEXT_HIDDEN],
            INT64[1],
        ],
        output_types=[
            FLOAT["batch", LATENT_CH, WINDOW_FRAMES],
        ],
    )
    _finalize_opset29(proto, out_dir / "dit_step.onnx.textproto")


def build_audio_decoder(rng: np.random.Generator, out_dir: Path) -> None:
    """EAR-VAE2-style SnakeBeta + ConvTranspose1d stereo 48 kHz PCM decoder."""
    alpha = np.ones((1, LATENT_CH, 1), dtype=np.float32) * 1.2
    inv_beta = np.ones((1, LATENT_CH, 1), dtype=np.float32) * 0.5
    # ConvTranspose1d: [in_ch=LATENT_CH, out_ch=2, kernel=SAMPLES_PER_FRAME], stride=SAMPLES_PER_FRAME
    up_w = (rng.standard_normal((LATENT_CH, 2, SAMPLES_PER_FRAME)) * 0.1).astype(np.float32)
    up_b = np.zeros((2,), dtype=np.float32)

    @script(opset=op)
    def audio_decoder(latent):
        a = op.Constant(value=onnx.numpy_helper.from_array(alpha, "alpha"))
        ib = op.Constant(value=onnx.numpy_helper.from_array(inv_beta, "inv_beta"))
        w = op.Constant(value=onnx.numpy_helper.from_array(up_w, "up_w"))
        b = op.Constant(value=onnx.numpy_helper.from_array(up_b, "up_b"))

        # SnakeBeta1d: x + sin^2(alpha * x) / beta
        s = op.Sin(op.Mul(latent, a))
        act = op.Add(latent, op.Mul(op.Mul(s, s), ib))
        pcm = op.Tanh(op.ConvTranspose(act, w, b, strides=[SAMPLES_PER_FRAME]))
        return pcm

    proto = audio_decoder.to_model_proto(
        input_types=[
            FLOAT["batch", LATENT_CH, WINDOW_FRAMES],
        ],
        output_types=[
            FLOAT["batch", 2, WINDOW_FRAMES * SAMPLES_PER_FRAME],
        ],
    )
    _finalize_opset29(proto, out_dir / "audio_decoder.onnx.textproto")


def build_greedy_policy(out_dir: Path) -> None:
    """Pure ONNX opset-29 greedy token policy (for pure-workflow Native runs without host sampling)."""

    @script(opset=op)
    def token_policy(logits):
        c_neg1 = op.Constant(value_ints=[-1])
        c1 = op.Constant(value_ints=[1])
        last = op.Slice(logits, c_neg1, op.Constant(value_ints=[999999]), c1, c1)  # [B, 1, V]
        token = op.ArgMax(last, axis=-1, keepdims=0)  # [B, 1]
        b_dim = op.Shape(token, start=0, end=1)
        active = op.ConstantOfShape(b_dim, value=onnx.numpy_helper.from_array(np.array([True], dtype=np.bool_)))
        done = op.ConstantOfShape(b_dim, value=onnx.numpy_helper.from_array(np.array([False], dtype=np.bool_)))
        accepted_len = op.ConstantOfShape(b_dim, value=onnx.numpy_helper.from_array(np.array([1], dtype=np.int64)))
        return token, active, done, accepted_len

    proto = token_policy.to_model_proto(
        input_types=[
            FLOAT["batch", "sequence", VOCAB],
        ],
        output_types=[
            INT64["batch", 1],
            BOOL["batch"],
            BOOL["batch"],
            INT64["batch"],
        ],
    )
    _finalize_opset29(proto, out_dir / "token_policy.onnx.textproto")


def _rename_graph_io(proto: onnx.ModelProto, in_names: list[str], out_names: list[str]) -> None:
    rename = {}
    for inp, new_name in zip(proto.graph.input, in_names):
        if inp.name != new_name:
            rename[inp.name] = new_name
            inp.name = new_name
    for out, new_name in zip(proto.graph.output, out_names):
        if out.name != new_name:
            rename[out.name] = new_name
            out.name = new_name
    for node in proto.graph.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
        for i, name in enumerate(node.output):
            if name in rename:
                node.output[i] = rename[name]


def write_metadata(out_dir: Path) -> None:
    yaml = f"""schema_version: v1
hardware_requirements:
  weight_memory_mb: 1.0
  max_activation_memory_mb: 4.0
  static_shapes_only: false
  required_dtypes: [float32]
extensions:
  pkg.nxrt.dspark-block:
    version: "1"
    requirement: ignorable
    config:
      block_size: 8
      mask_token_id: 31
      enable_confidence_head: true
      confidence_head_with_markov: true
      markov_rank: 16
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract: {{ dtype: int64, shape: [batch, sequence], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: runtime, version: "1.0", role: prompt_tokens }}
        source: {{ kind: request }}
      request.text_cond_ids:
        contract: {{ dtype: int64, shape: [batch, text_seq], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: application, name: text_cond_ids }}
      request.max_iterations:
        contract: {{ dtype: int64, shape: [1] }}
        role: {{ kind: runtime, version: "1.0", role: max_iterations }}
        source: {{ kind: request }}
        required: false
        default: 8
      package.sequence_capacity:
        contract: {{ dtype: int64, shape: [1] }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 1024
      package.kv_growth:
        contract: {{ dtype: int64, shape: [1] }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 16
      package.dit_steps:
        contract: {{ dtype: int64, shape: [1] }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 4
      package.dit_continue:
        contract: {{ dtype: bool, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: true
      package.dit_noise_seed:
        contract: {{ dtype: float32, shape: [batch, {LATENT_CH}, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 0.0
      package.active:
        contract: {{ dtype: bool, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: true
      package.done:
        contract: {{ dtype: bool, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: false
      package.accepted_len:
        contract: {{ dtype: int64, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 0
      package.window_buffer_init:
        contract: {{ dtype: int64, shape: [batch, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 0
      package.window_cursor_init:
        contract: {{ dtype: int64, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 0
      package.kv_empty_seed:
        contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, 0, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: {{ kind: opaque }}
        source: {{ kind: literal }}
        required: false
        default: 0.0
    outputs:
      tokens:
        contract: {{ dtype: int64, shape: [batch, generated], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: tokens
        stage: pre_adapter
      audio:
        contract: {{ dtype: float32, shape: [batch, 2, audio_samples], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
        role: audio
        stage: pre_adapter
        media:
          container: raw
          encoding: pcm_f32_le
          sample_rate_hz: 48000
          channels: 2
          delivery: streaming
    components:
      text_tower:
        implementation: {{ kind: onnx, artifact: text_tower.onnx.textproto }}
        ports:
          inputs:
            text_ids: {{ dtype: int64, shape: [batch, text_seq], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          outputs:
            text_cond: {{ dtype: float32, shape: [batch, text_seq, {TEXT_HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
      lm_prelude:
        implementation: {{ kind: onnx, artifact: lm_prelude.onnx.textproto }}
        ports:
          inputs:
            input_ids: {{ dtype: int64, shape: [batch, sequence], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          outputs:
            hidden: {{ dtype: float32, shape: [batch, sequence, {HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            init_state: {{ dtype: float32, shape: [batch, sequence, {HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          roles: {{ input_ids: token_ids }}
      lm_recurrent_block:
        implementation: {{ kind: onnx, artifact: lm_recurrent_block.onnx.textproto }}
        ports:
          inputs:
            state_in: {{ dtype: float32, shape: [batch, sequence, {HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            prelude_write: {{ dtype: float32, shape: [batch, sequence, {HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          outputs:
            hidden: {{ dtype: float32, shape: [batch, sequence, {HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
      lm_coda:
        implementation: {{ kind: onnx, artifact: lm_coda.onnx.textproto }}
        ports:
          inputs:
            hidden: {{ dtype: float32, shape: [batch, sequence, {HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          outputs:
            logits: {{ dtype: float32, shape: [batch, sequence, {VOCAB}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          roles: {{ logits: logits }}
      token_policy:
        implementation: {{ kind: onnx, artifact: token_policy.onnx.textproto }}
        ports:
          inputs:
            logits: {{ dtype: float32, shape: [batch, sequence, {VOCAB}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          outputs:
            token: {{ dtype: int64, shape: [batch, 1], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            active: {{ dtype: bool, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            done: {{ dtype: bool, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            accepted_len: {{ dtype: int64, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
      window_gate:
        implementation: {{ kind: onnx, artifact: window_gate.onnx.textproto }}
        ports:
          inputs:
            token: {{ dtype: int64, shape: [batch, 1], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            buffer_in: {{ dtype: int64, shape: [batch, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            cursor_in: {{ dtype: int64, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          outputs:
            buffer_out: {{ dtype: int64, shape: [batch, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            cursor_out: {{ dtype: int64, shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            window_ready: {{ dtype: bool, shape: [] }}
      dit_step:
        implementation: {{ kind: onnx, artifact: dit_step.onnx.textproto }}
        ports:
          inputs:
            latent_in: {{ dtype: float32, shape: [batch, {LATENT_CH}, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            music_tokens: {{ dtype: int64, shape: [batch, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            text_cond: {{ dtype: float32, shape: [batch, text_seq, {TEXT_HIDDEN}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
            step_index: {{ dtype: int64, shape: [1] }}
          outputs:
            latent_out: {{ dtype: float32, shape: [batch, {LATENT_CH}, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
      audio_decoder:
        implementation: {{ kind: onnx, artifact: audio_decoder.onnx.textproto }}
        ports:
          inputs:
            latent: {{ dtype: float32, shape: [batch, {LATENT_CH}, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
          outputs:
            pcm: {{ dtype: float32, shape: [batch, 2, {WINDOW_FRAMES * SAMPLES_PER_FRAME}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
    state:
      sequence:      {{ contract: {{ dtype: int64,   shape: [batch, sequence], batch_layout: {{ kind: request_aligned, axis: 0 }} }}, scope: invocation, initializer: request.input_ids, recurrence: {{ kind: bounded, axis: 1, max: package.sequence_capacity }} }}
      active:        {{ contract: {{ dtype: bool,    shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}, scope: invocation, initializer: package.active, recurrence: {{ kind: invariant }} }}
      done:          {{ contract: {{ dtype: bool,    shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}, scope: invocation, initializer: package.done, recurrence: {{ kind: invariant }} }}
      accepted_len:  {{ contract: {{ dtype: int64,   shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}, scope: invocation, initializer: package.accepted_len, recurrence: {{ kind: invariant }} }}
      window_buffer: {{ contract: {{ dtype: int64,   shape: [batch, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}, scope: invocation, initializer: package.window_buffer_init, recurrence: {{ kind: invariant }} }}
      window_cursor: {{ contract: {{ dtype: int64,   shape: [batch], batch_layout: {{ kind: request_aligned, axis: 0 }} }}, scope: invocation, initializer: package.window_cursor_init, recurrence: {{ kind: invariant }} }}
      dit_latent:    {{ contract: {{ dtype: float32, shape: [batch, {LATENT_CH}, {WINDOW_FRAMES}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}, scope: invocation, initializer: package.dit_noise_seed, recurrence: {{ kind: invariant }} }}
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          prelude_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              lm_prelude:
                - input: "past_key.{{layer}}"
                  output: "present_key.{{layer}}"
                  role: key
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
                - input: "past_value.{{layer}}"
                  output: "present_value.{{layer}}"
                  role: value
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          prelude_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_prelude:
                - input: "ssm_in.{{layer}}"
                  output: "ssm_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {SSM_HEADS}, {SSM_DIM}, {SSM_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          prelude_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_prelude:
                - input: "conv_in.{{layer}}"
                  output: "conv_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {HIDDEN}, {CONV_K}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          recur_pass0_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              lm_recurrent_block:
                - input: "past_key.{{layer}}"
                  output: "present_key.{{layer}}"
                  role: key
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
                - input: "past_value.{{layer}}"
                  output: "present_value.{{layer}}"
                  role: value
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          recur_pass0_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_recurrent_block:
                - input: "ssm_in.{{layer}}"
                  output: "ssm_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {SSM_HEADS}, {SSM_DIM}, {SSM_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          recur_pass0_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_recurrent_block:
                - input: "conv_in.{{layer}}"
                  output: "conv_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {HIDDEN}, {CONV_K}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          recur_pass1_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              lm_recurrent_block:
                - input: "past_key.{{layer}}"
                  output: "present_key.{{layer}}"
                  role: key
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
                - input: "past_value.{{layer}}"
                  output: "present_value.{{layer}}"
                  role: value
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          recur_pass1_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_recurrent_block:
                - input: "ssm_in.{{layer}}"
                  output: "ssm_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {SSM_HEADS}, {SSM_DIM}, {SSM_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          recur_pass1_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_recurrent_block:
                - input: "conv_in.{{layer}}"
                  output: "conv_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {HIDDEN}, {CONV_K}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          coda_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              lm_coda:
                - input: "past_key.{{layer}}"
                  output: "present_key.{{layer}}"
                  role: key
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
                - input: "past_value.{{layer}}"
                  output: "present_value.{{layer}}"
                  role: value
                  contract: {{ dtype: float32, shape: [batch, {KV_HEADS}, kv_seq, {HEAD_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  initializer: package.kv_empty_seed
                  recurrence: {{ kind: bounded, axis: 2, max: package.sequence_capacity }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          coda_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_coda:
                - input: "ssm_in.{{layer}}"
                  output: "ssm_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {SSM_HEADS}, {SSM_DIM}, {SSM_DIM}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
          coda_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: {{ kind: replace }}
            port_templates:
              lm_coda:
                - input: "conv_in.{{layer}}"
                  output: "conv_out.{{layer}}"
                  contract: {{ dtype: float32, shape: [batch, {HIDDEN}, {CONV_K}], batch_layout: {{ kind: request_aligned, axis: 0 }} }}
                  recurrence: {{ kind: invariant }}
                  layers: {{ kind: range, start: 0, count: 1 }}
    steps:
      - kind: invoke
        component: text_tower
        inputs: {{ text_ids: request.text_cond_ids }}
        outputs: {{ text_cond: song.text_cond }}
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        carried:
          - {{ cell: sequence, next: step.token }}
          - {{ cell: active, next: body.active }}
          - {{ cell: done, next: body.done }}
          - {{ cell: accepted_len, next: body.accepted_len }}
          - {{ cell: window_buffer, next: step.window_buffer }}
          - {{ cell: window_cursor, next: step.window_cursor }}
        carried_groups:
          - prelude_kv
          - prelude_ssm
          - prelude_conv
          - recur_pass0_kv
          - recur_pass0_ssm
          - recur_pass0_conv
          - recur_pass1_kv
          - recur_pass1_ssm
          - recur_pass1_conv
          - coda_kv
          - coda_ssm
          - coda_conv
        steps:
          - kind: invoke
            component: lm_prelude
            inputs: {{ input_ids: sequence }}
            outputs: {{ hidden: step.prelude_h, init_state: step.init_state }}
            state_groups: [prelude_kv, prelude_ssm, prelude_conv]
          - kind: invoke
            component: lm_recurrent_block
            inputs: {{ state_in: step.init_state, prelude_write: step.prelude_h }}
            outputs: {{ hidden: step.recur0_h }}
            state_groups: [recur_pass0_kv, recur_pass0_ssm, recur_pass0_conv]
          - kind: invoke
            component: lm_recurrent_block
            inputs: {{ state_in: step.recur0_h, prelude_write: step.prelude_h }}
            outputs: {{ hidden: step.recur1_h }}
            state_groups: [recur_pass1_kv, recur_pass1_ssm, recur_pass1_conv]
          - kind: invoke
            component: lm_coda
            inputs: {{ hidden: step.recur1_h }}
            outputs: {{ logits: step.logits }}
            state_groups: [coda_kv, coda_ssm, coda_conv]
          - kind: invoke
            component: token_policy
            inputs: {{ logits: step.logits }}
            outputs: {{ token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }}
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
          - kind: invoke
            component: window_gate
            inputs: {{ token: step.token, buffer_in: window_buffer, cursor_in: window_cursor }}
            outputs: {{ buffer_out: step.window_buffer, cursor_out: step.window_cursor, window_ready: step.window_ready }}
          - kind: branch
            predicate: step.window_ready
            cases:
              "true":
                kind: sequence
                steps:
                  - kind: loop
                    continue_when: package.dit_continue
                    max_iterations: package.dit_steps
                    iteration:
                      value: dit.step_idx
                      contract: {{ dtype: int64, shape: [1] }}
                    carried:
                      - {{ cell: dit_latent, next: dit.next_latent }}
                    steps:
                      - kind: invoke
                        component: dit_step
                        inputs:
                          latent_in: dit_latent
                          music_tokens: step.window_buffer
                          text_cond: song.text_cond
                          step_index: dit.step_idx
                        outputs:
                          latent_out: dit.next_latent
                  - kind: invoke
                    component: audio_decoder
                    inputs: {{ latent: dit_latent }}
                    outputs: {{ pcm: step.pcm }}
                  - kind: emit
                    value: step.pcm
                    output: audio
                    mode: append
                    axis: 2
            default:
              kind: sequence
              steps: []
"""
    (out_dir / "inference_metadata.yaml").write_text(yaml, encoding="utf-8")


def build_package(out_dir: Path, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    build_text_tower(rng, out_dir)
    build_lm_prelude(rng, out_dir)
    build_lm_recurrent_block(rng, out_dir)
    build_lm_coda(rng, out_dir)
    build_greedy_policy(out_dir)
    build_window_gate(out_dir)
    build_dit_step(rng, out_dir)
    build_audio_decoder(rng, out_dir)
    write_metadata(out_dir)


def evaluate_reference(out_dir: Path, max_tokens: int = 8) -> dict:
    """Run the generated opset-29 package with ONNX's ReferenceEvaluator to verify
    numerical parity, non-collinear pass-0 orthoinj, and cross-pass state sensitivity."""
    from onnx.reference import ReferenceEvaluator

    def load_eval(name: str) -> ReferenceEvaluator:
        return ReferenceEvaluator(onnx.load(out_dir / f"{name}.onnx.textproto", format="textproto"))

    ev_text = load_eval("text_tower")
    ev_pre = load_eval("lm_prelude")
    ev_rec = load_eval("lm_recurrent_block")
    ev_coda = load_eval("lm_coda")
    ev_pol = load_eval("token_policy")
    ev_gate = load_eval("window_gate")
    ev_dit = load_eval("dit_step")
    ev_dec = load_eval("audio_decoder")

    def run_once(swap_passes: bool = False):
        text_cond = ev_text.run(None, {"text_ids": np.array([[2, 4, 6, 8]], dtype=np.int64)})[0]
        seq = np.array([[1, 5, 9]], dtype=np.int64)
        empty_kv = lambda: np.zeros((1, KV_HEADS, 0, HEAD_DIM), dtype=np.float32)
        empty_ssm = lambda: np.zeros((1, SSM_HEADS, SSM_DIM, SSM_DIM), dtype=np.float32)
        empty_conv = lambda: np.zeros((1, HIDDEN, CONV_K), dtype=np.float32)
        st = {
            name: (empty_kv(), empty_kv(), empty_ssm(), empty_conv())
            for name in ("pre", "p0", "p1", "coda")
        }
        win_buf = np.zeros((1, WINDOW_FRAMES), dtype=np.int64)
        win_cur = np.zeros((1,), dtype=np.int64)
        tokens = []
        pcm_chunks = []
        pass0_ortho_l2 = 0.0
        for step in range(max_tokens):
            pk, pv, ssm, conv = st["pre"]
            pre_h, init_s, pk, pv, ssm, conv = ev_pre.run(
                None,
                {
                    "input_ids": seq,
                    "past_key.0": pk,
                    "past_value.0": pv,
                    "ssm_in.0": ssm,
                    "conv_in.0": conv,
                },
            )
            st["pre"] = (pk, pv, ssm, conv)

            if step == 0 and not swap_passes:
                retained = init_s * 0.9
                coeff = np.sum(retained * pre_h, axis=-1, keepdims=True) / (
                    np.sum(pre_h * pre_h, axis=-1, keepdims=True) + 1e-6
                )
                ortho_res = retained - coeff * pre_h
                pass0_ortho_l2 = float(np.linalg.norm(ortho_res))

            p0_key, p1_key = ("p1", "p0") if (swap_passes and step >= 1) else ("p0", "p1")
            pk, pv, ssm, conv = st[p0_key]
            r0_h, pk, pv, ssm, conv = ev_rec.run(
                None,
                {
                    "state_in": init_s,
                    "prelude_write": pre_h,
                    "past_key.0": pk,
                    "past_value.0": pv,
                    "ssm_in.0": ssm,
                    "conv_in.0": conv,
                },
            )
            st[p0_key] = (pk, pv, ssm, conv)

            pk, pv, ssm, conv = st[p1_key]
            r1_h, pk, pv, ssm, conv = ev_rec.run(
                None,
                {
                    "state_in": r0_h,
                    "prelude_write": pre_h,
                    "past_key.0": pk,
                    "past_value.0": pv,
                    "ssm_in.0": ssm,
                    "conv_in.0": conv,
                },
            )
            st[p1_key] = (pk, pv, ssm, conv)

            pk, pv, ssm, conv = st["coda"]
            logits, pk, pv, ssm, conv = ev_coda.run(
                None,
                {
                    "hidden": r1_h,
                    "past_key.0": pk,
                    "past_value.0": pv,
                    "ssm_in.0": ssm,
                    "conv_in.0": conv,
                },
            )
            st["coda"] = (pk, pv, ssm, conv)

            tok, _, _, _ = ev_pol.run(None, {"logits": logits})
            tokens.append(int(tok[0, 0]))
            seq = tok
            win_buf, win_cur, ready = ev_gate.run(
                None, {"token": tok, "buffer_in": win_buf, "cursor_in": win_cur}
            )
            if bool(ready):
                latent = np.zeros((1, LATENT_CH, WINDOW_FRAMES), dtype=np.float32)
                for dit_i in range(4):
                    latent = ev_dit.run(
                        None,
                        {
                            "latent_in": latent,
                            "music_tokens": win_buf,
                            "text_cond": text_cond,
                            "step_index": np.array([dit_i], dtype=np.int64),
                        },
                    )[0]
                pcm = ev_dec.run(None, {"latent": latent})[0]
                pcm_chunks.append(pcm)
        pcm_all = np.concatenate(pcm_chunks, axis=2)
        return tokens, pcm_all, pass0_ortho_l2, logits

    tokens, pcm_all, pass0_ortho_l2, logits_normal = run_once(swap_passes=False)
    tokens_swapped, pcm_swapped, _, logits_swapped = run_once(swap_passes=True)
    swap_logit_diff = float(np.max(np.abs(logits_normal - logits_swapped)))
    swap_pcm_diff = float(np.max(np.abs(pcm_all - pcm_swapped)))
    return {
        "tokens": tokens,
        "pcm": pcm_all.reshape(-1).tolist(),
        "pass0_ortho_residual_l2": pass0_ortho_l2,
        "cross_pass_swap_logit_max_diff": swap_logit_diff,
        "cross_pass_swap_pcm_max_diff": swap_pcm_diff,
        "swapped_tokens_differ": tokens != tokens_swapped,
    }


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-json", type=Path, default=None)
    args = parser.parse_args()
    build_package(args.output_dir, args.seed)
    if args.reference_json is not None:
        ref = evaluate_reference(args.output_dir, max_tokens=8)
        if not (ref["pass0_ortho_residual_l2"] > 1e-2 and ref["cross_pass_swap_logit_max_diff"] > 1e-3):
            raise ValueError(f"Fixture seed {args.seed} must exercise orthogonal injection and per-pass state")
        args.reference_json.write_text(json.dumps(ref, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Built ACE-Music-V1-Flash opset-{OPSET} package in {args.output_dir}")


if __name__ == "__main__":
    main()
