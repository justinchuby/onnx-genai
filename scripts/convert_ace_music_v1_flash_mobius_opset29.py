#!/usr/bin/env python3
"""Convert real ACE-Music/ACE-Music-V1-Flash weights to ONNX IR 14 / opset 29 using onnxruntime/mobius.

Builds all real components from the downloaded Hugging Face checkpoint:
  - lm_prelude.onnx           (Qwen3.5 layers 0..8 + embed + orthoinj write & init_state)
  - lm_recurrent_block.onnx   (orthoinj boundary + shared Qwen3.5 layers 8..16, invoked 2x/token)
  - lm_coda.onnx              (Qwen3.5 layers 16..24 + OffsetRMSNorm + tied lm_head)
  - prompt_encoder.onnx       (24-layer causal Qwen3.5-1024 text tower)
  - lyrics_encoder.onnx       (24-layer causal Qwen3.5-1024 lyrics tower)
  - dit_prepare.onnx          (ODE-invariant projections, embeddings, silence tail)
  - dit_step.onnx             (FlowText2Music + 24-layer bidirectional Qwen3.5-2048 + layers 18..23 refiner)
  - audio_decoder.onnx        (EAR-VAE2 SpecDecoder + exact 4096-pt centered Hann iSTFT -> 48kHz stereo PCM)
  - inference_metadata.yaml   (v1 workflow contract tying the package together)

All models use pure standard ONNX domain "" at IR 14 / opset 29 (including standard
opset-29 LinearAttention, CausalConvWithState, Attention, RotaryEmbedding, RMSNormalization).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import torch
from onnx_ir import tensor_adapters
from onnxscript import GraphBuilder, OpBuilder, nn
from safetensors import safe_open

# Locate local onnxruntime/mobius checkout if not already installed.
_MOBIUS_CANDIDATES = [
    Path(r"C:\Users\justinchu\repos\mobius\src"),
    Path(__file__).resolve().parents[2] / "mobius" / "src",
]
for _cand in _MOBIUS_CANDIDATES:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

import mobius  # noqa: E402
from mobius._build_context import build_context  # noqa: E402
from mobius._configs import ArchitectureConfig  # noqa: E402
from mobius._execution_providers import EpCapabilities  # noqa: E402
from mobius._flags import override_flags  # noqa: E402
from mobius.components._attention import Qwen35Attention, _apply_attention  # noqa: E402
from mobius.components._common import Linear  # noqa: E402
from mobius.components._rms_norm import OffsetRMSNorm  # noqa: E402
from mobius.components._rotary_embedding import (  # noqa: E402
    _get_cos_sin_cache,
    _get_default_inv_freq,
    apply_rotary_pos_emb,
    get_rotary_pos_emb,
)
from mobius.models.qwen35 import Qwen35DecoderLayer  # noqa: E402

OPSET = 29
IR_VERSION = 14
DEFAULT_SNAPSHOT = Path(
    r"C:\Users\justinchu\.cache\huggingface\hub\models--ACE-Music--ACE-Music-V1-Flash"
    r"\snapshots\24af681c6be59f85cca8213a898de2e0b854ea04"
)
STANDARD_OPSET29_CAPS = EpCapabilities(name="standard_opset29", supports_fused_moe=False)


# ---------------------------------------------------------------------------
# Safetensors loading (Windows >4 GiB safe memmap)
# ---------------------------------------------------------------------------


def map_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Read-only memmap loader safe for >4 GiB safetensors on Windows."""
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    dtypes = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I64": torch.int64,
    }
    tensors: dict[str, torch.Tensor] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for name, entry in header.items():
            begin, end = (8 + length + offset for offset in entry["data_offsets"])
            dtype = dtypes[entry["dtype"]]
            if end == begin:
                tensors[name] = torch.empty(entry["shape"], dtype=dtype)
                continue
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=begin, shape=(end - begin,))
            tensors[name] = torch.from_numpy(data).view(dtype).reshape(entry["shape"])
    return tensors


# ---------------------------------------------------------------------------
# Opset-29 graph normalization & external-data serialization
# ---------------------------------------------------------------------------


def _normalize_to_standard_opset29(model: ir.Model) -> ir.Model:
    """Promote mobius-emitted contrib ops to pure standard ONNX opset 29.

    - Rewrites `com.microsoft::CausalConvWithState` -> standard `""` opset 29.
    - Strips `v_num_heads` from standard `LinearAttention` when q==kv==v (matching ONNX 1.24.0 schema).
    - Sets IR version 14 and opset_imports = {"": 29}.
    - Folds static `Transpose(weight_initializer, perm=[1, 0])` emitted by `mobius.Linear`
      so runtime avoids transposing multi-MB weights on every step!
    """
    graph = model.graph
    for node in list(graph):
        if node.op_type == "CausalConvWithState" and node.domain == "com.microsoft":
            node.domain = ""
            node.version = OPSET
        elif node.op_type == "LinearAttention":
            node.domain = ""
            node.version = OPSET
            if "v_num_heads" in node.attributes:
                q_h = node.attributes["q_num_heads"].as_int()
                kv_h = node.attributes["kv_num_heads"].as_int()
                v_h = node.attributes["v_num_heads"].as_int()
                if q_h == kv_h == v_h:
                    del node.attributes["v_num_heads"]

    # Fold `Transpose(const_2d_init, perm=[1, 0])` directly on initializers (massive speedup).
    to_remove = []
    for node in list(graph):
        if node.op_type == "Transpose" and len(node.inputs) == 1:
            perm_attr = node.attributes.get("perm")
            if perm_attr is not None and list(perm_attr.as_ints()) == [1, 0]:
                inp = node.inputs[0]
                if inp is not None and inp.is_initializer() and inp.const_value is not None:
                    out = node.outputs[0]
                    # Only fold if this initializer is used exclusively by this Transpose node.
                    if len(inp.uses()) == 1:
                        arr = inp.const_value.numpy()
                        if arr.ndim == 2:
                            t_arr = np.ascontiguousarray(arr.T)
                            t_val = ir.val(
                                name=f"{inp.name}_T",
                                type=ir.TensorType(inp.dtype),
                                shape=ir.Shape(t_arr.shape),
                                const_value=ir.tensor(t_arr, name=f"{inp.name}_T"),
                            )
                            graph.initializers.pop(inp.name, None)
                            graph.register_initializer(t_val)
                            ir.convenience.replace_all_uses_with(out, t_val)
                            to_remove.append(node)
    for node in to_remove:
        graph.remove(node)

    graph.opset_imports.clear()
    graph.opset_imports[""] = OPSET
    model.ir_version = IR_VERSION
    return model


def _save_model_external(model: ir.Model, path: Path, *, check: bool = True) -> None:
    """Save an ir.Model to `path` with weights in `<stem>.onnx.data`."""
    _normalize_to_standard_opset29(model)
    data_name = f"{path.name}.data"
    data_path = path.parent / data_name
    if data_path.exists():
        data_path.unlink()
    ir.save(
        model,
        str(path),
        external_data=data_name,
        size_threshold_bytes=1024,
    )
    if check:
        # Validate ONNX graph structure & opset 29 schema via onnx.checker on file path.
        onnx.checker.check_model(str(path), full_check=True)


def _bind_module_weights(
    module: nn.Module,
    state: dict[str, torch.Tensor],
    *,
    prefix: str = "",
    dtype: torch.dtype = torch.float32,
) -> None:
    """Populate `onnxscript.nn.Parameter` values on `module` from `state`."""
    missing = []
    for name, param in module.named_parameters():
        full_key = f"{prefix}{name}"
        if full_key not in state:
            if param.const_value is not None:
                continue
            missing.append(full_key)
            continue
        t = state[full_key].detach().to(dtype=dtype, device="cpu").contiguous()
        param.name = full_key
        param.type = ir.TensorType(ir.DataType.FLOAT if dtype == torch.float32 else ir.DataType.BFLOAT16)
        param.shape = ir.Shape(list(t.shape))
        param.const_value = tensor_adapters.TorchTensor(t, name=full_key)
    if missing:
        raise KeyError(f"Missing {len(missing)} weights (first 8: {missing[:8]})")


def _register_module_params(gb: GraphBuilder, module: nn.Module) -> None:
    """Ensure every bound Parameter on `module` is registered as a graph initializer."""
    for _, param in module.named_parameters():
        if param.name not in gb.graph.initializers:
            gb.graph.register_initializer(param)


def _qwen35_arch_config(spec: dict, *, max_pos: int = 4096) -> ArchitectureConfig:
    """Build a mobius `ArchitectureConfig` from an ACE-Music Qwen3.5 JSON spec."""
    rope_params = spec.get("rope_parameters") or {}
    num_layers = int(spec["num_hidden_layers"])
    layer_types = spec.get("layer_types") or [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)
    ]
    return ArchitectureConfig(
        hidden_size=int(spec["hidden_size"]),
        intermediate_size=int(spec["intermediate_size"]),
        num_attention_heads=int(spec["num_attention_heads"]),
        num_key_value_heads=int(spec["num_key_value_heads"]),
        head_dim=int(spec["head_dim"]),
        num_hidden_layers=num_layers,
        vocab_size=int(spec.get("vocab_size", 248320)),
        max_position_embeddings=max_pos,
        rms_norm_eps=float(spec.get("rms_norm_eps", 1e-6)),
        rope_theta=float(rope_params.get("rope_theta", 10_000_000.0)),
        partial_rotary_factor=float(
            rope_params.get("partial_rotary_factor", spec.get("partial_rotary_factor", 0.25))
        ),
        rope_interleave=False,
        hidden_act="silu",
        attn_qkv_bias=False,
        attn_o_bias=False,
        tie_word_embeddings=bool(spec.get("tie_word_embeddings", True)),
        dtype=ir.DataType.FLOAT,
        layer_types=layer_types,
        linear_num_key_heads=int(spec["linear_num_key_heads"]),
        linear_num_value_heads=int(spec["linear_num_value_heads"]),
        linear_key_head_dim=int(spec["linear_key_head_dim"]),
        linear_value_head_dim=int(spec["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(spec.get("linear_conv_kernel_dim", 4)),
        mamba_ssm_dtype=ir.DataType.FLOAT,
    )


def _make_rope_caches(config: ArchitectureConfig, max_pos: int) -> tuple[ir.Value, ir.Value]:
    inv_freq = _get_default_inv_freq(config)
    cos_np, sin_np = _get_cos_sin_cache(max_pos, inv_freq)
    cos_v = ir.val(
        name="rope_cos_cache",
        type=ir.TensorType(ir.DataType.FLOAT),
        shape=ir.Shape(cos_np.shape),
        const_value=ir.tensor(cos_np, name="rope_cos_cache"),
    )
    sin_v = ir.val(
        name="rope_sin_cache",
        type=ir.TensorType(ir.DataType.FLOAT),
        shape=ir.Shape(sin_np.shape),
        const_value=ir.tensor(sin_np, name="rope_sin_cache"),
    )
    return cos_v, sin_v


def _start_builder(name: str) -> tuple[GraphBuilder, OpBuilder]:
    graph = ir.Graph([], [], nodes=[], opset_imports={"": OPSET}, name=name)
    gb = GraphBuilder(graph)
    return gb, gb.op


def _add_input(gb: GraphBuilder, name: str, dtype: ir.DataType, shape: list[int | str]) -> ir.Value:
    return gb.input(name, dtype=dtype, shape=ir.Shape(shape))


def _finish_model(gb: GraphBuilder, outputs: list[ir.Value]) -> ir.Model:
    for out in outputs:
        gb.add_output(out, out.name)
    return ir.Model(gb.graph, ir_version=IR_VERSION)


# ---------------------------------------------------------------------------
# 1. Audio Decoder: EAR-VAE2 SpecDecoder + exact 4096-pt centered Hann iSTFT
# ---------------------------------------------------------------------------


def _build_istft_basis(n_fft: int = 4096, hop_length: int = 480) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ConvTranspose1d synthesis kernel [4098, 1, 4096] & Hann^2 envelope [1, 1, 4096].

    Matches `torch.istft(..., center=True, onesided=True, window=torch.hann_window(4096))`:
      x_frame[n] = (1/N) * [X[0] + (-1)^n X[N/2] + 2 * sum_{k=1}^{N/2-1} (Re(X[k]) cos(2pi k n/N) - Im(X[k]) sin(2pi k n/N))]
    multiplied by the periodic Hann window `w[n]`.
    """
    n_bins = n_fft // 2 + 1  # 2049
    window = torch.hann_window(n_fft, periodic=True, dtype=torch.float64).numpy()
    n = np.arange(n_fft, dtype=np.float64)[None, :]  # [1, 4096]
    k = np.arange(n_bins, dtype=np.float64)[:, None]  # [2049, 1]
    angles = 2.0 * np.pi * k * n / n_fft  # [2049, 4096]

    scale = np.full((n_bins, 1), 2.0 / n_fft, dtype=np.float64)
    scale[0, 0] = 1.0 / n_fft
    scale[-1, 0] = 1.0 / n_fft

    cos_basis = np.cos(angles) * scale * window[None, :]  # [2049, 4096]
    sin_basis = -np.sin(angles) * scale * window[None, :]  # [2049, 4096]
    # Zero out imaginary DC & Nyquist components explicitly.
    sin_basis[0, :] = 0.0
    sin_basis[-1, :] = 0.0

    # Weight layout for ConvTranspose1d: [in_channels=4098, out_channels=1, kernel_size=4096]
    synth_w = np.concatenate([cos_basis, sin_basis], axis=0)[:, None, :].astype(np.float32)
    win_sq = (window * window)[None, None, :].astype(np.float32)  # [1, 1, 4096]
    return synth_w, win_sq


def export_audio_decoder(snapshot: Path, out_dir: Path) -> Path:
    """Export real EAR-VAE2 SpecDecoder + exact centered 4096-pt Hann iSTFT to opset 29."""
    print("[1/5] Exporting audio_decoder.onnx (EAR-VAE2 + 4096-pt iSTFT, opset 29)...")
    dec_dir = snapshot / "decoder"
    cfg = json.loads((dec_dir / "config.json").read_text())
    c0 = int(cfg["width"])  # 128
    n_fft = int(cfg.get("fft_size", 4096))
    hop = int(cfg.get("hop_size", 480))
    spl = int(cfg.get("samples_per_latent", 1920))

    with safe_open(str(dec_dir / "weights.safetensors"), framework="numpy") as f:
        w = {k: f.get_tensor(k).astype(np.float32, copy=False) for k in f.keys()}

    gb, op = _start_builder("ace_music_audio_decoder")

    def const_init(name: str, arr: np.ndarray) -> ir.Value:
        if name in gb.graph.initializers:
            return gb.graph.initializers[name]
        arr = np.ascontiguousarray(arr)
        v = ir.val(
            name=name,
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(arr.shape),
            const_value=ir.tensor(arr, name=name),
        )
        gb.graph.register_initializer(v)
        return v

    def snake1d(x: ir.Value, prefix: str) -> ir.Value:
        a = const_init(f"{prefix}.alpha", w[f"{prefix}.alpha"].reshape(1, -1, 1))
        ib = const_init(f"{prefix}.inv_beta", w[f"{prefix}.inverse_beta"].reshape(1, -1, 1))
        s = op.Sin(op.Mul(x, a))
        return op.Add(x, op.Mul(op.Mul(s, s), ib))

    def snake2d(x: ir.Value, prefix: str) -> ir.Value:
        a = const_init(f"{prefix}.alpha", w[f"{prefix}.alpha"].reshape(1, 1, 1, -1))
        ib = const_init(f"{prefix}.inv_beta", w[f"{prefix}.inverse_beta"].reshape(1, 1, 1, -1))
        s = op.Sin(op.Mul(x, a))
        return op.Add(x, op.Mul(op.Mul(s, s), ib))

    def conv1d_1x1(x: ir.Value, prefix: str) -> ir.Value:
        # Weights are [out_c, in_c] -> reshape to [out_c, in_c, 1]
        wt = const_init(f"{prefix}.weight", w[f"{prefix}.weight"][:, :, None])
        b = const_init(f"{prefix}.bias", w[f"{prefix}.bias"])
        return op.Conv(x, wt, b, kernel_shape=[1])

    def decoder_block(x: ir.Value, prefix: str, stride: tuple[int, int], has_shortcut: bool) -> ir.Value:
        ts, fs = stride
        # Shortcut path
        if has_shortcut:
            # 1x1 projection: saved as [out_c, in_c] -> [out_c, in_c, 1, 1]
            pw = const_init(f"{prefix}.projection.weight", w[f"{prefix}.projection.weight"][:, :, None, None])
            pb = const_init(f"{prefix}.projection.bias", w[f"{prefix}.projection.bias"])
            shortcut = op.Conv(x, pw, pb, kernel_shape=[1, 1])
        else:
            shortcut = x
        if stride != (1, 1):
            scales = const_init(f"{prefix}.resize_scales", np.array([1.0, 1.0, float(ts), float(fs)], dtype=np.float32))
            shortcut = op.Resize(shortcut, None, scales, mode="nearest")

        # Main path: act -> conv1(3x3, pad=1) -> act -> transposed_conv
        h = snake2d(x, f"{prefix}.act")
        # Saved conv2d weight is OHWI -> permute(0, 3, 1, 2) = OIHW
        c1w = const_init(f"{prefix}.conv1.weight", np.transpose(w[f"{prefix}.conv1.weight"], (0, 3, 1, 2)))
        c1b = const_init(f"{prefix}.conv1.bias", w[f"{prefix}.conv1.bias"])
        h = op.Conv(h, c1w, c1b, kernel_shape=[3, 3], pads=[1, 1, 1, 1])

        h = snake2d(h, f"{prefix}.act")
        kt, kf = max(3, 2 * ts), max(3, 2 * fs)
        pt, pf = (kt - ts) // 2, (kf - fs) // 2
        # Saved ConvTranspose2d weight is [out_c, kt, kf, in_c] -> permute(3, 0, 1, 2) = [in_c, out_c, kt, kf]
        tcw = const_init(
            f"{prefix}.transposed_conv.weight",
            np.transpose(w[f"{prefix}.transposed_conv.weight"], (3, 0, 1, 2)),
        )
        tcb = const_init(f"{prefix}.transposed_conv.bias", w[f"{prefix}.transposed_conv.bias"])
        h = op.ConvTranspose(h, tcw, tcb, kernel_shape=[kt, kf], strides=[ts, fs], pads=[pt, pf, pt, pf])

        # Guard against any off-by-one size drift (identical to audio_decoder_model.py).
        # Because kt = max(3, 2*s), pad = (kt - s)//2:
        #   when s=1: kt=3, pad=1 -> out = (in-1)*1 + 3 - 2 = in (exact!)
        #   when s=2: kt=4, pad=1 -> out = (in-1)*2 + 4 - 2 = 2*in (exact!)
        #   when s=4: kt=8, pad=2 -> out = (in-1)*4 + 8 - 4 = 4*in (exact!)
        return op.Add(h, shortcut)

    # Input: latent [1, frames, 128]
    latent_in = _add_input(gb, "latent", ir.DataType.FLOAT, ["batch", "frames", 128])
    b_dim = op.Shape(latent_in, start=0, end=1)
    t_dim = op.Shape(latent_in, start=1, end=2)

    # features = latent.transpose(1, 2) -> [B, 128, T]
    feat = op.Transpose(latent_in, perm=[0, 2, 1])

    # Bottleneck1D: shortcut(x) + conv2(act2(conv1(act(x))))
    bn_short = conv1d_1x1(feat, "bottleneck_block.shortcut")
    bn_h = snake1d(feat, "bottleneck_block.act")
    bn_h = conv1d_1x1(bn_h, "bottleneck_block.conv1")
    bn_h = snake1d(bn_h, "bottleneck_block.act2")
    bn_h = conv1d_1x1(bn_h, "bottleneck_block.conv2")
    z = op.Add(bn_h, bn_short)  # [B, 64*C0, T]

    # z.reshape(B, 8*C0, 8, T).permute(0, 1, 3, 2) -> [B, 8*C0, T, 8]
    z = op.Reshape(z, op.Concat(b_dim, op.Constant(value_ints=[8 * c0, 8]), t_dim, axis=0))
    z = op.Transpose(z, perm=[0, 1, 3, 2])
    z = decoder_block(z, "pre_split_block", (1, 1), has_shortcut=True)  # [B, 16*C0, T, 8]

    # Split stereo channels and stack along batch axis -> [2*B, 8*C0, T, 8]
    z_l, z_r = op.Split(z, num_outputs=2, axis=1, _outputs=2)
    z_lr = op.Concat(z_l, z_r, axis=0)

    specs = [
        (0, (2, 2), True),
        (1, (2, 2), True),
        (2, (1, 2), True),
        (3, (1, 2), True),
        (4, (1, 4), True),
        (5, (1, 2), True),
        (6, (1, 2), True),
    ]
    for idx, stride, has_sc in specs:
        z_lr = decoder_block(z_lr, f"decoder_stream.{idx}", stride, has_shortcut=has_sc)

    # output_conv: 7x7 pad=3, saved as OHWI [2, 7, 7, C0] -> OIHW [2, C0, 7, 7]
    ocw = const_init("output_conv.weight", np.transpose(w["output_conv.weight"], (0, 3, 1, 2)))
    ocb = const_init("output_conv.bias", w["output_conv.bias"])
    stereo_spec = op.Conv(z_lr, ocw, ocb, kernel_shape=[7, 7], pads=[3, 3, 3, 3])  # [2*B, 2, T_stft, 2048]

    # Transpose to [2*B, 2, 2048, T_stft], pad Nyquist bin to 2049, reshape to [2*B, 4098, T_stft]
    stereo_spec = op.Transpose(stereo_spec, perm=[0, 1, 3, 2])
    stereo_spec = op.Pad(
        stereo_spec,
        op.Constant(value_ints=[0, 0, 0, 0, 0, 0, 1, 0]),
        op.Constant(value_float=0.0),
    )  # [2*B, 2, 2049, T_stft]
    t_stft = op.Shape(stereo_spec, start=3, end=4)
    two_b = op.Shape(stereo_spec, start=0, end=1)
    spec_flat = op.Reshape(
        stereo_spec,
        op.Concat(two_b, op.Constant(value_ints=[2 * (n_fft // 2 + 1)]), t_stft, axis=0),
    )  # [2*B, 4098, T_stft]

    # Exact centered 4096-pt Hann iSTFT via two ConvTranspose1d nodes
    synth_w_np, win_sq_np = _build_istft_basis(n_fft=n_fft, hop_length=hop)
    synth_w = const_init("istft.synth_weight", synth_w_np)
    win_sq = const_init("istft.win_sq", win_sq_np)

    raw_wav = op.ConvTranspose(spec_flat, synth_w, kernel_shape=[n_fft], strides=[hop])  # [2*B, 1, L_full]
    ones_frames = op.ConstantOfShape(
        op.Concat(op.Constant(value_ints=[1, 1]), t_stft, axis=0),
        value=ir.tensor(np.array([1.0], dtype=np.float32)),
    )
    env = op.ConvTranspose(ones_frames, win_sq, kernel_shape=[n_fft], strides=[hop])  # [1, 1, L_full]

    # Trim n_fft//2 from start and take exact `frames * samples_per_latent` samples
    orig_len = op.Mul(t_dim, op.Constant(value_ints=[spl]))
    start_idx = op.Constant(value_ints=[n_fft // 2])
    end_idx = op.Add(start_idx, orig_len)
    axis2 = op.Constant(value_ints=[2])
    raw_trimmed = op.Slice(raw_wav, start_idx, end_idx, axis2)
    env_trimmed = op.Slice(env, start_idx, end_idx, axis2)
    wav_2b = op.Div(raw_trimmed, op.Add(env_trimmed, op.Constant(value_float=1e-11)))  # [2*B, 1, samples]

    # Reshape [2*B, 1, samples] -> [B, 2, samples] (works for B=1 cleanly; general via Split+Concat)
    wav_l, wav_r = op.Split(wav_2b, num_outputs=2, axis=0, _outputs=2)
    pcm = op.Concat(wav_l, wav_r, axis=1)  # [B, 2, samples]
    pcm.name = "pcm"
    pcm.type = ir.TensorType(ir.DataType.FLOAT)
    pcm.shape = ir.Shape(["batch", 2, "audio_samples"])

    model = _finish_model(gb, [pcm])
    out_path = out_dir / "audio_decoder.onnx"
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path} ({out_path.with_name(out_path.name + '.data').stat().st_size / 1e6:.1f} MB)")
    return out_path


# ---------------------------------------------------------------------------
# 2. Text & Lyrics Encoders (24-layer causal Qwen3.5-1024 via mobius)
# ---------------------------------------------------------------------------


def export_text_encoder(
    dit_tensors: dict[str, torch.Tensor],
    dit_cfg: dict,
    prefix: str,
    out_path: Path,
    *,
    max_pos: int = 2048,
) -> Path:
    """Export prompt_encoder or lyrics_encoder (24-layer causal Qwen3.5-1024) via mobius."""
    print(f"  Exporting {out_path.name} (24-layer causal Qwen3.5-1024 via mobius, opset 29)...")
    arch = _qwen35_arch_config(dit_cfg["text_tower"], max_pos=max_pos)

    with override_flags(experimental_opset29=True), build_context(STANDARD_OPSET29_CAPS, ir.DataType.FLOAT):
        layers = [Qwen35DecoderLayer(arch, layer_idx=i) for i in range(arch.num_hidden_layers)]
        final_norm = OffsetRMSNorm(arch.hidden_size, eps=arch.rms_norm_eps)
        for i, layer in enumerate(layers):
            _bind_module_weights(layer, dit_tensors, prefix=f"{prefix}.transformer.layers.{i}.")
        _bind_module_weights(final_norm, dit_tensors, prefix=f"{prefix}.norm.")

        gb, op = _start_builder(f"ace_music_{prefix}")
        for layer in layers:
            _register_module_params(gb, layer)
        _register_module_params(gb, final_norm)
        cos_cache, sin_cache = _make_rope_caches(arch, max_pos=max_pos)
        gb.graph.register_initializer(cos_cache)
        gb.graph.register_initializer(sin_cache)

        embed_w = dit_tensors[f"{prefix}.embed_tokens.weight"].to(torch.float32).contiguous()
        embed_val = ir.val(
            name=f"{prefix}.embed_tokens.weight",
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(list(embed_w.shape)),
            const_value=tensor_adapters.TorchTensor(embed_w, name=f"{prefix}.embed_tokens.weight"),
        )
        gb.graph.register_initializer(embed_val)

        input_ids = _add_input(gb, "input_ids", ir.DataType.INT64, ["batch", "text_seq"])
        seq_len = op.Squeeze(op.Shape(input_ids, start=1, end=2), op.Constant(value_ints=[0]))
        pos_1d = op.Range(op.Constant(value_int=0), seq_len, op.Constant(value_int=1))
        pos_ids = op.Unsqueeze(pos_1d, op.Constant(value_ints=[0]))
        pos_emb = get_rotary_pos_emb(op, pos_ids, cos_cache, sin_cache)

        h = op.Gather(embed_val, input_ids, axis=0)
        for layer in layers:
            # No padding in batch=1 text encoder -> attention_bias=None lets Attention(is_causal=1) run directly.
            h, _ = layer(op, h, None, pos_emb, None)
        h = final_norm(op, h)
        h.name = "hidden"
        h.type = ir.TensorType(ir.DataType.FLOAT)
        h.shape = ir.Shape(["batch", "text_seq", arch.hidden_size])

        model = _finish_model(gb, [h])
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path} ({out_path.with_name(out_path.name + '.data').stat().st_size / 1e6:.1f} MB)")
    return out_path


# ---------------------------------------------------------------------------
# 3. DiT: dit_prepare.onnx + dit_step.onnx (bidirectional Qwen3.5-2048 + refiner)
# ---------------------------------------------------------------------------


def export_dit_prepare(dit_tensors: dict[str, torch.Tensor], out_dir: Path, *, max_frames: int = 1024) -> Path:
    """Export ODE-invariant DiT window preparation (runs once per window)."""
    print("[3a/5] Exporting dit_prepare.onnx (opset 29)...")
    gb, op = _start_builder("ace_music_dit_prepare")

    def init_f32(name: str, t: torch.Tensor) -> ir.Value:
        t = t.detach().to(torch.float32).contiguous()
        v = ir.val(
            name=name,
            type=ir.TensorType(ir.DataType.FLOAT),
            shape=ir.Shape(list(t.shape)),
            const_value=tensor_adapters.TorchTensor(t, name=name),
        )
        gb.graph.register_initializer(v)
        return v

    def linear(x: ir.Value, key: str, *, has_bias: bool = True) -> ir.Value:
        w = init_f32(f"{key}.weight_T", dit_tensors[f"{key}.weight"].to(torch.float32).T.contiguous())
        y = op.MatMul(x, w)
        if has_bias:
            b = init_f32(f"{key}.bias", dit_tensors[f"{key}.bias"])
            y = op.Add(y, b)
        return y

    prompt_in = _add_input(gb, "prompt_h", ir.DataType.FLOAT, [1, "prompt_len", 1024])
    lyric_in = _add_input(gb, "lyric_h", ir.DataType.FLOAT, [1, "lyric_len", 1024])
    music_tokens = _add_input(gb, "music_tokens", ir.DataType.INT64, ["frames"])

    # prefix_h = [prompt_proj(prompt), lyric_proj(lyric), null_token]
    p_h = linear(prompt_in, "model.prompt_proj")
    l_h = linear(lyric_in, "model.lyric_proj")
    null_tok = init_f32("model.vocal_ref_encoder.null_token", dit_tensors["model.vocal_ref_encoder.null_token"])
    prefix_h = op.Concat(p_h, l_h, null_tok, axis=1)

    # music_h = ace_music_token_proj(ace_music_token_embed(music_tokens))
    tok_emb_tbl = init_f32(
        "model.embeddings.ace_music_token_embed.weight",
        dit_tensors["model.embeddings.ace_music_token_embed.weight"],
    )
    music_emb = op.Gather(tok_emb_tbl, music_tokens, axis=0)
    music_h = linear(music_emb, "model.embeddings.ace_music_token_proj", has_bias=False)

    # static_tail = [src_proj(silence[:frames]), mask_embed(ones), time_embed(marks)]
    frames = op.Shape(music_tokens, start=0, end=1)
    frames_s = op.Squeeze(frames, op.Constant(value_ints=[0]))
    silence_tbl = init_f32("silence_latents", dit_tensors["silence_latents"][0, :max_frames])
    source = op.Slice(silence_tbl, op.Constant(value_ints=[0]), frames, op.Constant(value_ints=[0]))
    src_emb = linear(source, "model.src_proj")

    mask_tbl = init_f32("model.embeddings.mask_embed.weight", dit_tensors["model.embeddings.mask_embed.weight"])
    ones_idx = op.ConstantOfShape(frames, value=ir.tensor(np.array([1], dtype=np.int64)))
    mask_emb = op.Gather(mask_tbl, ones_idx, axis=0)

    time_tbl = init_f32("model.embeddings.time_embed.weight", dit_tensors["model.embeddings.time_embed.weight"])
    time_max = int(dit_tensors["model.embeddings.time_embed.weight"].shape[0]) - 1
    pos = op.Range(op.Constant(value_int=0), frames_s, op.Constant(value_int=1))
    c5 = op.Constant(value_int=5)
    rem = op.Mod(pos, c5)
    is_mark = op.Equal(rem, op.Constant(value_int=0))
    mark_val = op.Clip(
        op.Add(op.Div(pos, c5), op.Constant(value_int=1)),
        op.Constant(value_int=0),
        op.Constant(value_int=time_max),
    )
    marks = op.Where(is_mark, mark_val, op.Constant(value_int=0))
    time_emb = op.Gather(time_tbl, marks, axis=0)

    static_tail = op.Concat(src_emb, mask_emb, time_emb, axis=-1)

    prefix_h.name = "prefix_h"
    prefix_h.type = ir.TensorType(ir.DataType.FLOAT)
    prefix_h.shape = ir.Shape([1, "prefix_len", 2048])

    static_tail.name = "static_tail"
    static_tail.type = ir.TensorType(ir.DataType.FLOAT)
    static_tail.shape = ir.Shape(["frames", 6144])

    music_h.name = "music_h"
    music_h.type = ir.TensorType(ir.DataType.FLOAT)
    music_h.shape = ir.Shape(["frames", 2048])

    model = _finish_model(gb, [prefix_h, static_tail, music_h])
    out_path = out_dir / "dit_prepare.onnx"
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path} ({out_path.with_name(out_path.name + '.data').stat().st_size / 1e6:.1f} MB)")
    return out_path


def _dit_full_attn_noncausal(
    op: OpBuilder,
    attn: Qwen35Attention,
    hidden_states: ir.Value,
    pos_emb: tuple[ir.Value, ir.Value],
    *,
    return_query: bool = False,
) -> tuple[ir.Value, ir.Value | None]:
    """Run mobius Qwen35Attention with is_causal=0 (bidirectional DiT), optionally returning rotated Q."""
    q_gate = attn.q_proj(op, hidden_states)
    q_gate = op.Reshape(q_gate, [0, 0, attn.num_attention_heads, attn.head_dim * 2])
    query_states, gate = op.Split(q_gate, num_outputs=2, axis=-1, _outputs=2)
    gate = op.Reshape(gate, [0, 0, -1])

    key_states = attn.k_proj(op, hidden_states)
    value_states = attn.v_proj(op, hidden_states)

    key_states = op.Reshape(key_states, [0, 0, -1, attn.head_dim])
    query_states = attn.q_norm(op, query_states)
    key_states = attn.k_norm(op, key_states)
    query_states = op.Reshape(query_states, [0, 0, -1])
    key_states = op.Reshape(key_states, [0, 0, -1])

    query_states = apply_rotary_pos_emb(
        op,
        x=query_states,
        position_embeddings=pos_emb,
        num_heads=attn.num_attention_heads,
        rotary_embedding_dim=attn.rotary_embedding_dim,
        interleaved=attn._rope_interleave,
    )
    key_states = apply_rotary_pos_emb(
        op,
        x=key_states,
        position_embeddings=pos_emb,
        num_heads=attn.num_key_value_heads,
        rotary_embedding_dim=attn.rotary_embedding_dim,
        interleaved=attn._rope_interleave,
    )

    attn_output, _, _ = _apply_attention(
        op,
        query_states,
        key_states,
        value_states,
        None,
        None,
        None,
        num_attention_heads=attn.num_attention_heads,
        num_key_value_heads=attn.num_key_value_heads,
        scale=attn.scaling,
        is_causal=0,
    )
    attn_output = op.Mul(attn_output, op.Sigmoid(gate))
    attn_output = attn.o_proj(op, attn_output)
    return attn_output, (query_states if return_query else None)


def _dit_gdn_with_query(
    op: OpBuilder,
    gdn,
    hidden_states: ir.Value,
    *,
    return_query: bool = False,
) -> tuple[ir.Value, ir.Value | None]:
    """Run mobius Qwen35GatedDeltaNet and optionally return the post-conv unnormalized Q for refiner."""
    output, _, _ = gdn(op, hidden_states, None, None)
    if not return_query:
        return output, None

    # Recover post-conv query [B, T, key_dim] identically to dit_tower.py::_gdn_with_query.
    batch_dim = op.Shape(hidden_states, start=0, end=1)
    qkv = gdn.in_proj_qkv(op, hidden_states)
    q_proj = op.Slice(
        qkv,
        op.Constant(value_ints=[0]),
        op.Constant(value_ints=[gdn.key_dim]),
        op.Constant(value_ints=[2]),
    )
    q_t = op.Transpose(q_proj, perm=[0, 2, 1])  # [B, key_dim, T]
    conv_w_q = op.Slice(
        gdn.conv1d.weight,
        op.Constant(value_ints=[0]),
        op.Constant(value_ints=[gdn.key_dim]),
        op.Constant(value_ints=[0]),
    )
    zero_state = op.Expand(
        op.CastLike(op.Constant(value_float=0.0), hidden_states),
        op.Concat(batch_dim, op.Constant(value_ints=[gdn.key_dim, gdn.conv_kernel_size - 1]), axis=0),
    )
    conv_bias = op.Expand(
        op.CastLike(op.Constant(value_float=0.0), gdn.conv1d.weight),
        op.Constant(value_ints=[gdn.key_dim]),
    )
    q_conv, _ = op.CausalConvWithState(
        q_t,
        conv_w_q,
        conv_bias,
        zero_state,
        activation="silu",
        _domain="com.microsoft",
        _outputs=2,
    )
    q_out = op.Transpose(q_conv, perm=[0, 2, 1])  # [B, T, key_dim]
    return output, q_out


def export_dit_step(dit_tensors: dict[str, torch.Tensor], dit_cfg: dict, out_dir: Path, *, max_pos: int = 2048) -> Path:
    """Export the 24-layer bidirectional FlowText2Music DiT ODE step with layers 18..23 refiner."""
    print("[3b/5] Exporting dit_step.onnx (24-layer bidirectional Qwen3.5-2048 + refiner via mobius, opset 29)...")
    arch = _qwen35_arch_config(dit_cfg["tower"], max_pos=max_pos)
    hidden = arch.hidden_size  # 2048

    with override_flags(experimental_opset29=True), build_context(STANDARD_OPSET29_CAPS, ir.DataType.FLOAT):
        layers = [Qwen35DecoderLayer(arch, layer_idx=i) for i in range(arch.num_hidden_layers)]
        final_norm = OffsetRMSNorm(hidden, eps=arch.rms_norm_eps)
        for i, layer in enumerate(layers):
            _bind_module_weights(layer, dit_tensors, prefix=f"model.transformer.layers.{i}.")
        _bind_module_weights(final_norm, dit_tensors, prefix="model.final_norm.")

        gb, op = _start_builder("ace_music_dit_step")
        for layer in layers:
            _register_module_params(gb, layer)
        _register_module_params(gb, final_norm)
        cos_cache, sin_cache = _make_rope_caches(arch, max_pos=max_pos)
        gb.graph.register_initializer(cos_cache)
        gb.graph.register_initializer(sin_cache)

        def init_f32(name: str, t: torch.Tensor) -> ir.Value:
            t = t.detach().to(torch.float32).contiguous()
            v = ir.val(
                name=name,
                type=ir.TensorType(ir.DataType.FLOAT),
                shape=ir.Shape(list(t.shape)),
                const_value=tensor_adapters.TorchTensor(t, name=name),
            )
            gb.graph.register_initializer(v)
            return v

        def linear_2d(x: ir.Value, w_tensor: torch.Tensor, b_tensor: torch.Tensor | None, name: str) -> ir.Value:
            wt = init_f32(f"{name}.weight_T", w_tensor.to(torch.float32).T.contiguous())
            y = op.MatMul(x, wt)
            if b_tensor is not None:
                b = init_f32(f"{name}.bias", b_tensor)
                y = op.Add(y, b)
            return y

        # Inputs
        value_in = _add_input(gb, "value", ir.DataType.FLOAT, ["frames", 128])
        time_in = _add_input(gb, "time", ir.DataType.FLOAT, [1])
        prefix_h = _add_input(gb, "prefix_h", ir.DataType.FLOAT, [1, "prefix_len", hidden])
        static_tail = _add_input(gb, "static_tail", ir.DataType.FLOAT, ["frames", 6144])
        music_h = _add_input(gb, "music_h", ir.DataType.FLOAT, ["frames", hidden])

        # target_emb + patch-1 proj_in + music_h
        target_emb = linear_2d(
            value_in, dit_tensors["model.target_proj.weight"], dit_tensors["model.target_proj.bias"], "target_proj"
        )
        audio_4d = op.Concat(target_emb, static_tail, axis=-1)
        audio_h = op.Add(
            linear_2d(
                audio_4d,
                dit_tensors["model.proj_in.weight"][:, :, 0],
                dit_tensors["model.proj_in.bias"],
                "proj_in",
            ),
            music_h,
        )  # [frames, 2048]

        # TimestepEmbedding(time): sinusoidal [1, 256] -> Linear -> SiLU -> Linear -> [1, 1, 2048]
        half = 128
        freqs_np = np.exp(-math.log(10000.0) * np.arange(0, half, dtype=np.float32) / half)
        freqs = init_f32("t_embed.freqs", torch.from_numpy(freqs_np[None, :]))
        t_col = op.Unsqueeze(time_in, op.Constant(value_ints=[1]))  # [1, 1]
        angles = op.Mul(t_col, freqs)  # [1, 128]
        t_freq = op.Concat(op.Cos(angles), op.Sin(angles), axis=-1)  # [1, 256]
        t_h = linear_2d(
            t_freq, dit_tensors["model.t_embed.mlp.0.weight"], dit_tensors["model.t_embed.mlp.0.bias"], "t_mlp0"
        )
        t_h = op.Swish(t_h)
        t_h = linear_2d(
            t_h, dit_tensors["model.t_embed.mlp.2.weight"], dit_tensors["model.t_embed.mlp.2.bias"], "t_mlp2"
        )
        time_h = op.Unsqueeze(t_h, op.Constant(value_ints=[1]))  # [1, 1, 2048]

        audio_3d = op.Unsqueeze(audio_h, op.Constant(value_ints=[0]))  # [1, frames, 2048]
        packed = op.Concat(prefix_h, time_h, audio_3d, axis=1)  # [1, total_len, 2048]

        # Positions, reverse index, and audio_start
        total_len = op.Shape(packed, start=1, end=2)
        total_len_s = op.Squeeze(total_len, op.Constant(value_ints=[0]))
        frames_len = op.Shape(value_in, start=0, end=1)
        audio_start = op.Sub(total_len, frames_len)  # [1]
        pos_1d = op.Range(op.Constant(value_int=0), total_len_s, op.Constant(value_int=1))
        pos_ids = op.Unsqueeze(pos_1d, op.Constant(value_ints=[0]))
        pos_emb = get_rotary_pos_emb(op, pos_ids, cos_cache, sin_cache)
        reverse_idx = op.Range(
            op.Sub(total_len_s, op.Constant(value_int=1)),
            op.Constant(value_int=-1),
            op.Constant(value_int=-1),
        )
        zero_1d = op.Constant(value_ints=[0])
        axis1 = op.Constant(value_ints=[1])

        h = packed
        for idx, layer in enumerate(layers):
            is_refiner = idx >= 18
            is_full = layer.layer_type == "full_attention"
            is_reverse_gdn = (not is_full) and (idx % 2 == 1)

            if is_refiner:
                normed = layer.input_layernorm(op, h)
                if is_full:
                    mixed, query = _dit_full_attn_noncausal(op, layer.self_attn, normed, pos_emb, return_query=True)
                    n_heads, h_dim = arch.num_attention_heads, arch.head_dim
                else:
                    scan_in = op.Gather(normed, reverse_idx, axis=1) if is_reverse_gdn else normed
                    mixed, query = _dit_gdn_with_query(op, layer.linear_attn, scan_in, return_query=True)
                    if is_reverse_gdn:
                        mixed = op.Gather(mixed, reverse_idx, axis=1)
                        query = op.Gather(query, reverse_idx, axis=1)
                    n_heads, h_dim = arch.linear_num_key_heads, arch.linear_key_head_dim

                # Refiner cross-attention on audio rows: query [1, frames, 2048] vs refiner_key/value [1, 16, 2048]
                audio_q = op.Slice(query, audio_start, total_len, axis1)
                rk = init_f32(
                    f"layers.{idx}.refiner_key",
                    dit_tensors[f"model.transformer.layers.{idx}.refiner_key"].unsqueeze(0),
                )
                rv = init_f32(
                    f"layers.{idx}.refiner_value",
                    dit_tensors[f"model.transformer.layers.{idx}.refiner_value"].unsqueeze(0),
                )
                rscale = init_f32(
                    f"layers.{idx}.refiner_scale",
                    dit_tensors[f"model.transformer.layers.{idx}.refiner_scale"],
                )
                ref_upd, _, _ = _apply_attention(
                    op,
                    audio_q,
                    rk,
                    rv,
                    None,
                    None,
                    None,
                    num_attention_heads=n_heads,
                    num_key_value_heads=n_heads,
                    scale=1.0 / math.sqrt(h_dim),
                    is_causal=0,
                )
                prefix_mixed = op.Slice(mixed, zero_1d, audio_start, axis1)
                audio_mixed = op.Slice(mixed, audio_start, total_len, axis1)
                audio_mixed = op.Add(audio_mixed, op.Mul(ref_upd, rscale))
                residual = op.Add(h, op.Concat(prefix_mixed, audio_mixed, axis=1))
                h = op.Add(residual, layer.mlp(op, layer.post_attention_layernorm(op, residual)))
            elif is_full:
                residual = h
                normed = layer.input_layernorm(op, h)
                attn_out, _ = _dit_full_attn_noncausal(op, layer.self_attn, normed, pos_emb, return_query=False)
                h = op.Add(residual, attn_out)
                h = op.Add(h, layer.mlp(op, layer.post_attention_layernorm(op, h)))
            elif is_reverse_gdn:
                h_rev = op.Gather(h, reverse_idx, axis=1)
                h_rev, _ = layer(op, h_rev, None, pos_emb, None)
                h = op.Gather(h_rev, reverse_idx, axis=1)
            else:
                h, _ = layer(op, h, None, pos_emb, None)

        h = final_norm(op, h)
        # Extract audio tail [1, frames, 2048] -> [frames, 2048]
        audio_out = op.Squeeze(op.Slice(h, audio_start, total_len, axis1), op.Constant(value_ints=[0]))
        # depatched = F.linear(audio_out, proj_out.weight[:, :, 0].T, proj_out.bias)
        # Note: F.linear computes x @ W.T + b; passing W = proj_out.weight[:, :, 0].T means W.T = proj_out.weight[:, :, 0]!
        depatched = linear_2d(
            audio_out,
            dit_tensors["model.proj_out.weight"][:, :, 0].T.contiguous(),
            dit_tensors["model.proj_out.bias"],
            "proj_out",
        )
        vel = linear_2d(
            depatched,
            dit_tensors["model.flow_head.weight"],
            dit_tensors["model.flow_head.bias"],
            "flow_head",
        )
        vel.name = "velocity"
        vel.type = ir.TensorType(ir.DataType.FLOAT)
        vel.shape = ir.Shape(["frames", 128])

        model = _finish_model(gb, [vel])
    out_path = out_dir / "dit_step.onnx"
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path} ({out_path.with_name(out_path.name + '.data').stat().st_size / 1e6:.1f} MB)")
    return out_path


# ---------------------------------------------------------------------------
# 4. Looped Qwen3.5-2B LM: lm_prelude, lm_recurrent_block (orthoinj), lm_coda
# ---------------------------------------------------------------------------


def _build_lm_stage(
    name: str,
    arch: ArchitectureConfig,
    layer_range: range,
    lm_tensors: dict[str, torch.Tensor],
    loop_tensors: dict[str, torch.Tensor],
    ortho_eps: float,
    out_path: Path,
    *,
    stage: str,  # "prelude" | "recurrent" | "coda"
    max_pos: int = 2048,
) -> Path:
    print(f"  Exporting {out_path.name} (layers {layer_range.start}..{layer_range.stop}, stage={stage}, opset 29)...")
    with override_flags(experimental_opset29=True), build_context(STANDARD_OPSET29_CAPS, ir.DataType.FLOAT):
        layers = [Qwen35DecoderLayer(arch, layer_idx=i) for i in layer_range]
        for layer, phys_idx in zip(layers, layer_range):
            _bind_module_weights(layer, lm_tensors, prefix=f"model.language_model.layers.{phys_idx}.")

        gb, op = _start_builder(f"ace_music_{name}")
        for layer in layers:
            _register_module_params(gb, layer)
        cos_cache, sin_cache = _make_rope_caches(arch, max_pos=max_pos)
        gb.graph.register_initializer(cos_cache)
        gb.graph.register_initializer(sin_cache)

        def init_f32(iname: str, t: torch.Tensor) -> ir.Value:
            t = t.detach().to(torch.float32).contiguous()
            v = ir.val(
                name=iname,
                type=ir.TensorType(ir.DataType.FLOAT),
                shape=ir.Shape(list(t.shape)),
                const_value=tensor_adapters.TorchTensor(t, name=iname),
            )
            gb.graph.register_initializer(v)
            return v

        hidden_dim = arch.hidden_size
        kv_heads = arch.num_key_value_heads
        head_dim = arch.head_dim
        conv_dim = arch.linear_num_key_heads * arch.linear_key_head_dim * 2 + arch.linear_num_value_heads * arch.linear_value_head_dim
        conv_k_minus_1 = arch.linear_conv_kernel_dim - 1
        v_heads = arch.linear_num_value_heads
        k_dim = arch.linear_key_head_dim
        v_dim = arch.linear_value_head_dim

        # Primary inputs per stage
        if stage == "prelude":
            input_ids = _add_input(gb, "input_ids", ir.DataType.INT64, ["batch", "sequence"])
            embed_w = init_f32("embed_tokens.weight", lm_tensors["model.language_model.embed_tokens.weight"])
            h = op.Gather(embed_w, input_ids, axis=0)
            seq_len_1d = op.Shape(input_ids, start=1, end=2)
        elif stage == "recurrent":
            state_in = _add_input(gb, "state_in", ir.DataType.FLOAT, ["batch", "sequence", hidden_dim])
            prelude_write = _add_input(gb, "prelude_write", ir.DataType.FLOAT, ["batch", "sequence", hidden_dim])
            # Exact ACE-Music-V1-Flash orthogonal injection (`loop_boundary.py::inject`)
            step = torch.nn.functional.softplus(loop_tensors["dt_bias"].float())
            decay_t = torch.exp(-step * loop_tensors["log_a"].float().exp())
            decay_v = init_f32("loop.decay", decay_t)
            eps_v = op.Constant(value_float=float(ortho_eps))
            retained = op.Mul(state_in, decay_v)
            axis_last = op.Constant(value_ints=[-1])
            dot_rw = op.ReduceSum(op.Mul(retained, prelude_write), axis_last, keepdims=1)
            dot_ww = op.ReduceSum(op.Mul(prelude_write, prelude_write), axis_last, keepdims=1)
            coeff = op.Div(dot_rw, op.Add(dot_ww, eps_v))
            h = op.Add(op.Sub(retained, op.Mul(coeff, prelude_write)), prelude_write)
            seq_len_1d = op.Shape(state_in, start=1, end=2)
        else:  # coda
            h = _add_input(gb, "hidden", ir.DataType.FLOAT, ["batch", "sequence", hidden_dim])
            seq_len_1d = op.Shape(h, start=1, end=2)

        # Register state inputs (indexed by local layer index 0..len(layer_range) matching port_templates)
        past_states: list[tuple[ir.Value, ir.Value]] = []
        first_kv_past: ir.Value | None = None
        for local_i, layer in enumerate(layers):
            if layer.layer_type == "linear_attention":
                c_in = _add_input(gb, f"conv_in.{local_i}", ir.DataType.FLOAT, ["batch", conv_dim, conv_k_minus_1])
                s_in = _add_input(gb, f"ssm_in.{local_i}", ir.DataType.FLOAT, ["batch", v_heads, k_dim, v_dim])
                past_states.append((c_in, s_in))
            else:
                pk = _add_input(gb, f"past_key.{local_i}", ir.DataType.FLOAT, ["batch", kv_heads, "kv_seq", head_dim])
                pv = _add_input(gb, f"past_value.{local_i}", ir.DataType.FLOAT, ["batch", kv_heads, "kv_seq", head_dim])
                if first_kv_past is None:
                    first_kv_past = pk
                past_states.append((pk, pv))

        assert first_kv_past is not None, "Each LM stage must contain at least one full_attention layer"
        # Derive exact position_ids = [past_seq, past_seq + 1, ..., past_seq + seq_len - 1]
        past_seq_s = op.Squeeze(op.Shape(first_kv_past, start=2, end=3), op.Constant(value_ints=[0]))
        seq_len_s = op.Squeeze(seq_len_1d, op.Constant(value_ints=[0]))
        pos_1d = op.Range(past_seq_s, op.Add(past_seq_s, seq_len_s), op.Constant(value_int=1))
        pos_ids = op.Unsqueeze(pos_1d, op.Constant(value_ints=[0]))
        pos_emb = get_rotary_pos_emb(op, pos_ids, cos_cache, sin_cache)

        present_outputs: list[ir.Value] = []
        for local_i, (layer, pkv) in enumerate(zip(layers, past_states)):
            # Unpadded batch=1 causal decoding: attention_bias=None lets ONNX Attention(is_causal=1) mask causally.
            h, present = layer(op, h, None, pos_emb, pkv)
            if layer.layer_type == "linear_attention":
                c_out, s_out = present
                c_out.name = f"conv_out.{local_i}"
                c_out.type = ir.TensorType(ir.DataType.FLOAT)
                c_out.shape = ir.Shape(["batch", conv_dim, conv_k_minus_1])
                s_out.name = f"ssm_out.{local_i}"
                s_out.type = ir.TensorType(ir.DataType.FLOAT)
                s_out.shape = ir.Shape(["batch", v_heads, k_dim, v_dim])
                present_outputs.extend([c_out, s_out])
            else:
                pk_out, pv_out = present
                pk_out.name = f"present_key.{local_i}"
                pk_out.type = ir.TensorType(ir.DataType.FLOAT)
                pk_out.shape = ir.Shape(["batch", kv_heads, "total_seq", head_dim])
                pv_out.name = f"present_value.{local_i}"
                pv_out.type = ir.TensorType(ir.DataType.FLOAT)
                pv_out.shape = ir.Shape(["batch", kv_heads, "total_seq", head_dim])
                present_outputs.extend([pk_out, pv_out])

        primary_outputs: list[ir.Value] = []
        if stage == "prelude":
            # Compute prelude_write = (h @ projection.T) * scale AND gather init_state[pos_ids]
            step = torch.nn.functional.softplus(loop_tensors["dt_bias"].float())
            proj_w_t = init_f32("loop.projection_T", loop_tensors["projection.weight"].float().T.contiguous())
            scale_v = init_f32("loop.scale", step)
            prelude_write = op.Mul(op.MatMul(h, proj_w_t), scale_v)
            prelude_write.name = "hidden"
            prelude_write.type = ir.TensorType(ir.DataType.FLOAT)
            prelude_write.shape = ir.Shape(["batch", "sequence", hidden_dim])

            # Match upstream seed-42 initial_state table: randn(24576, 2048, seed=42) / sqrt(2048)
            gen = torch.Generator(device="cpu").manual_seed(42)
            full_init = torch.randn(24576, hidden_dim, generator=gen) / math.sqrt(hidden_dim)
            init_tbl = init_f32("loop.initial_state", full_init[:max_pos].contiguous())
            init_state = op.Gather(init_tbl, pos_ids, axis=0)
            init_state.name = "init_state"
            init_state.type = ir.TensorType(ir.DataType.FLOAT)
            init_state.shape = ir.Shape(["batch", "sequence", hidden_dim])
            primary_outputs = [prelude_write, init_state]
        elif stage == "recurrent":
            h.name = "hidden"
            h.type = ir.TensorType(ir.DataType.FLOAT)
            h.shape = ir.Shape(["batch", "sequence", hidden_dim])
            primary_outputs = [h]
        else:  # coda: norm + slice last token + tied lm_head
            final_norm = OffsetRMSNorm(hidden_dim, eps=arch.rms_norm_eps)
            _bind_module_weights(final_norm, lm_tensors, prefix="model.language_model.norm.")
            _register_module_params(gb, final_norm)
            h_last = op.Slice(
                h,
                op.Constant(value_ints=[-1]),
                op.Constant(value_ints=[2**31 - 1]),
                op.Constant(value_ints=[1]),
            )
            h_norm = final_norm(op, h_last)
            lm_head_t = init_f32(
                "lm_head.weight_T",
                lm_tensors["model.language_model.embed_tokens.weight"].to(torch.float32).T.contiguous(),
            )
            logits = op.MatMul(h_norm, lm_head_t)
            logits.name = "logits"
            logits.type = ir.TensorType(ir.DataType.FLOAT)
            logits.shape = ir.Shape(["batch", 1, arch.vocab_size])
            primary_outputs = [logits]

        model = _finish_model(gb, primary_outputs + present_outputs)
    _save_model_external(model, out_path, check=True)
    print(f"  saved {out_path} ({out_path.with_name(out_path.name + '.data').stat().st_size / 1e6:.1f} MB)")
    return out_path


def export_lm(snapshot: Path, out_dir: Path, *, max_pos: int = 2048) -> None:
    print("[4/5] Exporting Looped Qwen3.5-2B LM (prelude + shared recurrent_block + coda via mobius, opset 29)...")
    lm_dir = snapshot / "lm"
    raw_cfg = json.loads((lm_dir / "config.json").read_text())
    text_cfg = raw_cfg.get("text_config") or raw_cfg
    loop_cfg = json.loads((lm_dir / "loop" / "config.json").read_text())
    ortho_eps = float(loop_cfg.get("ortho_eps", 1e-6))
    arch = _qwen35_arch_config(text_cfg, max_pos=max_pos)

    lm_tensors = map_safetensors(lm_dir / "model.safetensors")
    loop_tensors = map_safetensors(lm_dir / "loop" / "weights.safetensors")

    _build_lm_stage("lm_prelude", arch, range(0, 8), lm_tensors, loop_tensors, ortho_eps, out_dir / "lm_prelude.onnx", stage="prelude", max_pos=max_pos)
    _build_lm_stage("lm_recurrent_block", arch, range(8, 16), lm_tensors, loop_tensors, ortho_eps, out_dir / "lm_recurrent_block.onnx", stage="recurrent", max_pos=max_pos)
    _build_lm_stage("lm_coda", arch, range(16, 24), lm_tensors, loop_tensors, ortho_eps, out_dir / "lm_coda.onnx", stage="coda", max_pos=max_pos)
    del lm_tensors, loop_tensors
    gc.collect()


# ---------------------------------------------------------------------------
# 5. inference_metadata.yaml (v1 contract for the real opset-29 package)
# ---------------------------------------------------------------------------


def write_real_metadata(out_dir: Path) -> Path:
    print("[5/5] Writing inference_metadata.yaml (v1 self-contained contract)...")
    yaml_text = """schema_version: v1
hardware_requirements:
  weight_memory_mb: 21500.0
  max_activation_memory_mb: 2048.0
  static_shapes_only: false
  required_dtypes: [float32]
extensions:
  org.onnx.genai.ace-music-v1-flash:
    version: "1"
    requirement: ignorable
    config:
      opset: 29
      music_token_rate_hz: 25
      sample_rate_hz: 48000
      channels: 2
      loop_depth: 2
      injection: orthoinj
      ortho_eps: 1.0e-6
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      request.prompt_ids:
        contract: { dtype: int64, shape: [batch, prompt_seq], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: application, name: prompt_ids }
      request.lyric_ids:
        contract: { dtype: int64, shape: [batch, lyric_seq], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: application, name: lyric_ids }
      request.max_iterations:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: max_iterations }
        source: { kind: request }
        required: false
        default: 150
      package.sequence_capacity:
        contract: { dtype: int64, shape: [1] }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 2048
      package.kv_empty_seed:
        contract: { dtype: float32, shape: [batch, 2, 0, 256], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0.0
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, generated], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      lm_prelude:
        implementation: { kind: onnx, artifact: lm_prelude.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            hidden: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
            init_state: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids }
      lm_recurrent_block:
        implementation: { kind: onnx, artifact: lm_recurrent_block.onnx }
        ports:
          inputs:
            state_in: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
            prelude_write: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            hidden: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
      lm_coda:
        implementation: { kind: onnx, artifact: lm_coda.onnx }
        ports:
          inputs:
            hidden: { dtype: float32, shape: [batch, sequence, 2048], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float32, shape: [batch, 1, 280845], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { logits: logits }
      token_policy:
        implementation: { kind: binding }
        contract: { id: onnx-genai.token-policy, version: "1.0" }
        ports:
          inputs:
            logits: { dtype: float32, shape: [batch, 1, 280845], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            token: { dtype: int64, shape: [batch, 1], batch_layout: { kind: request_aligned, axis: 0 } }
            active: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            done: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            accepted_len: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { logits: logits }
      prompt_encoder:
        implementation: { kind: onnx, artifact: prompt_encoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, prompt_seq], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            hidden: { dtype: float32, shape: [batch, prompt_seq, 1024], batch_layout: { kind: request_aligned, axis: 0 } }
      lyrics_encoder:
        implementation: { kind: onnx, artifact: lyrics_encoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, lyric_seq], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            hidden: { dtype: float32, shape: [batch, lyric_seq, 1024], batch_layout: { kind: request_aligned, axis: 0 } }
      dit_prepare:
        implementation: { kind: onnx, artifact: dit_prepare.onnx }
        ports:
          inputs:
            prompt_h: { dtype: float32, shape: [1, prompt_seq, 1024] }
            lyric_h: { dtype: float32, shape: [1, lyric_seq, 1024] }
            music_tokens: { dtype: int64, shape: [frames] }
          outputs:
            prefix_h: { dtype: float32, shape: [1, prefix_len, 2048] }
            static_tail: { dtype: float32, shape: [frames, 6144] }
            music_h: { dtype: float32, shape: [frames, 2048] }
      dit_step:
        implementation: { kind: onnx, artifact: dit_step.onnx }
        ports:
          inputs:
            value: { dtype: float32, shape: [frames, 128] }
            time: { dtype: float32, shape: [1] }
            prefix_h: { dtype: float32, shape: [1, prefix_len, 2048] }
            static_tail: { dtype: float32, shape: [frames, 6144] }
            music_h: { dtype: float32, shape: [frames, 2048] }
          outputs:
            velocity: { dtype: float32, shape: [frames, 128] }
      audio_decoder:
        implementation: { kind: onnx, artifact: audio_decoder.onnx }
        ports:
          inputs:
            latent: { dtype: float32, shape: [batch, frames, 128], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            pcm: { dtype: float32, shape: [batch, 2, audio_samples], batch_layout: { kind: request_aligned, axis: 0 } }
    state:
      sequence:      { contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: request.input_ids, recurrence: { kind: bounded, axis: 1, max: package.sequence_capacity } }
      active:        { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.active, recurrence: { kind: invariant } }
      done:          { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.done, recurrence: { kind: invariant } }
      accepted_len:  { contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.accepted_len, recurrence: { kind: invariant } }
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
                - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          prelude_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_prelude:
                - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          prelude_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_prelude:
                - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass0_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              lm_recurrent_block:
                - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          recur_pass0_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_recurrent_block:
                - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass0_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_recurrent_block:
                - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass1_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              lm_recurrent_block:
                - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          recur_pass1_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_recurrent_block:
                - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          recur_pass1_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_recurrent_block:
                - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          coda_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              lm_coda:
                - { input: "past_key.{layer}", output: "present_key.{layer}", role: key, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
                - { input: "past_value.{layer}", output: "present_value.{layer}", role: value, contract: { dtype: float32, shape: [batch, 2, kv_seq, 256], batch_layout: { kind: request_aligned, axis: 0 } }, initializer: package.kv_empty_seed, recurrence: { kind: bounded, axis: 2, max: package.sequence_capacity }, layers: { kind: explicit, indices: [3, 7] } }
          coda_ssm:
            kind: recurrent
            layout: bnhw
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_coda:
                - { input: "ssm_in.{layer}", output: "ssm_out.{layer}", contract: { dtype: float32, shape: [batch, 16, 128, 128], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
          coda_conv:
            kind: recurrent
            layout: bck
            aliasing: permitted
            update: { kind: replace }
            port_templates:
              lm_coda:
                - { input: "conv_in.{layer}", output: "conv_out.{layer}", contract: { dtype: float32, shape: [batch, 6144, 3], batch_layout: { kind: request_aligned, axis: 0 } }, recurrence: { kind: invariant }, layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] } }
    steps:
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        termination: generation_eos
        carried:
          - { cell: sequence, next: step.token }
          - { cell: active, next: body.active }
          - { cell: done, next: body.done }
          - { cell: accepted_len, next: body.accepted_len }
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
            inputs: { input_ids: sequence }
            outputs: { hidden: step.prelude_h, init_state: step.init_state }
            state_groups: [prelude_kv, prelude_ssm, prelude_conv]
          - kind: invoke
            component: lm_recurrent_block
            inputs: { state_in: step.init_state, prelude_write: step.prelude_h }
            outputs: { hidden: step.recur0_h }
            state_groups: [recur_pass0_kv, recur_pass0_ssm, recur_pass0_conv]
          - kind: invoke
            component: lm_recurrent_block
            inputs: { state_in: step.recur0_h, prelude_write: step.prelude_h }
            outputs: { hidden: step.recur1_h }
            state_groups: [recur_pass1_kv, recur_pass1_ssm, recur_pass1_conv]
          - kind: invoke
            component: lm_coda
            inputs: { hidden: step.recur1_h }
            outputs: { logits: step.logits }
            state_groups: [coda_kv, coda_ssm, coda_conv]
          - kind: invoke
            component: token_policy
            inputs: { logits: step.logits }
            outputs: { token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
"""
    p = out_dir / "inference_metadata.yaml"
    p.write_text(yaml_text, encoding="utf-8")
    return p


def convert_all(snapshot: Path, out_dir: Path, *, only: set[str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    want = lambda k: (only is None) or (k in only)

    if want("decoder"):
        export_audio_decoder(snapshot, out_dir)
    if want("dit") or want("text"):
        dit_dir = snapshot / "dit"
        dit_cfg = json.loads((dit_dir / "config.json").read_text())
        dit_tensors = map_safetensors(dit_dir / "weights.safetensors")
        if want("text"):
            print("[2/5] Exporting prompt_encoder.onnx & lyrics_encoder.onnx...")
            export_text_encoder(dit_tensors, dit_cfg, "prompt_encoder", out_dir / "prompt_encoder.onnx")
            export_text_encoder(dit_tensors, dit_cfg, "lyrics_encoder", out_dir / "lyrics_encoder.onnx")
        if want("dit"):
            export_dit_prepare(dit_tensors, out_dir)
            export_dit_step(dit_tensors, dit_cfg, out_dir)
        del dit_tensors
        gc.collect()
    if want("lm"):
        export_lm(snapshot, out_dir)
    if want("metadata"):
        write_real_metadata(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["decoder", "text", "dit", "lm", "metadata"],
        default=None,
    )
    args = parser.parse_args()
    convert_all(args.snapshot, args.output_dir, only=set(args.only) if args.only else None)
    print(f"Done converting ACE-Music-V1-Flash to opset {OPSET} in {args.output_dir}")


if __name__ == "__main__":
    main()
