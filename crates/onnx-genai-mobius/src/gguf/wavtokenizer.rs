//! GGUF frontend for `wavtokenizer-dec` audio-codec decoder.
use super::BuildOptions;
use super::dense::{bindings, number, scalar};
use super::modern_dense::{invalid, opt_usize};
use crate::Result;
use crate::component::LinearWeights;
use crate::models::wavtokenizer::{
    ConvNeXtLayer, PosNetLayer, WavTokenizerDecoder, WavTokenizerDefinition,
};
use onnx_runtime_loader::GgufIndex;

pub(crate) fn supports(arch: &str) -> bool {
    arch == "wavtokenizer-dec"
}

pub(crate) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<WavTokenizerDecoder> {
    let p = "wavtokenizer-dec";
    let key = |s: &str| format!("{p}.{s}");
    let tensors = bindings(index);
    let emb = tensors
        .get("token_embd.weight")
        .ok_or_else(|| invalid("token_embd.weight", "missing token embedding weight"))?;
    if emb.logical_shape.len() != 2 {
        return Err(invalid(
            "token_embd.weight",
            format!(
                "expected rank-2 embedding weight, got {:?}",
                emb.logical_shape
            ),
        ));
    }
    let input_vocab = emb.logical_shape[0];
    let embd = emb.logical_shape[1];
    let conv1d = tensors
        .get("conv1d.weight")
        .ok_or_else(|| invalid("conv1d.weight", "missing wavtokenizer stem conv1d.weight"))?;
    if conv1d.logical_shape.len() != 3 {
        return Err(invalid(
            "conv1d.weight",
            format!(
                "expected rank-3 conv1d weight, got {:?}",
                conv1d.logical_shape
            ),
        ));
    }
    let posnet_embd = conv1d.logical_shape[0];
    let output_w = tensors
        .get("output.weight")
        .ok_or_else(|| invalid("output.weight", "missing wavtokenizer output.weight"))?;
    if output_w.logical_shape.len() != 2 {
        return Err(invalid(
            "output.weight",
            format!(
                "expected rank-2 output weight, got {:?}",
                output_w.logical_shape
            ),
        ));
    }
    let output_dim = output_w.logical_shape[0];
    let context = opt_usize(index, &key("context_length"))?.unwrap_or(4096);
    let norm_eps = number(index, &key("attention.layer_norm_epsilon"), Some(1e-5))? as f32;
    let group_norm_eps = number(index, &key("attention.group_norm_epsilon"), Some(1e-6))? as f32;
    let norm_groups = opt_usize(index, &key("attention.group_norm_groups"))?.unwrap_or(32);

    let posnet_count = opt_usize(index, &key("posnet.block_count"))?.unwrap_or(6);
    if posnet_count == 0 || posnet_count > options.max_layers {
        return Err(invalid(
            &key("posnet.block_count"),
            format!(
                "posnet layer count {posnet_count} must be between 1 and {}",
                options.max_layers
            ),
        ));
    }
    let convnext_count = opt_usize(index, &key("convnext.block_count"))?
        .or(opt_usize(index, &key("block_count"))?)
        .unwrap_or_else(|| {
            (0..options.max_layers)
                .take_while(|i| tensors.contains_key(&format!("convnext.{i}.dw.weight")))
                .count()
        });
    if convnext_count == 0 || convnext_count > options.max_layers {
        return Err(invalid(
            &key("convnext.block_count"),
            format!("convnext layer count {convnext_count} out of bounds"),
        ));
    }
    let _ = scalar(index, &key("embedding_length")).ok();

    let mut posnet_layers = Vec::with_capacity(posnet_count);
    for i in 0..posnet_count {
        let s = format!("posnet.{i}");
        if tensors.contains_key(&format!("{s}.conv1.weight")) {
            posnet_layers.push(PosNetLayer::ResNet {
                norm1_w: format!("{s}.norm1.weight"),
                norm1_b: format!("{s}.norm1.bias"),
                conv1_w: format!("{s}.conv1.weight"),
                conv1_b: format!("{s}.conv1.bias"),
                norm2_w: format!("{s}.norm2.weight"),
                norm2_b: format!("{s}.norm2.bias"),
                conv2_w: format!("{s}.conv2.weight"),
                conv2_b: format!("{s}.conv2.bias"),
            });
        } else if tensors.contains_key(&format!("{s}.attn_q.weight")) {
            posnet_layers.push(PosNetLayer::Attention {
                norm_w: format!("{s}.attn_norm.weight"),
                norm_b: format!("{s}.attn_norm.bias"),
                q_w: format!("{s}.attn_q.weight"),
                q_b: format!("{s}.attn_q.bias"),
                k_w: format!("{s}.attn_k.weight"),
                k_b: format!("{s}.attn_k.bias"),
                v_w: format!("{s}.attn_v.weight"),
                v_b: format!("{s}.attn_v.bias"),
                o_w: format!("{s}.attn_output.weight"),
                o_b: format!("{s}.attn_output.bias"),
            });
        } else if tensors.contains_key(&format!("{s}.attn_norm.weight")) {
            posnet_layers.push(PosNetLayer::FinalNorm {
                norm_w: format!("{s}.attn_norm.weight"),
                norm_b: format!("{s}.attn_norm.bias"),
            });
        } else if tensors.contains_key(&format!("{s}.norm.weight")) {
            posnet_layers.push(PosNetLayer::FinalNorm {
                norm_w: format!("{s}.norm.weight"),
                norm_b: format!("{s}.norm.bias"),
            });
        } else {
            return Err(invalid(
                &s,
                "declared wavtokenizer posnet layer has no matching ResNet, Attention, or Norm tensors",
            ));
        }
    }

    let mut convnext_layers = Vec::with_capacity(convnext_count);
    for i in 0..convnext_count {
        let s = format!("convnext.{i}");
        convnext_layers.push(ConvNeXtLayer {
            dw_w: format!("{s}.dw.weight"),
            dw_b: format!("{s}.dw.bias"),
            norm_w: format!("{s}.norm.weight"),
            norm_b: format!("{s}.norm.bias"),
            pw1: LinearWeights {
                weight: format!("{s}.pw1.weight"),
                bias: Some(format!("{s}.pw1.bias")),
            },
            pw2: LinearWeights {
                weight: format!("{s}.pw2.weight"),
                bias: Some(format!("{s}.pw2.bias")),
            },
            gamma: format!("{s}.gamma.weight"),
        });
    }

    WavTokenizerDecoder::new(WavTokenizerDefinition {
        input_vocab,
        embd,
        posnet_embd,
        output_dim,
        context,
        norm_eps,
        group_norm_eps,
        norm_groups,
        embedding: "token_embd.weight".into(),
        conv1d_w: "conv1d.weight".into(),
        conv1d_b: "conv1d.bias".into(),
        posnet_layers,
        tok_norm_w: "token_embd_norm.weight".into(),
        tok_norm_b: "token_embd_norm.bias".into(),
        convnext_layers,
        output_norm_w: "output_norm.weight".into(),
        output_norm_b: "output_norm.bias".into(),
        output: LinearWeights {
            weight: "output.weight".into(),
            bias: tensors
                .contains_key("output.bias")
                .then(|| "output.bias".into()),
        },
        tensors,
    })
}
