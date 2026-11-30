// Test-only source representations for the explicit ordinary LoRA fixture.
use super::fixture::{FixtureTokens, build};
use anyhow::Context;
use onnx_runtime_loader::proto::onnx;
use prost::Message;
use serde_json::json;
use std::path::Path;

pub fn build_with_block_aligned_factor_input(
    root: &Path,
    source: &Path,
) -> anyhow::Result<FixtureTokens> {
    let tokens = build(root, source)?;
    let mut model = onnx::ModelProto::decode(std::fs::read(root.join("model.onnx"))?.as_slice())?;
    let graph = model.graph.as_mut().context("fixture graph")?;
    let weight = graph
        .initializer
        .iter_mut()
        .find(|weight| weight.name == "exported.opaque.matrix")
        .context("explicit fixture projection")?;
    let previous = usize::try_from(weight.dims[0])?;
    let width = usize::try_from(weight.dims[1])?;
    let padded = previous.next_multiple_of(32);
    let extra = padded - previous;
    weight.dims[0] = i64::try_from(padded)?;
    assert!(weight.raw_data.is_empty());
    assert_eq!(weight.float_data.len(), previous * width);
    weight.float_data.resize(padded * width, 0.);
    let concat = graph
        .node
        .iter_mut()
        .find(|node| {
            node.output
                .iter()
                .any(|name| name == "discovery.activation")
        })
        .context("explicit fixture activation concat")?;
    assert_eq!(concat.op_type, "Concat");
    concat
        .input
        .extend(std::iter::repeat_n("discovery.zeros".to_owned(), extra));
    std::fs::write(root.join("model.onnx"), model.encode_to_vec())?;
    for alias in ["red", "blue"] {
        let path = root.join(format!("adapters/{alias}/adapter_model.safetensors"));
        let bytes = std::fs::read(&path)?;
        let views = onnx_runtime_loader::safetensors_views(&bytes)?;
        let prefix = "base_model.model.literal.projection";
        let a = views
            .get(&format!("{prefix}.lora_A.weight"))
            .context("saved A")?;
        let b = views
            .get(&format!("{prefix}.lora_B.weight"))
            .context("saved B")?;
        assert_eq!(a.shape, [1, previous]);
        assert_eq!(b.shape, [width, 1]);
        let mut header = serde_json::to_vec(
            &json!({format!("{prefix}.lora_A.weight"):{"dtype":"F32","shape":[1,padded],"data_offsets":[0,padded*4]},format!("{prefix}.lora_B.weight"):{"dtype":"F32","shape":[width,1],"data_offsets":[padded*4,(padded+width)*4]}}),
        )?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header);
        let payload = out.len();
        out.extend_from_slice(a.data);
        out.resize(payload + padded * 4, 0);
        out.extend_from_slice(b.data);
        std::fs::write(path, out)?;
    }
    Ok(tokens)
}

pub fn convert_to_gguf(root: &Path, packed_a: bool) -> anyhow::Result<()> {
    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    let path = root.join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    for alias in ["red", "blue"] {
        let source = root.join(format!("adapters/{alias}/adapter_model.safetensors"));
        let bytes = std::fs::read(&source)?;
        let views = onnx_runtime_loader::safetensors_views(&bytes)?;
        let a = views
            .get("base_model.model.literal.projection.lora_A.weight")
            .context("actual saved fixture A")?;
        let b = views
            .get("base_model.model.literal.projection.lora_B.weight")
            .context("actual saved fixture B")?;
        let a_payload = if packed_a {
            assert!(a.data.len().is_multiple_of(32 * 4));
            let mut packed = Vec::new();
            for block in a.data.chunks_exact(32 * 4) {
                packed.extend_from_slice(&half::f16::from_f32(1.).to_le_bytes());
                let value = |i: usize| {
                    let value = f32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
                    assert!(value == 0. || value == 1.);
                    value as u8 + 8
                };
                for i in 0..16 {
                    packed.push(value(i) | (value(i + 16) << 4));
                }
            }
            packed
        } else {
            a.data.to_vec()
        };
        let b_offset = a_payload.len().next_multiple_of(32);
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&(if packed_a { 4u64 } else { 3 }).to_le_bytes());
        for (key, value) in [("general.type", "adapter"), ("adapter.type", "lora")] {
            string(&mut out, key);
            out.extend_from_slice(&8u32.to_le_bytes());
            string(&mut out, value);
        }
        string(&mut out, "adapter.lora.alpha");
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&1f32.to_le_bytes());
        if packed_a {
            string(&mut out, "general.quantization_version");
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&2u32.to_le_bytes());
        }
        for (name, factor, offset, kind) in [
            (
                "literal.projection.weight.lora_a",
                a,
                0,
                if packed_a { 2u32 } else { 0 },
            ),
            ("literal.projection.weight.lora_b", b, b_offset, 0u32),
        ] {
            string(&mut out, name);
            out.extend_from_slice(&2u32.to_le_bytes());
            for dimension in factor.shape.iter().rev() {
                out.extend_from_slice(&(*dimension as u64).to_le_bytes());
            }
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(32), 0);
        let payload = out.len();
        out.extend_from_slice(&a_payload);
        out.resize(payload + b_offset, 0);
        out.extend_from_slice(b.data);
        let relative = format!("adapters/{alias}/adapter.gguf");
        std::fs::write(root.join(&relative), out)?;
        doc["adapters"]["artifacts"][alias]["weights"] = serde_yaml::to_value(
            json!([{"format":"gguf","location":relative,"loader_capability":"onnx-genai.adapters.gguf@1","scale_encoding":"alpha_over_rank"}]),
        )?;
        // No undeclared source may rescue the new GGUF-only metadata path.
        std::fs::remove_file(source)?;
        std::fs::remove_file(root.join(format!("adapters/{alias}/adapter_config.json")))?;
    }
    std::fs::write(path, serde_yaml::to_string(&doc)?)?;
    Ok(())
}
