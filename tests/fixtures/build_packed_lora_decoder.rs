// Test-only packed projection preserving the ordinary fixture's exact dense
// baseline and saved PEFT factors; dimensions come from that authored source.
use anyhow::Context;
use onnx_runtime_loader::proto::onnx;
use prost::Message;
use std::path::Path;
mod ordinary {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_automatic_lora_decoder.rs"
    ));
}
pub use ordinary::FixtureTokens;
pub fn build(root: &Path, source: &Path, bits: usize) -> anyhow::Result<FixtureTokens> {
    anyhow::ensure!(
        matches!(bits, 2 | 4 | 8),
        "fixture requires one actually executable packed width"
    );
    let tokens = ordinary::build(root, source)?;
    let path = root.join("model.onnx");
    let mut model = onnx::ModelProto::decode(std::fs::read(&path)?.as_slice())?;
    let graph = model
        .graph
        .as_mut()
        .context("authored fixture requires a graph")?;
    let source_name = "exported.opaque.matrix";
    let weight = graph
        .initializer
        .iter_mut()
        .find(|t| t.name == source_name)
        .context("authored projection source missing")?;
    anyhow::ensure!(
        weight.dims.len() == 2 && weight.dims.iter().all(|&v| v > 0),
        "authored projection must declare its ordinary [K,N] dimensions"
    );
    let k = usize::try_from(weight.dims[0])?;
    let n = usize::try_from(weight.dims[1])?;
    let block = 16;
    let blocks = k.div_ceil(block);
    let blob = block * bits / 8;
    let midpoint = 1usize << (bits - 1);
    let mut packed = vec![0u8; n * blocks * blob];
    anyhow::ensure!(
        weight.float_data.len() == k * n,
        "authored fixture requires inline scalar coefficients"
    );
    for column in 0..n {
        for group in 0..blocks {
            for lane in 0..block {
                let row = group * block + lane;
                let coefficient = if row < k {
                    weight.float_data[row * n + column]
                } else {
                    0.
                };
                anyhow::ensure!(
                    coefficient == 0. || coefficient == 1.,
                    "authored fixture must retain its exact binary identity projection"
                );
                let q = midpoint + coefficient as usize;
                packed[(column * blocks + group) * blob + lane * bits / 8] |=
                    (q << (lane * bits % 8)) as u8;
            }
        }
    }
    weight.dims = vec![n as i64, blocks as i64, blob as i64];
    weight.data_type = onnx::tensor_proto::DataType::Uint8 as i32;
    weight.float_data.clear();
    weight.raw_data = packed;
    let axes = weight
        .metadata_props
        .iter_mut()
        .find(|p| p.key == "fixture.storage_axes")
        .context("authored source axes absent")?;
    axes.value = "out_in".into();
    let scale_name = "packed.source.scales";
    graph.initializer.push(onnx::TensorProto {
        name: scale_name.into(),
        dims: vec![(n * blocks) as i64],
        data_type: onnx::tensor_proto::DataType::Float as i32,
        float_data: vec![1.; n * blocks],
        ..Default::default()
    });
    let sites = graph
        .node
        .iter_mut()
        .filter(|node| {
            node.op_type == "MatMul" && node.input.get(1).is_some_and(|s| s == source_name)
        })
        .collect::<Vec<_>>();
    anyhow::ensure!(
        sites.len() == 1,
        "authored fixture must have one selected projection"
    );
    for node in sites {
        node.op_type = "MatMulNBits".into();
        node.domain = "com.microsoft".into();
        node.input.push(scale_name.into());
        node.attribute = [("K", k), ("N", n), ("bits", bits), ("block_size", block)]
            .into_iter()
            .map(|(name, value)| onnx::AttributeProto {
                name: name.into(),
                r#type: onnx::attribute_proto::AttributeType::Int as i32,
                i: Some(value as i64),
                ..Default::default()
            })
            .collect();
    }
    if let Some(import) = model
        .opset_import
        .iter()
        .find(|v| v.domain == "com.microsoft")
    {
        anyhow::ensure!(
            import.version == 1,
            "fixture's existing Microsoft operators must use their declared v1 contract"
        );
    } else {
        model.opset_import.push(onnx::OperatorSetIdProto {
            domain: "com.microsoft".into(),
            version: 1,
        });
    }
    std::fs::write(path, model.encode_to_vec())?;
    Ok(tokens)
}

/// Produce a valid square identity coefficient source while retaining saved
/// factor dimensions. The property deliberately remains independently editable
/// so square dimensions cannot stand in for an orientation contract.
#[allow(dead_code)] // Shared fixture: only the square-axis acceptance target needs this variant.
pub fn square(root: &Path, axes: &str) -> anyhow::Result<()> {
    let path = root.join("model.onnx");
    let mut model = onnx::ModelProto::decode(std::fs::read(&path)?.as_slice())?;
    let graph = model.graph.as_mut().context("fixture graph missing")?;
    let projection = graph
        .node
        .iter_mut()
        .find(|n| {
            n.op_type == "MatMulNBits"
                && n.input
                    .get(1)
                    .is_some_and(|s| s == "exported.opaque.matrix")
        })
        .context("packed fixture projection missing")?;
    let attribute = |name: &str| {
        projection
            .attribute
            .iter()
            .find(|a| a.name == name)
            .and_then(|a| a.i)
            .context("fixture quantization attribute missing")
    };
    let width = usize::try_from(attribute("N")?)?;
    let bits = usize::try_from(attribute("bits")?)?;
    let block = usize::try_from(attribute("block_size")?)?;
    projection
        .attribute
        .iter_mut()
        .find(|a| a.name == "K")
        .unwrap()
        .i = Some(width as i64);
    let activation = graph
        .node
        .iter_mut()
        .find(|node| node.output.iter().any(|v| v == "discovery.activation"))
        .context("authored activation missing")?;
    activation.op_type = "Identity".into();
    activation.input = vec!["discovery.base_logits".into()];
    activation.attribute.clear();
    let blocks = width.div_ceil(block);
    let blob = block * bits / 8;
    let midpoint = 1usize << (bits - 1);
    let mut packed = vec![0u8; width * blocks * blob];
    for n in 0..width {
        for group in 0..blocks {
            for lane in 0..block {
                let k = group * block + lane;
                let q = midpoint + usize::from(k == n);
                packed[(n * blocks + group) * blob + lane * bits / 8] |=
                    (q << (lane * bits % 8)) as u8;
            }
        }
    }
    let weight = graph
        .initializer
        .iter_mut()
        .find(|t| t.name == "exported.opaque.matrix")
        .unwrap();
    weight.dims = vec![width as i64, blocks as i64, blob as i64];
    weight.raw_data = packed;
    weight
        .metadata_props
        .iter_mut()
        .find(|p| p.key == "fixture.storage_axes")
        .unwrap()
        .value = axes.into();
    let scales = graph
        .initializer
        .iter_mut()
        .find(|t| t.name == "packed.source.scales")
        .unwrap();
    scales.dims = vec![(width * blocks) as i64];
    scales.float_data = vec![1.; width * blocks];
    std::fs::write(path, model.encode_to_vec())?;
    for alias in ["red", "blue"] {
        let path = root.join(format!("adapters/{alias}/adapter_model.safetensors"));
        let data = std::fs::read(&path)?;
        let size = usize::try_from(u64::from_le_bytes(data[..8].try_into()?))?;
        let mut header: serde_json::Value = serde_json::from_slice(&data[8..8 + size])?;
        let a = header
            .as_object()
            .unwrap()
            .keys()
            .find(|k| k.ends_with(".lora_A.weight"))
            .unwrap()
            .clone();
        let b = header
            .as_object()
            .unwrap()
            .keys()
            .find(|k| k.ends_with(".lora_B.weight"))
            .unwrap()
            .clone();
        let b_offset = usize::try_from(header[b.as_str()]["data_offsets"][0].as_u64().unwrap())?;
        let b_data = &data[8 + size + b_offset..8 + size + b_offset + width * 4];
        header[a.as_str()]["shape"] = serde_json::json!([1, width]);
        header[a.as_str()]["data_offsets"] = serde_json::json!([0, width * 4]);
        header[b.as_str()]["data_offsets"] = serde_json::json!([width * 4, width * 8]);
        let mut json = serde_json::to_vec(&header)?;
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut output = (json.len() as u64).to_le_bytes().to_vec();
        output.extend(json);
        for i in 0..width {
            output.extend_from_slice(&(if i == 0 { 1_f32 } else { 0. }).to_le_bytes());
        }
        output.extend_from_slice(b_data);
        std::fs::write(path, output)?;
    }
    Ok(())
}
