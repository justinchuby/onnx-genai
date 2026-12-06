//! Construct a graph from complete GGUF header prefixes and declared full file lengths.
//! This does not load weight payloads or execute the model.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufMemberHeader, gguf_group_index};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let cpu_plan = args.first().is_some_and(|arg| arg == "--cpu-plan");
    if cpu_plan {
        args.remove(0);
    }
    if args.is_empty() || !args.len().is_multiple_of(2) || args.len() / 2 > 64 {
        return Err("usage: inspect_gguf_headers [--cpu-plan] HEADER_PREFIX FULL_FILE_LENGTH [HEADER_PREFIX FULL_FILE_LENGTH ...]; supply one complete header per source member (at most64)".into());
    }
    let mut headers = Vec::new();
    let mut total = 0u64;
    for pair in args.chunks_exact(2) {
        let length: u64 = pair[1]
            .parse()
            .map_err(|e| format!("full source length {:?} for {:?}: {e}", pair[1], pair[0]))?;
        let size = std::fs::metadata(&pair[0])
            .map_err(|e| format!("inspect header prefix {:?}: {e}", pair[0]))?
            .len();
        if size > length {
            return Err(format!("header prefix {:?} has {size} bytes, exceeding declared full source length {length}; supply the actual full source length", pair[0]).into());
        }
        total = total
            .checked_add(size)
            .ok_or("header prefix total length overflow")?;
        if size > 16 * 1024 * 1024 || total > 64 * 1024 * 1024 {
            return Err(format!("header prefix {:?} exceeds16MiB per member or64MiB total; supply bounded complete headers",pair[0]).into());
        }
        headers.push((
            std::fs::read(&pair[0])
                .map_err(|e| format!("read header prefix {:?}: {e}", pair[0]))?,
            length,
        ));
    }
    let members = headers
        .iter()
        .map(|(bytes, length)| GgufMemberHeader {
            prefix: bytes,
            file_len: *length,
        })
        .collect();
    let group = gguf_group_index(members).map_err(|source| {
        onnx_runtime_loader::LoaderError::OpenedSourceValidation {
            label: format!(
                "GGUF header prefixes [{}]",
                args.chunks_exact(2)
                    .enumerate()
                    .map(|(ordinal, pair)| format!(
                        "member {ordinal}: prefix {:?}, declared full source length {:?}",
                        pair[0], pair[1]
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            source: Box::new(source),
        }
    })?;
    let mut model = gguf::inspect_headers(
        &group.index,
        BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: DataType::Float32,
            max_layers: 512,
            max_tensors: 100_000,
            max_nodes: 100_000,
            max_inline_bytes: 16 * 1024 * 1024,
        },
        None,
    )?;
    let unvalidated = model.unvalidated_source_values().iter().map(|requirement| serde_json::json!({"original_key":requirement.original_key,"elements":requirement.elements,"predicate":"plain_F32_finite_positive","validated":false})).collect::<Vec<_>>();
    if cpu_plan {
        // Unresolved original weights remain declarations: no initializer resolver,
        // payload mapping, session compilation, or model execution is involved.
        let mut passes = Vec::new();
        for pass in onnx_runtime_ep_cpu::optimizer::cpu_optimization_passes() {
            let name = pass.name().to_owned();
            pass.run(model.graph_mut(), &Default::default())
                .map_err(|errors| format!("header-only CPU rewrite pass {name:?} failed: {errors:?}; inspect the declared graph and pass diagnostics"))?;
            passes.push(name);
        }
        let mut operators = std::collections::BTreeMap::<String, usize>::new();
        let mut packed = Vec::new();
        for (_, node) in model.graph().nodes.iter() {
            *operators
                .entry(format!("{}::{}", node.domain, node.op_type))
                .or_default() += 1;
            if matches!(
                node.op_type.as_str(),
                "DequantizePacked"
                    | "DequantizePackedGather"
                    | "PackedGroupedMatMul"
                    | "BlockQuantizedMatMul"
                    | "SoftmaxFirstRoutedMoE"
            ) {
                let describe = |id: onnx_runtime_ir::ValueId| {
                    let value = model.graph().value(id);
                    serde_json::json!({"name":value.name,"dtype":format!("{:?}",value.dtype),"shape":format!("{:?}",value.tensor_shape()),"initializer":model.graph().initializers.contains_key(&id)})
                };
                // Scalar/list metadata only; never serialize tensor attributes or
                // initializer payloads in this bounded header diagnostic.
                let attributes = node
                    .attributes
                    .iter()
                    .filter_map(|(name, value)| {
                        use onnx_runtime_ir::Attribute;
                        let value = match value {
                            Attribute::Int(v) => serde_json::json!(v),
                            Attribute::Ints(v) => serde_json::json!(v),
                            Attribute::Float(v) => serde_json::json!(v),
                            Attribute::Floats(v) => serde_json::json!(v),
                            Attribute::String(v) => serde_json::json!(String::from_utf8_lossy(v)),
                            _ => return None,
                        };
                        Some((name.clone(), value))
                    })
                    .collect::<std::collections::BTreeMap<_, _>>();
                packed.push(serde_json::json!({"domain":node.domain,"op":node.op_type,"attributes":attributes,"inputs":node.inputs.iter().map(|id|id.map(&describe)).collect::<Vec<_>>(),"outputs":node.outputs.iter().map(|id|id.map(&describe)).collect::<Vec<_>>()}));
            }
        }
        println!(
            "{}",
            serde_json::json!({"scope":"header_only_cpu_graph_rewrite","unvalidated_source_values":unvalidated,"source_values_validated":false,"original_weight_payload_access":false,"compiled":false,"executed":false,"members":headers.len(),"source_tensors":group.index.tensors.len(),"graph_nodes":model.graph().nodes.iter().count(),"input_vocab":model.input_vocab(),"output_vocab":model.output_vocab(),"passes":passes,"operators":operators,"packed_operators":packed})
        );
        return Ok(());
    }
    println!(
        "{}",
        serde_json::json!({"scope":"header_only_graph_construction","unvalidated_source_values":unvalidated,"source_values_validated":false,"members":headers.len(),"source_tensors":group.index.tensors.len(),"graph_nodes":model.graph().nodes.iter().count(),"input_vocab":model.input_vocab(),"output_vocab":model.output_vocab()})
    );
    Ok(())
}
