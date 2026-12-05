//! Construct a graph from complete GGUF header prefixes and declared full file lengths.
//! This does not load weight payloads or execute the model.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufMemberHeader, gguf_group_index};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() || !args.len().is_multiple_of(2) || args.len() / 2 > 64 {
        return Err("usage: inspect_gguf_headers HEADER_PREFIX FULL_FILE_LENGTH [HEADER_PREFIX FULL_FILE_LENGTH ...]; supply one complete header per source member (at most64)".into());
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
    let model = gguf::build(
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
    )?;
    println!(
        "{}",
        serde_json::json!({"scope":"header_only_graph_construction","members":headers.len(),"source_tensors":group.index.tensors.len(),"graph_nodes":model.graph.nodes.iter().count(),"input_vocab":model.input_vocab,"output_vocab":model.output_vocab})
    );
    Ok(())
}
