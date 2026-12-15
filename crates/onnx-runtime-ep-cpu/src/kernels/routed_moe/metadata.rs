//! Reuse the runtime bank validators without reading payloads or requiring N.
use super::*;
use onnx_runtime_ep_api::ExpertBankMetadata;
use onnx_runtime_ir::Graph;

use onnx_runtime_ir::weight_layout::{ExpertStorageOrder, ExpertTensorLayout};

pub(super) fn discover<S: Semantics>(
    graph: &Graph,
    node: &Node,
    config: &RoutedMoe<S>,
) -> Result<Vec<ExpertBankMetadata>> {
    let mut shapes = Vec::new();
    let mut dtypes = Vec::new();
    for slot in 2..8 {
        let value = node.inputs().get(slot).copied().flatten();
        match value.and_then(|v| graph.values().get(v).map(|m| (v, m))) {
            Some((v, metadata)) => {
                let shape = if let Some(weight) = graph.initializers().get(&v) {
                    weight.dims().to_vec()
                } else {
                    let Some(shape) = metadata
                        .shape()
                        .iter()
                        .map(|d| d.as_static())
                        .collect::<Option<Vec<_>>>()
                    else {
                        return Ok(Vec::new());
                    };
                    shape
                };
                shapes.push(shape);
                dtypes.push(
                    graph
                        .initializers()
                        .get(&v)
                        .map_or(metadata.dtype(), |w| w.dtype()),
                );
            }
            None => {
                shapes.push(Vec::new());
                dtypes.push(DataType::Undefined);
            }
        }
    }
    let slots: Vec<_> = (0..6)
        .map(|i| {
            TensorMetadata::new(
                dtypes[i],
                &shapes[i],
                node.inputs().get(i + 2).copied().flatten().is_some(),
            )
        })
        .collect();
    let logical = |bank: &BankFormat, shape: &[usize]| match bank {
        BankFormat::Affine { .. } => shape.to_vec(),
        BankFormat::Packed(m) => m.shape().to_vec(),
    };
    let first = logical(&config.first, &shapes[0]);
    let down = logical(&config.down, &shapes[3]);
    let ([experts, inter2, _], [down_experts, hidden, _]) = (first.as_slice(), down.as_slice())
    else {
        return Ok(Vec::new());
    };
    if *experts == 0
        || experts != down_experts
        || *hidden == 0
        || *inter2 == 0
        || !inter2.is_multiple_of(2)
    {
        return Ok(Vec::new());
    }
    // Canonical validators establish contiguous initializer geometry and format extent.
    // Unsupported metadata does not reject otherwise legal dynamic execution.
    if banks::validate_metadata(
        S::OP,
        &config.first,
        &slots[..3],
        [*experts, *inter2, *hidden],
    )
    .is_err()
        || banks::validate_metadata(
            S::OP,
            &config.down,
            &slots[3..],
            [*experts, *hidden, inter2 / 2],
        )
        .is_err()
    {
        return Ok(Vec::new());
    }
    let mut facts = Vec::new();
    for (start, encoding, rows) in [(0, &config.first, *inter2), (3, &config.down, *hidden)] {
        for offset in 0..3 {
            let i = start + offset;
            let Some(value) = node.inputs().get(i + 2).copied().flatten() else {
                continue;
            };
            let (rows, columns) = match encoding {
                BankFormat::Affine { .. } => (rows, shapes[i][2]),
                BankFormat::Packed(metadata) => {
                    // Canonical packed metadata validates complete encoded blocks;
                    // opaque bytes are partitioned, not reinterpreted as affine U4.
                    (1, metadata.packed_bytes() / experts)
                }
            };
            facts.push(ExpertBankMetadata {
                value,
                layout: ExpertTensorLayout {
                    version: 1,
                    source_shape: shapes[i].clone(),
                    experts: *experts,
                    rows_per_expert: rows,
                    storage_elements_per_row: columns,
                    order: ExpertStorageOrder::ExpertMajor,
                    quantization: match encoding {
                        BankFormat::Affine { block, .. } => {
                            Some(onnx_runtime_ir::weight_layout::ExpertQuantization {
                                bits: 4,
                                block_size: *block,
                                blocks_per_row: shapes[start + 1][2],
                            })
                        }
                        BankFormat::Packed(_) => None,
                    },
                },
            });
        }
    }
    Ok(facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{
        Dim, NodeId,
        dequantize_packed::{Format, Metadata},
    };

    fn graph_for(shapes: &[Option<(DataType, Vec<usize>)>]) -> (Graph, Node) {
        let mut graph = Graph::new();
        let inputs = shapes
            .iter()
            .map(|slot| {
                slot.as_ref().map(|(dtype, shape)| {
                    graph.create_value(*dtype, shape.iter().copied().map(Dim::Static).collect())
                })
            })
            .collect();
        (graph, Node::new(NodeId(0), "unused", inputs, vec![]))
    }

    #[test]
    fn affine_and_softmax_bank_metadata_preserve_all_operands_without_token_geometry() {
        let mut shapes = vec![None, None];
        for (rows, depth) in [(8, 6usize), (6, 4usize)] {
            shapes.extend([
                Some((DataType::Uint8, vec![3, rows, depth.div_ceil(2)])),
                Some((DataType::Float32, vec![3, rows, depth / 2])),
                Some((DataType::Uint8, vec![3, rows, (depth / 2).div_ceil(2)])),
            ]);
        }
        let (graph, node) = graph_for(&shapes);
        let selected = RoutedMoe {
            k: 1,
            semantics: SelectedLogits {
                alpha: 1.,
                beta: 0.,
                limit: 7.,
            },
            first: BankFormat::Affine { block: 2, zero: 7 },
            down: BankFormat::Affine { block: 2, zero: 7 },
        };
        let facts = discover(&graph, &node, &selected).unwrap();
        assert_eq!(facts.len(), 6);
        for (fact, source) in facts.iter().zip(&shapes[2..]) {
            assert_eq!(&fact.layout.source_shape, &source.as_ref().unwrap().1);
            assert_eq!(fact.layout.experts, 3);
        }
        let softmax = RoutedMoe {
            k: selected.k,
            semantics: SoftmaxFirst,
            first: selected.first,
            down: selected.down,
        };
        assert_eq!(discover(&graph, &node, &softmax).unwrap(), facts);
        // Optional zeros absent: declarations are not invented for missing slots.
        let mut node = node;
        node.set_input(4, None);
        node.set_input(7, None);
        assert_eq!(discover(&graph, &node, &softmax).unwrap().len(), 4);
    }

    fn packed(format: Format, shape: [usize; 3]) -> Metadata {
        let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
        node.attributes.insert(
            "format".into(),
            onnx_runtime_ir::Attribute::String(format.name().into()),
        );
        node.attributes.insert(
            "shape".into(),
            onnx_runtime_ir::Attribute::Ints(shape.map(|n| n as i64).to_vec()),
        );
        Metadata::from_node(&node).unwrap()
    }

    #[test]
    fn flat_packed_metadata_keeps_real_source_shape_and_opaque_format() {
        for &format in Format::ALL {
            let width = format.block().0;
            let first = packed(format, [3, 2 * width, width]);
            let down = packed(format, [3, width, width]);
            let shapes = [
                None,
                None,
                Some((DataType::Uint8, vec![first.packed_bytes()])),
                None,
                None,
                Some((DataType::Uint8, vec![down.packed_bytes()])),
                None,
                None,
            ];
            let (graph, node) = graph_for(&shapes);
            let config = RoutedMoe {
                k: 1,
                semantics: SelectedLogits {
                    alpha: 1.,
                    beta: 0.,
                    limit: 7.,
                },
                first: BankFormat::Packed(first),
                down: BankFormat::Packed(down),
            };
            let facts = discover(&graph, &node, &config).unwrap();
            assert_eq!(facts.len(), 2, "{}", format.name());
            for fact in &facts {
                assert_eq!(fact.layout.source_shape.len(), 1);
                assert_eq!(fact.layout.quantization, None);
                assert_eq!(
                    fact.layout.experts * fact.layout.storage_elements_per_row,
                    fact.layout.source_shape[0]
                );
            }
            let mut malformed = node;
            malformed.set_input(3, malformed.inputs()[2]);
            assert!(discover(&graph, &malformed, &config).unwrap().is_empty());
        }
    }
}
