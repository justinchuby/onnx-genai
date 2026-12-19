#![cfg(target_os = "linux")]

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition,
    PluginPartitionArtifact,
};
use nxrt_ir::{DataType, DeviceType, Graph, Node, NodeId, static_shape};
use nxrt_session::{DevicePreference, InferenceSession, SessionBuilder, SessionError, Tensor};
use prost::Message;

#[path = "support/trusted_amdgpu_rotary.rs"]
mod rotary;

fn matmul_graph(dtype: DataType, opset: u64) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), opset);
    let a = graph.create_named_value("a", dtype, static_shape([2, 2]));
    let b = graph.create_named_value("b", dtype, static_shape([2, 2]));
    let y = graph.create_named_value("y", dtype, static_shape([2, 2]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

fn builder(index: u32, dtype: DataType, opset: u64) -> SessionBuilder {
    InferenceSession::builder()
        .model_graph(matmul_graph(dtype, opset), Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index,
        })
}

fn build(index: u32, dtype: DataType, opset: u64) -> Result<InferenceSession, Box<SessionError>> {
    builder(index, dtype, opset)
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()
        .map_err(Box::new)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn discovered_rocm_plugin_executes_matmul_with_resident_reuse()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = build(0, DataType::Float32, 29)?;
    assert!(session.execution_provider_fallback_report().is_none());
    let a = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?;
    let host = session.run(&[("a", &a), ("b", &b)])?;
    assert_eq!(host[0].to_vec_f32(), [19., 22., 43., 50.]);

    let nodes = session.graph().nodes();
    assert_eq!(nodes.len(), 1);
    let node = nodes.values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    let kernel = artifact.kernel();
    assert_eq!(kernel.registered_device_ordinal(), Some(0));
    let resident = kernel.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let readback = kernel.prepare_device_invocation(&[PluginOutputDisposition::Host])?;
    let product = resident.run(
        vec![
            PluginDeviceInput::Host(a.as_bytes()),
            PluginDeviceInput::Host(b.as_bytes()),
        ],
        None,
    )?;
    let [PluginDeviceOutput::Resident(product)] = product.as_slice() else {
        panic!("AMD GPU plugin must produce a resident product");
    };
    let twice = readback.run(
        vec![
            PluginDeviceInput::Resident(product),
            PluginDeviceInput::Host(b.as_bytes()),
        ],
        None,
    )?;
    let [PluginDeviceOutput::Host(twice)] = twice.as_slice() else {
        panic!("expected explicit readback of the second product");
    };
    assert_eq!(
        twice.as_slice(),
        [249_f32, 290., 565., 658.].map(f32::to_ne_bytes).concat()
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn rocm_plugin_rejects_bad_ordinal_and_unclaimed_matmul() {
    let invalid = build(u32::MAX, DataType::Float32, 29)
        .err()
        .expect("invalid GPU ordinal");
    assert!(format!("{invalid:#}").contains("ordinal"), "{invalid:#}");
    assert!(
        build(0, DataType::Int32, 29).is_err(),
        "strict ROCm must never fall back to CPU MatMul"
    );
    assert!(
        build(0, DataType::Float32, 28).is_err(),
        "strict ROCm must reject pre-29 graphs"
    );
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn standard_opset_conversion_routes_legacy_matmul_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = builder(0, DataType::Float32, 13)
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import(""), Some(29));
    assert!(session.execution_provider_fallback_report().is_none());
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let a = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?;
    assert_eq!(
        session.run(&[("a", &a), ("b", &b)])?[0].to_vec_f32(),
        [19., 22., 43., 50.]
    );
    assert!(matches!(
        builder(0, DataType::Int32, 13)
            .option("opset_conversion", "strict")
            .build(),
        Err(SessionError::OpsetConversion { diagnostics }) if diagnostics.contains("unsupported after conversion")
    ));
    Ok(())
}

const Q8_ROWS: usize = 3;
const Q8_WIDTH: usize = 13;
const Q8_DEPTH: usize = 64;

fn append_q5_codes(packed: &mut Vec<u8>, code: impl Fn(usize) -> i8) {
    let mut high = 0u32;
    let mut low = [0u8; 16];
    for lane in 0..32 {
        let code = (code(lane) + 16) as u8;
        high |= u32::from(code >> 4) << lane;
        low[lane % 16] |= (code & 15) << (4 * (lane / 16));
    }
    packed.extend(high.to_le_bytes());
    packed.extend(low);
}

fn packed_projection_model(
    format: nxrt_ir::dequantize_packed::Format,
    [rows, width, depth]: [usize; 3],
    tamper: bool,
    packed_bytes: usize,
    initializer: Option<&[u8]>,
) -> Vec<u8> {
    use nxrt_ir::gguf_functions;
    use nxrt_ir::onnx::{
        GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto,
        TypeProto, ValueInfoProto, tensor_shape_proto, type_proto,
    };

    let value = |name: &str, dtype: DataType, shape: &[usize]| ValueInfoProto {
        name: name.into(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: dtype.to_onnx(),
                shape: Some(TensorShapeProto {
                    dim: shape
                        .iter()
                        .map(|&axis| tensor_shape_proto::Dimension {
                            value: Some(tensor_shape_proto::dimension::Value::DimValue(
                                axis as i64,
                            )),
                            ..Default::default()
                        })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut function = gguf_functions::packed_mul_mat(format, width as i64, depth as i64)
        .expect("canonical packed function");
    if tamper {
        // Keep the same math and shapes but change the executable body.
        function.node.last_mut().unwrap().output[0] = "product".into();
        function.node.push(NodeProto {
            op_type: "Identity".into(),
            input: vec!["product".into()],
            output: vec!["Y".into()],
            ..Default::default()
        });
    }
    let call = NodeProto {
        domain: function.domain.clone(),
        op_type: function.name.clone(),
        overload: function.overload.clone(),
        input: vec!["x".into(), "packed_weight".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let mut inputs = vec![value("x", DataType::Float32, &[rows, depth])];
    let mut initializers = Vec::new();
    if let Some(bytes) = initializer {
        initializers.push(TensorProto {
            dims: vec![packed_bytes as i64],
            data_type: DataType::Uint8.to_onnx(),
            raw_data: bytes.to_vec(),
            name: "packed_weight".into(),
            ..Default::default()
        });
    } else {
        inputs.push(value("packed_weight", DataType::Uint8, &[packed_bytes]));
    }
    ModelProto {
        ir_version: 12,
        opset_import: vec![
            OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            },
            OperatorSetIdProto {
                domain: gguf_functions::DOMAIN.into(),
                version: gguf_functions::VERSION,
            },
        ],
        graph: Some(GraphProto {
            name: "packed_projection".into(),
            input: inputs,
            initializer: initializers,
            output: vec![value("y", DataType::Float32, &[rows, width])],
            node: vec![call],
            ..Default::default()
        }),
        functions: vec![function],
        ..Default::default()
    }
    .encode_to_vec()
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q8_projection_reuses_packed_device_weights() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::dequantize_packed::Format;

    let (block_width, block_bytes) = Format::Q8_0.block();
    let blocks = Q8_DEPTH / block_width;
    let packed_bytes = Q8_WIDTH * blocks * block_bytes;
    let build = |tamper, bytes, initializer: Option<&[u8]>| {
        InferenceSession::builder()
            .model_bytes(packed_projection_model(
                Format::Q8_0,
                [Q8_ROWS, Q8_WIDTH, Q8_DEPTH],
                tamper,
                bytes,
                initializer,
            ))
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    let session = build(false, packed_bytes, None)?;
    assert!(session.execution_provider_fallback_report().is_none());
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    assert_eq!(artifact.shape_graph().opset_import(""), Some(29));
    let source = artifact.shape_graph().nodes().values().next().unwrap();
    assert_eq!(source.domain(), nxrt_ir::gguf_functions::DOMAIN);
    assert_eq!(source.op_type, nxrt_ir::gguf_functions::PACKED_MUL_MAT);
    let kernel = artifact.kernel();
    assert_eq!(kernel.registered_device_ordinal(), Some(0));
    let invoke = kernel.prepare_device_invocation(&[PluginOutputDisposition::Host])?;

    let qcode = |col, block, lane| ((col + 3 * block + lane) % 17) as i8 - 8;
    let mut packed = Vec::with_capacity(packed_bytes);
    for column in 0..Q8_WIDTH {
        for block in 0..blocks {
            let scale = if block == 0 { 0x3800_u16 } else { 0xbc00_u16 };
            packed.extend(scale.to_le_bytes());
            packed.extend((0..block_width).map(|lane| qcode(column, block, lane) as u8));
        }
    }
    assert!(
        invoke
            .upload_input(1, &packed[..packed.len() - 1], None)
            .is_err()
    );
    let weights = invoke.upload_input(1, &packed, None)?;
    let constant = build(false, packed_bytes, Some(&packed))?;
    assert!(constant.execution_provider_fallback_report().is_none());
    assert_eq!(constant.inputs().len(), 1);
    let node = constant.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    assert_eq!(node.inputs().len(), 1);
    let constant_kernel = node
        .runtime_artifact::<PluginPartitionArtifact>()
        .unwrap()
        .kernel();
    assert_eq!(constant_kernel.registered_device_ordinal(), Some(0));
    let constant_invoke =
        constant_kernel.prepare_device_invocation(&[PluginOutputDisposition::Host])?;
    assert!(constant_invoke.upload_input(1, &packed, None).is_err());

    for shift in [0, 2] {
        let activation: Vec<f32> = (0..Q8_ROWS * Q8_DEPTH)
            .map(|i| ((i + shift) % 9) as f32 - 4.)
            .collect();
        let mut expected = Vec::with_capacity(Q8_ROWS * Q8_WIDTH);
        for row in activation.chunks_exact(Q8_DEPTH) {
            for col in 0..Q8_WIDTH {
                let value: f32 = row
                    .iter()
                    .enumerate()
                    .map(|(i, x)| {
                        let block = i / block_width;
                        let scale = if block == 0 { 0.5 } else { -1. };
                        x * scale * f32::from(qcode(col, block, i % block_width))
                    })
                    .sum();
                expected.extend(value.to_ne_bytes());
            }
        }
        let activation = Tensor::from_f32(&[Q8_ROWS, Q8_DEPTH], &activation)?;
        let outputs = invoke.run(
            vec![
                PluginDeviceInput::Host(activation.as_bytes()),
                PluginDeviceInput::Resident(&weights),
            ],
            None,
        )?;
        let [PluginDeviceOutput::Host(actual)] = outputs.as_slice() else {
            panic!("expected exactly one explicit FP32 readback");
        };
        assert_eq!(*actual, expected);
        let owned =
            constant_invoke.run(vec![PluginDeviceInput::Host(activation.as_bytes())], None)?;
        assert!(
            matches!(owned.as_slice(), [PluginDeviceOutput::Host(actual)] if *actual == expected)
        );
    }
    assert!(
        build(true, packed_bytes, None).is_err(),
        "noncanonical function must not be claimed"
    );
    assert!(
        build(false, packed_bytes - 1, None).is_err(),
        "truncated packed weights must be rejected"
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_rejects_bad_k_quant_projection_and_unimplemented_embeddings()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        OrtGraphView, PluginLibrary, amdgpu_plugin::discover_amdgpu_plugin_library,
    };
    use nxrt_ir::{
        GraphView, GraphViewCache, WeightRef, dequantize_packed::Format, gguf_functions,
        graph_rewrite::InitializerResolver, onnx::*,
    };

    struct Weights<'a>(&'a nxrt_loader::WeightStore);
    impl InitializerResolver for Weights<'_> {
        fn bytes<'a>(&'a self, weight: &'a WeightRef) -> Option<&'a [u8]> {
            self.0.bytes(weight)
        }
    }

    let path = discover_amdgpu_plugin_library()?;
    // SAFETY: Load the trusted bundled AMD plugin. This library handle is used
    // only for function candidacy and capability queries, never compilation.
    let library = unsafe { PluginLibrary::open(&path)?.with_device_execution() }
        .with_empty_device_enumeration();
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let claim_count = |model: &[u8], expected_tag| -> Result<usize, Box<dyn std::error::Error>> {
        let (graph, store) = nxrt_loader::load_model_ir_bytes_with_weights(model, ".", &limits)?;
        assert_eq!(graph.nodes().len(), 1);
        let node = graph.nodes().values().next().unwrap();
        assert_eq!(
            node.verified_function_specialization().map(|tag| tag.get()),
            expected_tag
        );
        let cache = GraphViewCache::build(&graph)?;
        let view = GraphView::new(&graph, &cache);
        Ok(OrtGraphView::new(&view)
            .query_plugin_capabilities(&library, None, Some(&Weights(&store)))?
            .len())
    };
    // SAFETY: The library stays live and each call supplies a readable
    // serialized FunctionProto for the duration of the callback.
    let retain = unsafe { library.retain_model_function() }.expect("AMD function candidacy hook");
    let retained = |model: &[u8]| -> Result<u8, prost::DecodeError> {
        let function = ModelProto::decode(model)?
            .functions
            .remove(0)
            .encode_to_vec();
        Ok(unsafe { retain(function.as_ptr(), function.len(), 1) })
    };

    let strict = |model| {
        InferenceSession::builder()
            .model_bytes(model)
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    let cpu = |model| {
        InferenceSession::builder()
            .model_bytes(model)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    for format in [Format::Q4K, Format::Q6K] {
        let (_, block_bytes) = format.block();
        let packed = vec![0; 7 * block_bytes];
        let shape = [1, 7, 256];
        let valid = packed_projection_model(format, shape, false, packed.len(), Some(&packed));
        let matmul_tag = gguf_functions::PACKED_MUL_MAT_TAG;
        assert_eq!(retained(&valid)?, matmul_tag, "{format:?}");
        assert_eq!(claim_count(&valid, Some(matmul_tag))?, 1, "{format:?}");
        assert!(
            strict(valid.clone())?
                .execution_provider_fallback_report()
                .is_none()
        );
        let tampered = packed_projection_model(format, shape, true, packed.len(), Some(&packed));
        let activation = Tensor::from_f32(&[1, 256], &[1.; 256])?;
        assert_eq!(
            cpu(tampered.clone())?.run(&[("x", &activation)])?[0].to_vec_f32(),
            vec![0.; 7]
        );
        assert_eq!(
            retained(&tampered)?,
            0,
            "{format:?} retained a noncanonical body"
        );
        assert_eq!(
            claim_count(&tampered, None)?,
            0,
            "{format:?} claimed a noncanonical body"
        );
        assert!(strict(tampered).is_err());

        let shorter = packed.len() - 1;
        let truncated =
            packed_projection_model(format, shape, false, shorter, Some(&packed[..shorter]));
        assert_eq!(
            retained(&truncated)?,
            matmul_tag,
            "the body is still canonical"
        );
        assert_eq!(
            claim_count(&truncated, Some(matmul_tag))?,
            0,
            "{format:?} claimed a short packed extent"
        );
        let error = nxrt_loader::load_model_bytes(&truncated, &limits).unwrap_err();
        let reason = format!(
            "packed input x has {shorter} bytes; expected exactly {} for {}",
            packed.len(),
            format.name()
        );
        assert!(error.to_string().contains(&reason), "{error}");
        assert!(strict(truncated).is_err());

        let function = gguf_functions::PackedGetRows {
            format,
            shape: vec![7, 256],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        }
        .function()
        .unwrap();
        let mut model = ModelProto::decode(valid.as_slice())?;
        let graph = model.graph.as_mut().unwrap();
        graph.input[0] = ValueInfoProto {
            name: "ids".into(),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: DataType::Int64.to_onnx(),
                    shape: Some(TensorShapeProto {
                        dim: vec![tensor_shape_proto::Dimension {
                            value: Some(tensor_shape_proto::dimension::Value::DimValue(1)),
                            ..Default::default()
                        }],
                    }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        };
        let Some(type_proto::Value::TensorType(output)) =
            graph.output[0].r#type.as_mut().unwrap().value.as_mut()
        else {
            panic!("test output must be a tensor");
        };
        output.shape.as_mut().unwrap().dim[1].value =
            Some(tensor_shape_proto::dimension::Value::DimValue(256));
        graph.node[0] = NodeProto {
            domain: function.domain.clone(),
            op_type: function.name.clone(),
            overload: function.overload.clone(),
            input: vec!["packed_weight".into(), "ids".into()],
            output: vec!["y".into()],
            ..Default::default()
        };
        model.functions = vec![function];
        let model = model.encode_to_vec();
        let index = Tensor::from_i64(&[1], &[2])?;
        assert_eq!(
            cpu(model.clone())?.run(&[("ids", &index)])?[0].to_vec_f32(),
            vec![0.; 256]
        );
        assert_eq!(
            claim_count(&model, Some(gguf_functions::PACKED_GET_ROWS_TAG))?,
            0,
            "{format:?} GetRows reported a Device claim"
        );
        assert!(
            strict(model).is_err(),
            "{format:?} GetRows must fail strict ROCm admission rather than run on CPU"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_k_quant_projection_matches_decoded_f64_reference()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::{Attribute, dequantize_packed::Format};

    fn decoded_weights(
        format: Format,
        width: usize,
        depth: usize,
        packed: &[u8],
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let input =
            graph.create_named_value("packed", DataType::Uint8, static_shape([packed.len()]));
        let output =
            graph.create_named_value("weights", DataType::Float32, static_shape([width, depth]));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(input)],
            vec![output],
        );
        node.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        node.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![width as i64, depth as i64]),
        );
        graph.insert_node(node);
        let mut cpu = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()?;
        let input = Tensor::from_raw(DataType::Uint8, vec![packed.len()], packed)?;
        Ok(cpu.run(&[("packed", &input)])?[0].to_vec_f32())
    }

    for format in [Format::Q4K, Format::Q6K] {
        let (block_width, block_bytes) = format.block();
        for (rows, depth, width) in [(1, 4864, 896), (5, 768, 67)] {
            let packed_bytes = width * (depth / block_width) * block_bytes;
            let mut rng = 0x0135_79bd_u32;
            let mut packed = Vec::with_capacity(packed_bytes);
            for block in 0..width * (depth / block_width) {
                let mut payload = vec![0u8; block_bytes];
                for byte in &mut payload {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    *byte = (rng >> 24) as u8;
                }
                let d = if block.is_multiple_of(2) {
                    0x2483_u16
                } else {
                    0x9765_u16
                };
                if format == Format::Q4K {
                    payload[..2].copy_from_slice(&d.to_le_bytes());
                    payload[2..4].copy_from_slice(&0x1957_u16.to_le_bytes());
                } else {
                    payload[208..].copy_from_slice(&d.to_le_bytes());
                }
                packed.extend(payload);
            }
            let decoded = decoded_weights(format, width, depth, &packed)?;
            assert_eq!(decoded.len(), width * depth);
            assert_ne!(decoded[..depth], decoded[32 * depth..33 * depth]);
            let model = packed_projection_model(
                format,
                [rows, width, depth],
                false,
                packed_bytes,
                Some(&packed),
            );
            let session = InferenceSession::builder()
                .model_bytes(model)
                .device(DevicePreference::Explicit {
                    device_type: DeviceType::Rocm,
                    index: 0,
                })
                .option("optimization", "none")
                .option("opset_conversion", "none")
                .build()?;
            assert!(session.execution_provider_fallback_report().is_none());
            assert_eq!(session.graph().nodes().len(), 1);
            let node = session.graph().nodes().values().next().unwrap();
            assert_eq!(node.op_type, PLUGIN_FUSED_OP);
            assert_eq!(
                node.inputs().len(),
                1,
                "packed weights must remain initializer-owned"
            );
            let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
            let kernel = artifact.kernel();
            assert_eq!(kernel.registered_device_ordinal(), Some(0));
            let invoke = kernel.prepare_device_invocation(&[PluginOutputDisposition::Host])?;
            for shift in [0, 7] {
                let values: Vec<_> = (0..rows * depth)
                    .map(|i| (((i * 13 + i / 32 * 3 + shift) % 97) as f32 - 48.) / 113.)
                    .collect();
                let x = Tensor::from_f32(&[rows, depth], &values)?;
                let result = invoke.run(vec![PluginDeviceInput::Host(x.as_bytes())], None)?;
                let [PluginDeviceOutput::Host(actual)] = result.as_slice() else {
                    panic!("expected exactly one explicit FP32 readback");
                };
                assert_eq!(actual.len(), rows * width * size_of::<f32>());
                // One FP32 FMA per term in each lane, then five shuffle adds.
                let error_factor = f64::from(f32::EPSILON) / 2. * (depth / 32 + 5) as f64;
                let gamma = error_factor / (1. - error_factor);
                for (i, got) in actual.chunks_exact(4).enumerate() {
                    let x = &values[i / width * depth..][..depth];
                    let weights = &decoded[i % width * depth..][..depth];
                    let (want, magnitude) =
                        x.iter()
                            .zip(weights)
                            .fold((0., 0.), |(sum, abs), (&a, &b)| {
                                let term = f64::from(a) * f64::from(b);
                                (sum + term, abs + term.abs())
                            });
                    let got = f64::from(f32::from_ne_bytes(got.try_into().unwrap()));
                    let bound = gamma * magnitude;
                    assert!(
                        (got - want).abs() <= bound,
                        "{format:?} M={rows}, K={depth}, N={width}: output {i} is {got}, f64 reference {want}, bound {bound}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q5_projection_matches_cpu_on_resident_packed_weights()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::dequantize_packed::Format;

    const DEPTH: usize = 896;
    let (lanes, bytes) = Format::Q5_0.block();
    let blocks = DEPTH / lanes;
    let quant =
        |col, depth| ((col * 5 + depth * 7 + depth / 16 * 3 + depth / 32 * 5) % 32) as i8 - 16;
    let scale = |col: usize, block: usize| {
        if (col + block).is_multiple_of(2) {
            0.5_f32
        } else {
            -1.
        }
    };
    for (rows, width) in [(1, 128), (3, 896), (5, 4864)] {
        let packed_bytes = width * blocks * bytes;
        let mut packed = Vec::with_capacity(packed_bytes);
        for col in 0..width {
            for block in 0..blocks {
                let d = if scale(col, block) > 0. {
                    0x3800_u16
                } else {
                    0xbc00_u16
                };
                packed.extend(d.to_le_bytes());
                append_q5_codes(&mut packed, |lane| quant(col, block * lanes + lane));
            }
        }
        let builder = |model| {
            InferenceSession::builder()
                .model_bytes(model)
                .option("optimization", "none")
                .option("opset_conversion", "none")
        };
        let model = packed_projection_model(
            Format::Q5_0,
            [rows, width, DEPTH],
            false,
            packed_bytes,
            Some(&packed),
        );
        let mut cpu = builder(model.clone())
            .device(DevicePreference::Cpu)
            .build()?;
        let rocm = builder(model)
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .build()?;
        assert!(rocm.execution_provider_fallback_report().is_none());
        assert_eq!(rocm.graph().nodes().len(), 1);
        let node = rocm.graph().nodes().values().next().unwrap();
        assert_eq!(node.op_type, PLUGIN_FUSED_OP);
        assert_eq!(
            node.inputs().len(),
            1,
            "packed weights must be owned after Compile"
        );
        let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
        assert_eq!(artifact.shape_graph().opset_import(""), Some(29));
        let kernel = artifact.kernel();
        assert_eq!(kernel.registered_device_ordinal(), Some(0));
        let invoke = kernel.prepare_device_invocation(&[PluginOutputDisposition::Host])?;
        for shift in [0, 3] {
            let activation: Vec<f32> = (0..rows * DEPTH)
                .map(|i| ((i * 3 + shift) % 13) as f32 - 6.)
                .collect();
            let x = Tensor::from_f32(&[rows, DEPTH], &activation)?;
            let cpu_out = cpu.run(&[("x", &x)])?[0].to_vec_f32();
            let result = invoke.run(vec![PluginDeviceInput::Host(x.as_bytes())], None)?;
            let [PluginDeviceOutput::Host(actual)] = result.as_slice() else {
                panic!("expected exactly one explicit FP32 readback");
            };
            assert_eq!(actual.len(), rows * width * size_of::<f32>());
            assert_eq!(cpu_out.len(), rows * width);
            for (i, (got, cpu)) in actual.chunks_exact(4).zip(cpu_out).enumerate() {
                let col = i % width;
                let x = &activation[i / width * DEPTH..][..DEPTH];
                let want = x
                    .iter()
                    .enumerate()
                    .map(|(k, x)| x * (scale(col, k / lanes) * f32::from(quant(col, k))))
                    .sum::<f32>();
                assert_eq!(cpu, want, "Native CPU [{rows},{DEPTH},{width}] at {i}");
                assert_eq!(
                    f32::from_ne_bytes(got.try_into().unwrap()),
                    want,
                    "ROCm [{rows},{DEPTH},{width}] at {i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_binds_dense_constant_rhs_once() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::{TensorData, WeightRef};

    let mut graph = matmul_graph(DataType::Float32, 29);
    let lhs = graph.inputs()[0];
    let rhs = graph.inputs()[1];
    let output = graph.outputs()[0];
    graph.value_mut(lhs).set_shape(static_shape([3, 2]));
    graph.value_mut(output).set_shape(static_shape([3, 2]));
    graph.set_inputs(vec![lhs]);
    graph.set_initializer(
        rhs,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2, 2],
                [5_f32, 6., 7., 8.].map(f32::to_le_bytes).concat(),
            )
            .into(),
        ),
    );
    let mut session = builder(0, DataType::Float32, 29)
        .model_graph(graph, Default::default())
        .option("optimization", "none")
        .build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    assert_eq!(node.inputs().len(), 1);
    assert_eq!(
        node.runtime_artifact::<PluginPartitionArtifact>()
            .unwrap()
            .kernel()
            .registered_device_ordinal(),
        Some(0)
    );
    for (a, expected) in [
        ([1., 2., 3., 4., 1., 0.], [19., 22., 43., 50., 5., 6.]),
        ([0., 1., 1., 0., 1., 1.], [7., 8., 5., 6., 12., 14.]),
    ] {
        let a = Tensor::from_f32(&[3, 2], &a)?;
        assert_eq!(session.run(&[("a", &a)])?[0].to_vec_f32(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_symbolic_rocm_routes_rms_norm_with_resident_initializers()
-> Result<(), Box<dyn std::error::Error>> {
    use std::{collections::HashMap, sync::Arc};

    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
        amdgpu_plugin::discover_amdgpu_plugin_library,
    };
    use nxrt_ir::{Attribute, Dim, TensorData, WeightRef};
    use nxrt_session::PluginExecutionProvider;

    let width = 576;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let shape = vec![
        Dim::Symbolic(batch),
        Dim::Symbolic(sequence),
        Dim::Static(width),
    ];
    let x = graph.create_named_value("x", DataType::Float32, shape.clone());
    let intermediate = graph.create_named_value("intermediate", DataType::Float32, shape.clone());
    let y = graph.create_named_value("y", DataType::Float32, shape);
    graph.add_input(x);
    graph.add_output(y);
    for (index, (input, output, axis, epsilon)) in
        [(x, intermediate, -1, 2e-4), (intermediate, y, 2, 1e-5)]
            .into_iter()
            .enumerate()
    {
        let weight = graph.create_named_value(
            format!("scale{index}"),
            DataType::Float32,
            static_shape([width]),
        );
        let bytes = (0..width)
            .flat_map(|i| (0.25 + ((i + index * 3) % 17) as f32 * 0.125).to_le_bytes())
            .collect();
        graph.set_initializer(
            weight,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![width], bytes).into()),
        );
        let mut node = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(input), Some(weight)],
            vec![output],
        );
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        graph.insert_node(node);
    }

    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    // SAFETY: Load the locally built first-party AMD plugin; each run supplies
    // both symbolic extents and requests only the final output readback.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().nodes().len(), 1);
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    assert_eq!(
        node.inputs().len(),
        1,
        "both scales must be initializer-owned"
    );
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    assert_eq!(artifact.shape_graph().nodes().len(), 2);
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let invoke =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
    for (b, s) in [(2, 3), (2, 1), (1, 7)] {
        let values = (0..b * s * width)
            .map(|i| {
                if i < width {
                    0.
                } else {
                    ((i * 13 + s) % 29) as f32 / 64. - 0.25
                }
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_f32(&[b, s, width], &values)?;
        let expected = cpu.run(&[("x", &input)])?[0].to_vec_f32();
        let output = invoke.run(
            vec![PluginDeviceInput::Host(input.as_bytes())],
            Some(&HashMap::from([(batch, b), (sequence, s)])),
        )?;
        let [PluginDeviceOutput::Host(actual)] = output.as_slice() else {
            panic!("strict symbolic RMSNormalization must return one explicit readback");
        };
        assert_eq!(actual.len(), expected.len() * size_of::<f32>());
        for (i, (got, want)) in actual.chunks_exact(4).zip(expected).enumerate() {
            let got = f32::from_ne_bytes(got.try_into().unwrap());
            assert!(
                (got - want).abs() <= 2e-6,
                "B={b} S={s} at {i}: {got} vs CPU {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_rms_norm_rounds_float_squares_before_reduction()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::{Attribute, TensorData, WeightRef};

    const WIDTH: usize = 256;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, WIDTH]));
    let scale = graph.create_named_value("scale", DataType::Float32, static_shape([WIDTH]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, WIDTH]));
    graph.add_input(x);
    graph.add_output(y);
    graph.set_initializer(
        scale,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![WIDTH],
                1.0_f32.to_le_bytes().repeat(WIDTH),
            )
            .into(),
        ),
    );
    let mut node = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![y],
    );
    node.attributes
        .insert("epsilon".into(), Attribute::Float(0.));
    graph.insert_node(node);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let mut rocm = builder()
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .build()?;
    assert!(rocm.execution_provider_fallback_report().is_none());
    assert_eq!(
        rocm.graph().nodes().values().next().unwrap().op_type,
        PLUGIN_FUSED_OP
    );

    let small = 3. * 2.0_f32.powi(-76); // Square rounds to one subnormal unit.
    let large = 2.0_f32.powi(-75); // Square is a halfway tie that rounds to zero.
    for (name, stride) in [("half blocks", 128), ("striped blocks", 64)] {
        let values = std::array::from_fn::<_, WIDTH, _>(|i| {
            if (i / stride).is_multiple_of(2) {
                small
            } else {
                large
            }
        });
        let x = Tensor::from_f32(&[1, WIDTH], &values)?;
        // Force the reference Mul boundary, then evaluate ReduceMean, Sqrt and Div.
        let squares = values.map(|v| v * v);
        let mean = squares.iter().sum::<f32>() / WIDTH as f32;
        assert_eq!(mean.to_bits(), 0, "{name}");
        let reference = values.map(|v| v / mean.sqrt());
        let cpu_y = cpu.run(&[("x", &x)])?[0].to_vec_f32();
        let actual = rocm.run(&[("x", &x)])?[0].to_vec_f32();
        let cpu_finite = cpu_y.iter().filter(|v| v.is_finite()).count();
        let gpu_finite = actual.iter().filter(|v| v.is_finite()).count();
        eprintln!(
            "{name}: Native CPU finite={cpu_finite}/{WIDTH}, ROCm finite={gpu_finite}/{WIDTH}"
        );
        assert_eq!(actual.len(), WIDTH);
        assert!(
            actual.iter().zip(reference).all(|(&got, want)| got == want),
            "{name}: ROCm output differs from expanded FLOAT stash; finite={gpu_finite}/{WIDTH}, first={:?}",
            actual.first()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q8_get_rows_reuses_initializer_and_checks_indices()
-> Result<(), Box<dyn std::error::Error>> {
    verified_packed_get_rows(nxrt_ir::dequantize_packed::Format::Q8_0, 576)
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q5_get_rows_reuses_initializer_and_checks_indices()
-> Result<(), Box<dyn std::error::Error>> {
    verified_packed_get_rows(nxrt_ir::dequantize_packed::Format::Q5_0, 896)
}

fn verified_packed_get_rows(
    format: nxrt_ir::dequantize_packed::Format,
    width: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::dequantize_packed::Format;
    use nxrt_ir::{gguf_functions, onnx::*};

    fn value(name: &str, data_type: DataType, shape: &[i64]) -> ValueInfoProto {
        ValueInfoProto {
            name: name.into(),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: data_type.to_onnx(),
                    shape: Some(TensorShapeProto {
                        dim: shape
                            .iter()
                            .map(|&axis| tensor_shape_proto::Dimension {
                                value: Some(if axis < 0 {
                                    tensor_shape_proto::dimension::Value::DimParam(
                                        "sequence".into(),
                                    )
                                } else {
                                    tensor_shape_proto::dimension::Value::DimValue(axis)
                                }),
                                ..Default::default()
                            })
                            .collect(),
                    }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    const ROWS: usize = 7;
    let (block_width, block_bytes) = format.block();
    let mut packed = Vec::with_capacity(ROWS * (width / block_width) * block_bytes);
    let qcode = |row, col| {
        if format == Format::Q5_0 {
            ((row * 7 + col + col / 16 * 3 + col / 32 * 5) % 32) as i8 - 16
        } else {
            ((row * 7 + col) % 19) as i8 - 9
        }
    };
    for row in 0..ROWS {
        for block in 0..width / block_width {
            packed.extend(
                if block.is_multiple_of(2) {
                    0x3800_u16
                } else {
                    0xbc00_u16
                }
                .to_le_bytes(),
            );
            let quant = |lane| qcode(row, block * block_width + lane);
            if format == Format::Q5_0 {
                append_q5_codes(&mut packed, quant);
            } else {
                packed.extend((0..block_width).map(|lane| quant(lane) as u8));
            }
        }
    }
    let model = |dtype, sequence| {
        let declaration = gguf_functions::PackedGetRows {
            format,
            shape: vec![ROWS as i64, width as i64],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        }
        .function()
        .unwrap();
        ModelProto {
            ir_version: 12,
            opset_import: vec![
                OperatorSetIdProto {
                    domain: String::new(),
                    version: 29,
                },
                OperatorSetIdProto {
                    domain: gguf_functions::DOMAIN.into(),
                    version: 1,
                },
            ],
            graph: Some(GraphProto {
                name: "packed_embedding".into(),
                input: vec![value("ids", dtype, &[1, sequence])],
                output: vec![value(
                    "embedding",
                    DataType::Float32,
                    &[1, sequence, width as i64],
                )],
                initializer: vec![TensorProto {
                    name: "packed".into(),
                    dims: vec![packed.len() as i64],
                    data_type: DataType::Uint8.to_onnx(),
                    raw_data: packed.clone(),
                    ..Default::default()
                }],
                node: vec![NodeProto {
                    domain: declaration.domain.clone(),
                    op_type: declaration.name.clone(),
                    overload: declaration.overload.clone(),
                    input: vec!["packed".into(), "ids".into()],
                    output: vec!["embedding".into()],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            functions: vec![declaration],
            ..Default::default()
        }
        .encode_to_vec()
    };
    let build = |dtype| {
        InferenceSession::builder()
            .model_bytes(model(dtype, 3))
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    let oracle = |ids: &[usize]| {
        ids.iter()
            .flat_map(|&row| {
                (0..width).map(move |col| {
                    f32::from(qcode(row, col))
                        * if (col / block_width).is_multiple_of(2) {
                            0.5
                        } else {
                            -1.
                        }
                })
            })
            .collect::<Vec<_>>()
    };
    for dtype in [DataType::Int32, DataType::Int64] {
        let mut session = build(dtype)?;
        let mut reference = InferenceSession::builder()
            .model_bytes(model(dtype, 3))
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        let node = session.graph().nodes().values().next().unwrap();
        assert_eq!(node.op_type, PLUGIN_FUSED_OP);
        assert_eq!(node.inputs().len(), 1);
        let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
        assert!(
            artifact
                .shape_graph()
                .nodes()
                .values()
                .any(|n| n.op_type == gguf_functions::PACKED_GET_ROWS)
        );
        assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
        let tensor = |ids: [i64; 3]| {
            let bytes = if dtype == DataType::Int32 {
                ids.map(|id| (id as i32).to_ne_bytes()).concat()
            } else {
                ids.map(i64::to_ne_bytes).concat()
            };
            Tensor::from_raw(dtype, vec![1, 3], &bytes).unwrap()
        };
        for (ids, expected) in [([-1, 0, 0], [6, 0, 0]), ([-7, 2, 1], [0, 2, 1])] {
            let input = tensor(ids);
            let expected = oracle(&expected);
            let y = session.run(&[("ids", &input)])?;
            let cpu = reference.run(&[("ids", &input)])?;
            assert_eq!(cpu[0].to_vec_f32(), expected, "Native CPU {format:?}");
            assert_eq!(y[0].to_vec_f32(), expected, "ROCm {format:?}");
        }
        let Err(error) = session.run(&[("ids", &tensor([0, -8, 1]))]) else {
            panic!("out-of-range ID must not publish the output");
        };
        assert!(
            error.to_string().contains("index outside [-7, 7)"),
            "{error:#}"
        );
        assert_eq!(
            session.run(&[("ids", &tensor([1, 2, 3]))])?[0].to_vec_f32(),
            oracle(&[1, 2, 3])
        );
        assert!(session.execution_provider_fallback_report().is_none());
    }

    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
        amdgpu_plugin::discover_amdgpu_plugin_library,
    };
    use nxrt_session::PluginExecutionProvider;
    use std::{collections::HashMap, sync::Arc};

    let library = discover_amdgpu_plugin_library()?;
    // SAFETY: this test loads the bundled AMD plugin and supplies exact shape
    // bindings; GetRows validates the writable output before launching.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?);
    let provider = Arc::new(PluginExecutionProvider::new(spec, cpu)?);
    let session = InferenceSession::builder()
        .model_bytes(model(DataType::Int64, -1))
        .execution_provider(provider.clone())
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()?;
    let ids = session.graph().inputs()[0];
    let [_, nxrt_ir::Dim::Symbolic(sequence)] = session.graph().value(ids).shape() else {
        panic!("sequence must remain symbolic");
    };
    let invocation =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
    let bad_extents = HashMap::from([(*sequence, 1)]);
    let bad = invocation.upload_input(0, &7_i64.to_ne_bytes(), Some(&bad_extents))?;
    let Err(error) = invocation.run(vec![PluginDeviceInput::Resident(&bad)], Some(&bad_extents))
    else {
        panic!("out-of-range resident ID must not publish any output");
    };
    assert!(
        error.to_string().contains("index outside [-7, 7)"),
        "{error:#}"
    );
    for ids in [&[2_i64][..], &[0, -1, 2, 3][..]] {
        let extents = HashMap::from([(*sequence, ids.len())]);
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_ne_bytes()).collect();
        let resident_ids = invocation.upload_input(0, &bytes, Some(&extents))?;
        let outputs = invocation.run(
            vec![PluginDeviceInput::Resident(&resident_ids)],
            Some(&extents),
        )?;
        let [PluginDeviceOutput::Host(actual)] = outputs.as_slice() else {
            panic!("expected one explicit readback");
        };
        let rows: Vec<usize> = ids
            .iter()
            .map(|&id| id.rem_euclid(ROWS as i64) as usize)
            .collect();
        let expected: Vec<u8> = oracle(&rows)
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        assert_eq!(*actual, expected);
    }
    assert!(session.execution_provider_fallback_report().is_none());
    Ok(())
}
