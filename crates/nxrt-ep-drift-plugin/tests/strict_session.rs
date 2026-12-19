// The integration fixture inspects errors returned by the public Session API.
#![allow(clippy::result_large_err)]

use std::{path::PathBuf, sync::Arc};

use anyhow::Context as _;
use nxrt_ep_api::ExternalDeviceAllocation as _;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};

fn graph(channels: usize, second_op: &str) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let mut value =
        |name| graph.create_named_value(name, DataType::Float32, static_shape([1, channels]));
    let (left, right, sum, result) = (value("left"), value("right"), value("sum"), value("result"));
    graph.add_input(left);
    graph.add_input(right);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(left), Some(right)],
        vec![sum],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        second_op,
        vec![Some(sum), Some(right)],
        vec![result],
    ));
    graph.add_output(result);
    graph
}

fn check_metal_shared_tensor_handoff(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    backend_path: &std::path::Path,
) -> anyhow::Result<()> {
    use nxrt_ep_drift_plugin::shared_tensor::SharedBackend;
    use nxrt_session::ExternalTensorBinding;

    // SAFETY: this is the same explicitly selected library used by the Session plugin.
    let backend = unsafe { SharedBackend::load(backend_path) }?;
    let shape = vec![1, 5];
    let mut previous = backend.allocate(shape.clone())?;
    let mut present = backend.allocate(shape.clone())?;
    let left = Tensor::from_f32(&shape, &[1., 2., 3., 4., 5.])?;
    let right = Tensor::from_f32(&shape, &[2., 2., 2., 2., 2.])?;
    let mut prefill = build(graph(5, "Mul"))?;
    {
        let mut bindings = [ExternalTensorBinding::output(
            "result",
            DataType::Float32,
            &shape,
            &mut previous,
        )];
        // SAFETY: the Metal backend belongs to the selected device and
        // completes its writes before returning.
        let (output, stats) = unsafe {
            prefill.run_with_external_tensor_bindings(
                &[("left", &left), ("right", &right)],
                &mut bindings,
            )
        }?;
        anyhow::ensure!(matches!(output.as_slice(), [None]));
        anyhow::ensure!(stats == [Default::default()]);
    }
    drop(prefill);

    let mut decode = build(graph(5, "Mul"))?;
    {
        let mut invalid = [ExternalTensorBinding::output(
            "absent",
            DataType::Float32,
            &shape,
            &mut present,
        )];
        // SAFETY: this still uses the selected synchronous Metal device.
        let error = unsafe {
            decode.run_with_external_tensor_bindings(
                &[("left", &left), ("right", &right)],
                &mut invalid,
            )
        };
        anyhow::ensure!(error.is_err(), "unknown external output was accepted");
    }
    {
        let mut bindings = [
            ExternalTensorBinding::input("left", DataType::Float32, &shape, &previous),
            ExternalTensorBinding::output("result", DataType::Float32, &shape, &mut present),
        ];
        // SAFETY: both allocations belong to the selected synchronous Metal device.
        let (result, stats) = unsafe {
            decode.run_with_external_tensor_bindings(&[("right", &right)], &mut bindings)
        }?;
        anyhow::ensure!(matches!(result.as_slice(), [None]));
        anyhow::ensure!(stats == [Default::default(); 2]);
    }

    anyhow::ensure!(
        previous.transfers() == (1, 1),
        "expected one Metal write and one Metal read of the transferred allocation"
    );
    anyhow::ensure!(
        present.transfers() == (0, 1),
        "expected one Metal write of the final allocation"
    );
    // SAFETY: present uniquely owns five initialized FP32 values and both
    // device commands and writable bindings have completed.
    let output = unsafe { std::slice::from_raw_parts(present.as_ptr(), 5) };
    anyhow::ensure!(
        output == [16., 20., 24., 28., 32.],
        "unexpected Metal shared output {output:?}"
    );
    println!("PASS: Metal shared tensor crosses strict Sessions without host binding transfers");
    Ok(())
}

fn check_metal_shared_tensor_batch(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    backend_path: &std::path::Path,
) -> anyhow::Result<()> {
    use nxrt_ep_drift_plugin::shared_tensor::SharedBackend;
    use nxrt_session::ExternalMemorySpec;

    // SAFETY: this explicitly selected library backs the strict Session.
    let backend = unsafe { SharedBackend::load(backend_path) }?;
    // Check batch/height/width strides and a partial packed channel slice.
    let shape = vec![2, 3, 5, 7];
    let length = shape.iter().product();
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut input_names = Vec::new();
    let mut output_names = Vec::new();
    for i in 0..6 {
        let name = format!("batch_input_{i}");
        let id = graph.create_named_value(&name, DataType::Float32, static_shape(shape.clone()));
        graph.add_input(id);
        input_names.push(name);
        inputs.push(id);
    }
    let mut state = inputs[0];
    for (i, &input) in inputs[1..].iter().enumerate() {
        let name = format!("batch_output_{i}");
        let output =
            graph.create_named_value(&name, DataType::Float32, static_shape(shape.clone()));
        graph.insert_node(Node::new(
            NodeId(i as u32),
            "Add",
            vec![Some(state), Some(input)],
            vec![output],
        ));
        graph.add_output(output);
        output_names.push(name);
        outputs.push(output);
        state = output;
    }

    let mut session = build(graph)?;
    anyhow::ensure!(
        session.graph().nodes().len() == 1,
        "shared transfer regression must exercise one fused partition"
    );
    let mut input_buffers = Vec::new();
    let mut output_buffers = Vec::new();
    for index in 0..inputs.len() {
        let mut buffer = backend.allocate(shape.clone())?;
        // SAFETY: this separate allocation contains exactly length FP32 words.
        let data = unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr(), length) };
        for (offset, value) in data.iter_mut().enumerate() {
            *value = (offset + index * length) as f32;
        }
        input_buffers.push(buffer);
    }
    for _ in outputs {
        output_buffers.push(backend.allocate(shape.clone())?);
    }

    {
        let mut bindings = Vec::new();
        for (name, buffer) in input_names.iter().zip(&input_buffers) {
            // SAFETY: each input owns a separate initialized allocation, kept
            // alive through the synchronous call below.
            bindings.push(unsafe {
                session.device_binding_from_external_memory(ExternalMemorySpec::dense_input(
                    name,
                    DataType::Float32,
                    &shape,
                    buffer,
                ))
            }?);
        }
        for (name, buffer) in output_names.iter().zip(&mut output_buffers) {
            // SAFETY: each output uniquely owns its allocation until bindings drop.
            bindings.push(unsafe {
                session.device_binding_from_external_memory(ExternalMemorySpec::dense_output(
                    name,
                    DataType::Float32,
                    &shape,
                    buffer,
                ))
            }?);
        }
        let result = session.run_with_device_bindings(&[], &mut bindings)?;
        anyhow::ensure!(result.len() == output_names.len() && result.iter().all(Option::is_none));
        anyhow::ensure!(
            bindings
                .iter()
                .all(|binding| binding.transfer_stats() == Default::default())
        );
    }

    anyhow::ensure!(
        input_buffers
            .iter()
            .all(|buffer| buffer.transfers() == (1, 0))
    );
    for (i, buffer) in output_buffers.iter().enumerate() {
        anyhow::ensure!(buffer.transfers() == (0, 1));
        // SAFETY: the unique output contains length initialized words after Run.
        let actual = unsafe { std::slice::from_raw_parts(buffer.as_ptr(), length) };
        for (offset, &value) in actual.iter().enumerate() {
            let expected: usize = (0..=i + 1).map(|input| offset + input * length).sum();
            anyhow::ensure!(
                value.to_bits() == (expected as f32).to_bits(),
                "shared output {i} value {offset}: expected {expected}, got {value}"
            );
        }
    }
    println!("PASS: Metal batched shared tensor handoff preserves exact BHWC words");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift Metal plugin and backend"]
fn packed_expert_projection() -> anyhow::Result<()> {
    use nxrt_ir::dequantize_packed::Format;
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
            .context("select the built Drift Metal plugin")?,
    );
    // SAFETY: the plugin's diagnostic ABI returns the count without arguments.
    let diagnostics = unsafe { libloading::Library::new(&path)? };
    let packed_runs = unsafe {
        diagnostics.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_packed_grouped_runs")?
    };
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )?);
    let whole_graph = std::env::var("NXRT_DRIFT_COMPILE_PARTITION").as_deref() == Ok("1");
    for format in [Format::Q2K, Format::Q4K] {
        let (block, _) = format.block();
        for (rows, route_dtype, columns, blocks, swiglu, mlp, mixture) in [
            (1, DataType::Int32, 5, 2, false, false, false),
            (3, DataType::Int64, 5, 2, false, false, false),
            // The two distinct experts exceed the Metal direct-fill threshold.
            (1, DataType::Int32, 257, 2, false, false, false),
            (1, DataType::Int32, 257, 2, true, false, false),
            (1, DataType::Int32, 257, 9, true, false, false),
            (3, DataType::Int64, 256, 8, true, true, false),
            (3, DataType::Int64, 256, 8, true, true, true),
            (1, DataType::Int64, 256, 8, true, true, true),
        ] {
            if whole_graph && (rows != 1 || !mixture) {
                continue;
            }
            let selections = if rows == 1 && mixture { 8 } else { 3 };
            let (groups, k) = (4, blocks * block);
            let make_bank = |codec: Format, columns, k, salt| {
                let (block, block_bytes) = codec.block();
                let scales = if codec == Format::Q2K {
                    [80, 82]
                } else {
                    [0, 2]
                };
                let mut bank = vec![0u8; groups * columns * k / block * block_bytes];
                for (index, chunk) in bank.chunks_exact_mut(block_bytes).enumerate() {
                    for (i, byte) in chunk.iter_mut().enumerate() {
                        *byte = (i * 73 + index * 17 + salt) as u8;
                    }
                    for offset in scales {
                        chunk[offset..offset + 2].copy_from_slice(&[1, 0x34]);
                    }
                }
                bank
            };
            let packed = make_bank(format, columns, k, 0);
            let up_format = Format::Q4K;
            let packed_up = swiglu.then(|| make_bank(up_format, columns, k, 37));
            let down_width = 7;
            let packed_down = mlp.then(|| make_bank(Format::Q4K, down_width, columns, 63));
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 29);
            let row_dim = Dim::Symbolic(graph.intern_symbol("rows"));
            let (route_rows, output_rows) = if format == Format::Q4K {
                (
                    Dim::Symbolic(graph.intern_symbol("route_rows")),
                    Dim::Symbolic(graph.intern_symbol("output_rows")),
                )
            } else {
                (row_dim, row_dim)
            };
            let x = graph.create_named_value("x", DataType::Float32, vec![row_dim, Dim::Static(k)]);
            let weights =
                graph.create_named_value("weights", DataType::Uint8, static_shape([packed.len()]));
            let indices = graph.create_named_value(
                "indices",
                route_dtype,
                vec![route_rows, Dim::Static(selections)],
            );
            let decoded = graph.create_value(DataType::Float32, static_shape([groups, columns, k]));
            let output = graph.create_named_value(
                "output",
                DataType::Float32,
                vec![output_rows, Dim::Static(selections), Dim::Static(columns)],
            );
            for input in [x, weights, indices] {
                graph.add_input(input);
            }
            graph.add_output(output);
            let mut decode = Node::new(
                NodeId(0),
                "DequantizePacked",
                vec![Some(weights)],
                vec![decoded],
            );
            decode
                .attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            decode.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![groups as i64, columns as i64, k as i64]),
            );
            graph.insert_node(decode.clone());
            let mut projection = Node::new(
                NodeId(0),
                "GroupedMatMul",
                vec![Some(x), Some(decoded), Some(indices)],
                vec![output],
            );
            projection
                .attributes
                .insert("transB".into(), Attribute::Int(1));
            if let Some(packed_up) = &packed_up {
                use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
                use nxrt_optimizer::quantized_grouped::{
                    PackedGroupedSwiGluFusion, QuantizedGroupedFusion,
                };
                let weights_up = graph.create_named_value(
                    "weights_up",
                    DataType::Uint8,
                    static_shape([packed_up.len()]),
                );
                graph.add_input(weights_up);
                let decoded_up =
                    graph.create_value(DataType::Float32, static_shape([groups, columns, k]));
                let shape = graph.value(output).shape().to_vec();
                let gate = graph.create_value(DataType::Float32, shape.clone());
                let up = graph.create_value(DataType::Float32, shape.clone());
                let activated = graph.create_value(DataType::Float32, shape);
                projection.set_outputs(vec![Some(gate)]);
                graph.insert_node(projection.clone());
                decode.set_inputs(vec![Some(weights_up)]);
                decode.set_outputs(vec![Some(decoded_up)]);
                decode
                    .attributes
                    .insert("format".into(), Attribute::String(up_format.name().into()));
                graph.insert_node(decode);
                projection.set_input(1, Some(decoded_up));
                projection.set_outputs(vec![Some(up)]);
                graph.insert_node(projection);
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Swish",
                    vec![Some(gate)],
                    vec![activated],
                ));
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Mul",
                    vec![Some(activated), Some(up)],
                    vec![output],
                ));
                let mut escaping = graph.clone();
                escaping.add_output(gate);
                QuantizedGroupedFusion::selecting(|_| true)
                    .run(&mut escaping, &PassContext::new())?;
                PackedGroupedSwiGluFusion::selecting(|_| true)
                    .run(&mut escaping, &PassContext::new())?;
                assert!(
                    !escaping.nodes().values().any(|node| {
                        node.op_type == nxrt_ir::quantized_grouped::PACKED_SWIGLU_OP
                    })
                );
            } else {
                graph.insert_node(projection);
            }
            if let Some(packed_down) = &packed_down {
                let weights_down = graph.create_named_value(
                    "weights_down",
                    DataType::Uint8,
                    static_shape([packed_down.len()]),
                );
                graph.add_input(weights_down);
                let mut flatten = |data, dtype, width| -> anyhow::Result<_> {
                    let shape = graph.create_value(DataType::Int64, static_shape([2]));
                    let bytes = [-1_i64, width as i64]
                        .into_iter()
                        .flat_map(i64::to_le_bytes)
                        .collect();
                    graph.set_initializer(
                        shape,
                        WeightRef::Inline(Arc::new(TensorData::from_raw(
                            DataType::Int64,
                            vec![2],
                            bytes,
                        ))),
                    );
                    let lanes = Dim::Symbolic(graph.intern_symbol("lanes"));
                    let result = graph.create_value(dtype, vec![lanes, Dim::Static(width)]);
                    graph.insert_node(Node::new(
                        NodeId(0),
                        "Reshape",
                        vec![Some(data), Some(shape)],
                        vec![result],
                    ));
                    Ok((result, lanes))
                };
                let (flat_activation, lanes) = flatten(output, DataType::Float32, columns)?;
                let (flat_ids, _) = flatten(indices, route_dtype, 1)?;
                let decoded_down = graph.create_value(
                    DataType::Float32,
                    static_shape([groups, down_width, columns]),
                );
                let mut decode = Node::new(
                    NodeId(0),
                    "DequantizePacked",
                    vec![Some(weights_down)],
                    vec![decoded_down],
                );
                decode.attributes.insert(
                    "format".into(),
                    Attribute::String(Format::Q4K.name().into()),
                );
                decode.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![groups as i64, down_width as i64, columns as i64]),
                );
                graph.insert_node(decode);
                let result = graph.create_named_value(
                    "down_result",
                    DataType::Float32,
                    vec![lanes, Dim::Static(1), Dim::Static(down_width)],
                );
                let mut down = Node::new(
                    NodeId(0),
                    "GroupedMatMul",
                    vec![Some(flat_activation), Some(decoded_down), Some(flat_ids)],
                    vec![result],
                );
                down.attributes.insert("transB".into(), Attribute::Int(1));
                graph.insert_node(down);
                graph.set_outputs(vec![result]);
                if mixture {
                    let coefficients = graph.create_named_value(
                        "coefficients",
                        DataType::Float32,
                        vec![route_rows, Dim::Static(selections)],
                    );
                    graph.add_input(coefficients);
                    let mut constant = |values: &[i64]| {
                        let id = graph.create_value(DataType::Int64, static_shape([values.len()]));
                        let bytes = values
                            .iter()
                            .flat_map(|value| value.to_le_bytes())
                            .collect();
                        graph.set_initializer(
                            id,
                            WeightRef::Inline(Arc::new(TensorData::from_raw(
                                DataType::Int64,
                                vec![values.len()],
                                bytes,
                            ))),
                        );
                        id
                    };
                    let down_shape = constant(&[-1, selections as i64, down_width as i64]);
                    let coefficient_shape = constant(&[-1, selections as i64, 1]);
                    let axes = constant(&[1]);
                    let expert_shape =
                        vec![route_rows, Dim::Static(selections), Dim::Static(down_width)];
                    let experts = graph.create_value(DataType::Float32, expert_shape.clone());
                    let gates = graph.create_value(
                        DataType::Float32,
                        vec![route_rows, Dim::Static(selections), Dim::Static(1)],
                    );
                    let product = graph.create_value(DataType::Float32, expert_shape);
                    let mixed = graph.create_named_value(
                        "mixture",
                        DataType::Float32,
                        vec![route_rows, Dim::Static(down_width)],
                    );
                    for (op, inputs, output) in [
                        ("Reshape", vec![Some(result), Some(down_shape)], experts),
                        (
                            "Reshape",
                            vec![Some(coefficients), Some(coefficient_shape)],
                            gates,
                        ),
                        ("Mul", vec![Some(experts), Some(gates)], product),
                    ] {
                        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
                    }
                    let mut reduce = Node::new(
                        NodeId(0),
                        "ReduceSum",
                        vec![Some(product), Some(axes)],
                        vec![mixed],
                    );
                    reduce
                        .attributes
                        .insert("keepdims".into(), Attribute::Int(0));
                    graph.insert_node(reduce);
                    graph.set_outputs(vec![mixed]);
                    use nxrt_ir::graph_rewrite::OptimizationPass;
                    use nxrt_optimizer::quantized_grouped::PackedGroupedSwiGluFusion;
                    let rewrites = PackedGroupedSwiGluFusion::selecting(|_| true)
                        .closed_replacements(&graph)?;
                    assert!(
                        rewrites.iter().any(|rewrite| rewrite
                            .replacement
                            .attr("mixture_selections")
                            .is_some())
                    );
                }
            }
            if rows == 1 && columns == 5 {
                use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
                use nxrt_ir::quantized_grouped::recognize_packed;
                use nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion;

                let mut mismatch = graph.clone();
                mismatch.value_mut(x).set_dim(0, Dim::Static(1));
                mismatch.value_mut(indices).set_dim(0, Dim::Static(2));
                let group = mismatch
                    .nodes()
                    .values()
                    .find(|node| node.op_type == "GroupedMatMul")
                    .unwrap();
                assert!(recognize_packed(&mismatch, group).is_err());

                let mut shared = graph.clone();
                shared.add_output(decoded);
                QuantizedGroupedFusion::selecting(|node| {
                    node.op_type == nxrt_ir::quantized_grouped::PACKED_OP
                })
                .run(&mut shared, &PassContext::new())
                .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                assert_eq!(
                    shared.nodes().len(),
                    2,
                    "the decoded bank escapes as an output"
                );
            }
            let mut reference = InferenceSession::builder()
                .model_graph(graph.clone(), Arc::new(Default::default()))
                .execution_provider(cpu.clone())
                .build()?;
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            anyhow::ensure!(
                session.graph().nodes().len() == 1
                    && session
                        .graph()
                        .nodes()
                        .values()
                        .all(nxrt_session::plugin_interop::is_plugin_fused_node),
                "{format:?}: the complete source must be claimed by the real plugin"
            );
            let source = nxrt_session::plugin_interop::plugin_shape_graph(
                session.graph().nodes().values().next().unwrap(),
            )
            .context("missing plugin source graph")?;
            anyhow::ensure!(
                source.nodes().len()
                    == if mixture {
                        14
                    } else if mlp {
                        10
                    } else if swiglu {
                        6
                    } else {
                        2
                    }
                    && source
                        .nodes()
                        .values()
                        .any(|node| node.op_type == "DequantizePacked")
                    && source
                        .nodes()
                        .values()
                        .any(|node| node.op_type == "GroupedMatMul"),
                "{format:?}: the test did not reach the plugin rewrite with both source operations"
            );
            let activation: Vec<f32> = (0..rows * k)
                .map(|index| (index as i32 % 17 - 8) as f32 / 16.0)
                .collect();
            let route_values: Vec<i64> = (0..rows * selections)
                .map(|index| [3, 0, 3, 1, 2, 1, 0, 3, 2][index])
                .collect();
            let route_bytes: Vec<u8> = route_values
                .iter()
                .flat_map(|&value| {
                    if route_dtype == DataType::Int32 {
                        (value as i32).to_le_bytes().to_vec()
                    } else {
                        value.to_le_bytes().to_vec()
                    }
                })
                .collect();
            let inputs = [
                Tensor::from_f32(&[rows, k], &activation)?,
                Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed)?,
                Tensor::from_raw(route_dtype, vec![rows, selections], &route_bytes)?,
            ];
            let mut bindings = vec![
                ("x", &inputs[0]),
                ("weights", &inputs[1]),
                ("indices", &inputs[2]),
            ];
            let up;
            if let Some(packed_up) = &packed_up {
                up = Tensor::from_raw(DataType::Uint8, vec![packed_up.len()], packed_up)?;
                bindings.push(("weights_up", &up));
            }
            let down;
            if let Some(packed_down) = &packed_down {
                down = Tensor::from_raw(DataType::Uint8, vec![packed_down.len()], packed_down)?;
                bindings.push(("weights_down", &down));
            }
            let coefficients;
            if mixture {
                let values: Vec<_> = (0..rows * selections)
                    .map(|i| (i as f32 + 1.) / 16.)
                    .collect();
                coefficients = Tensor::from_f32(&[rows, selections], &values)?;
                bindings.push(("coefficients", &coefficients));
            }
            let expected = reference.run(&bindings)?[0].to_vec_f32();
            let before = unsafe { packed_runs() };
            let actual = session.run(&bindings)?[0].to_vec_f32();
            anyhow::ensure!(
                unsafe { packed_runs() } == before + usize::from(!whole_graph),
                "{format:?}: packed expert projection did not use the selected execution path"
            );
            anyhow::ensure!(
                actual.len()
                    == rows
                        * if mixture {
                            down_width
                        } else {
                            selections * if mlp { down_width } else { columns }
                        }
            );
            for (index, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                anyhow::ensure!(
                    (got - want).abs() <= 0.0001 * want.abs().max(1.0),
                    "{format:?} rows={rows} element {index}: expected {want}, got {got}"
                );
            }
        }
    }
    Ok(())
}

// The packed matrix fixtures share the plugin's process-wide execution counter.
static PACKED_MATRIX_FIXTURES: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
#[ignore = "requires a built Drift Metal plugin and backend"]
fn packed_matrix_projection() -> anyhow::Result<()> {
    let _fixture = PACKED_MATRIX_FIXTURES
        .lock()
        .map_err(|_| anyhow::anyhow!("packed matrix fixture lock poisoned"))?;
    use nxrt_ep_api::{
        ExecutionProvider as _, resources::ExecutionResources, sources::ResourceMappingAdmission,
    };
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the Drift Metal plugin")?,
    );
    // SAFETY: the loaded plugin exports a no-argument counter.
    let diagnostics = unsafe { libloading::Library::new(&path)? };
    let runs = unsafe {
        diagnostics.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_packed_matmul_runs")?
    };
    let manager = ProcessMemoryManager::new()?;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 << 20,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books)?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default().with_buffer_memory(memory)?,
    )?);
    let domain = cpu.resource_domain().context("governed Host domain")?;
    let mapping = Arc::new(ResourceMappingAdmission::new(
        domain.funding(DeviceKey::HOST)?,
    )?);
    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )?);
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Source {
        Runtime,
        Inline,
        Mapped,
    }
    for (dtype, k, n, source) in [
        (DataType::Uint8, 352, 5, Source::Runtime),
        (DataType::Uint8, 352, 32, Source::Runtime),
        // Cover the second subgroup iteration with one remaining packed block.
        (DataType::Uint8, 1056, 5, Source::Runtime),
        (DataType::Float16, 9, 5, Source::Runtime),
        (DataType::BFloat16, 9, 5, Source::Runtime),
        // Exercise a partial final K segment and a tail output slice.
        (DataType::BFloat16, 132, 5, Source::Runtime),
        // Cover the large, densely packed Metal input upload path.
        (DataType::Float16, 512, 64, Source::Runtime),
        (DataType::Float16, 512, 64, Source::Mapped),
        (DataType::Uint8, 512, 133, Source::Runtime),
        (DataType::Uint8, 512, 133, Source::Inline),
        // The FP32 bank starts eight bytes into a sixteen-byte vector.
        (DataType::Uint8, 384, 133, Source::Inline),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let rows = Dim::Symbolic(graph.intern_symbol("rows"));
        let mut bytes = Vec::new();
        if dtype == DataType::Uint8 {
            for block in 0..n * k / 32 {
                bytes.extend_from_slice(
                    &half::f16::from_f32((block % 17 + 1) as f32 / 128.0)
                        .to_bits()
                        .to_le_bytes(),
                );
                bytes.extend((0..32).map(|position| (block * 13 + position * 7) as u8));
            }
        } else {
            for index in 0..n * k {
                let value = ((index % 127) as f32 - 20.0) / 32.0;
                let bits = if dtype == DataType::Float16 {
                    if index == 0 {
                        0x8001
                    } else {
                        half::f16::from_f32(value).to_bits()
                    }
                } else {
                    half::bf16::from_f32(value).to_bits()
                };
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let weight_shape = if dtype == DataType::Uint8 {
            vec![bytes.len()]
        } else {
            vec![n, k]
        };
        let input = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(k)]);
        let weights =
            graph.create_named_value("weights", dtype, static_shape(weight_shape.iter().copied()));
        let decoded = graph.create_value(DataType::Float32, static_shape([n, k]));
        let rhs = graph.create_value(DataType::Float32, static_shape([k, n]));
        let output = graph.create_named_value("y", DataType::Float32, vec![rows, Dim::Static(n)]);
        graph.add_input(input);
        let mut store = nxrt_loader::WeightStore::with_mapping_admission(mapping.clone());
        let directory = tempfile::tempdir()?;
        if source == Source::Mapped {
            let path = directory.path().join("weights.bin");
            let offset = 32;
            let mut backing = vec![0; bytes.len() + (64 << 10)];
            backing[offset..offset + bytes.len()].copy_from_slice(&bytes);
            std::fs::write(&path, backing)?;
            store.map_external(&path)?;
            graph.set_initializer(
                weights,
                WeightRef::External {
                    path,
                    offset,
                    length: bytes.len(),
                    dtype,
                    dims: weight_shape.clone(),
                },
            );
        } else if source == Source::Inline {
            graph.set_initializer(
                weights,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    dtype,
                    weight_shape.clone(),
                    bytes.clone(),
                ))),
            );
        } else {
            graph.add_input(weights);
        }
        graph.add_output(output);
        let op = if dtype == DataType::Uint8 {
            "DequantizePacked"
        } else {
            "Cast"
        };
        let mut decode = Node::new(NodeId(0), op, vec![Some(weights)], vec![decoded]);
        if dtype == DataType::Uint8 {
            decode
                .attributes
                .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
            decode
                .attributes
                .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        } else {
            decode
                .attributes
                .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        }
        graph.insert_node(decode);
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![rhs],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(input), Some(rhs)],
            vec![output],
        ));
        let swiglu = n == 32;
        let mut down_input = None;
        let second = if dtype == DataType::Uint8 {
            let width = if swiglu {
                n
            } else if k == 384 {
                1
            } else {
                n - 2
            };
            let dtype = if n != 133 {
                DataType::Uint8
            } else if k == 384 {
                DataType::Float32
            } else if source == Source::Inline {
                DataType::BFloat16
            } else {
                DataType::Float16
            };
            let (shape, bank) = if dtype == DataType::Uint8 {
                let length = width * k / 32 * 34;
                (vec![length], bytes[bytes.len() - length..].to_vec())
            } else if dtype == DataType::Float32 {
                let bank = (0..width * k)
                    .flat_map(|index| (((index % 13) as f32 / 16.0) - 0.5).to_le_bytes())
                    .collect();
                (vec![k], bank)
            } else {
                let bank = (0..width * k)
                    .flat_map(|index| {
                        let value = (index % 13) as f32 / 16.0 - 0.5;
                        let bits = if dtype == DataType::BFloat16 {
                            half::bf16::from_f32(value).to_bits()
                        } else {
                            half::f16::from_f32(value).to_bits()
                        };
                        bits.to_le_bytes()
                    })
                    .collect();
                (vec![width, k], bank)
            };
            let weight = graph.create_named_value("second", dtype, static_shape(shape.clone()));
            if source == Source::Inline {
                graph.set_initializer(
                    weight,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        dtype,
                        shape.clone(),
                        bank.clone(),
                    ))),
                );
            } else {
                graph.add_input(weight);
            }
            let decoded = graph.create_value(DataType::Float32, static_shape([width, k]));
            let rhs = graph.create_value(DataType::Float32, static_shape([k, width]));
            let result =
                graph.create_named_value("z", DataType::Float32, vec![rows, Dim::Static(width)]);
            graph.add_output(result);
            let op = if dtype == DataType::Uint8 {
                "DequantizePacked"
            } else {
                "Cast"
            };
            let mut decode = Node::new(NodeId(0), op, vec![Some(weight)], vec![decoded]);
            if dtype == DataType::Uint8 {
                decode
                    .attributes
                    .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                decode.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![width as i64, k as i64]),
                );
            } else {
                decode
                    .attributes
                    .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
            }
            let transposed = if dtype == DataType::Float32 {
                let target = graph.create_value(DataType::Int64, static_shape([2]));
                let shape_data = [1_i64, k as i64]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect();
                graph.set_initializer(
                    target,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![2],
                        shape_data,
                    ))),
                );
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Reshape",
                    vec![Some(weight), Some(target)],
                    vec![decoded],
                ));
                decoded
            } else {
                graph.insert_node(decode);
                decoded
            };

            graph.insert_node(Node::new(
                NodeId(0),
                "Transpose",
                vec![Some(transposed)],
                vec![rhs],
            ));
            graph.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(input), Some(rhs)],
                vec![result],
            ));
            if swiglu {
                let activated = graph.create_value(DataType::Float32, vec![rows, Dim::Static(n)]);
                let product = graph.create_value(DataType::Float32, vec![rows, Dim::Static(n)]);
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Swish",
                    vec![Some(output)],
                    vec![activated],
                ));
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Mul",
                    vec![Some(activated), Some(result)],
                    vec![product],
                ));

                let down_width = 5;
                let len = down_width * n / 32 * 34;
                let down = graph.create_named_value("down", DataType::Uint8, static_shape([len]));
                graph.add_input(down);
                down_input = Some(Tensor::from_raw(DataType::Uint8, vec![len], &bytes[..len])?);
                let decoded_down =
                    graph.create_value(DataType::Float32, static_shape([down_width, n]));
                let mut decode = Node::new(
                    NodeId(0),
                    "DequantizePacked",
                    vec![Some(down)],
                    vec![decoded_down],
                );
                decode
                    .attributes
                    .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                decode.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![down_width as i64, n as i64]),
                );
                graph.insert_node(decode);
                let rhs = graph.create_value(DataType::Float32, static_shape([n, down_width]));
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Transpose",
                    vec![Some(decoded_down)],
                    vec![rhs],
                ));
                let y = graph.create_named_value(
                    "projected",
                    DataType::Float32,
                    vec![rows, Dim::Static(down_width)],
                );
                graph.insert_node(Node::new(
                    NodeId(0),
                    "MatMul",
                    vec![Some(product), Some(rhs)],
                    vec![y],
                ));
                graph.set_outputs(vec![y]);
            }
            Some(Tensor::from_raw(dtype, shape, &bank)?)
        } else {
            None
        };
        if dtype != DataType::Uint8 {
            let matmul = graph
                .nodes()
                .values()
                .find(|node| node.op_type == "MatMul")
                .unwrap();
            assert!(
                nxrt_ir::packed_matmul::recognize_half(&graph, matmul, &Default::default()).is_ok()
            );
            let mut escaping = graph.clone();
            escaping.add_output(decoded);
            assert!(
                nxrt_ir::packed_matmul::recognize_half(&escaping, matmul, &Default::default())
                    .is_err()
            );
        }
        let store = Arc::new(store);
        let mut reference = InferenceSession::builder()
            .model_graph(graph.clone(), store.clone())
            .execution_provider(cpu.clone())
            .build()?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, store)
            .execution_provider(provider.clone())
            .execution_resources(Arc::new(ExecutionResources::new(domain.clone(), vec![])?))
            .build()?;
        if second.is_some() {
            assert_eq!(
                session.graph().nodes().len(),
                1,
                "siblings must share a plugin partition"
            );
            let node = session
                .graph()
                .nodes()
                .values()
                .next()
                .context("missing plugin node")?;
            let source = nxrt_session::plugin_interop::plugin_shape_graph(node)
                .context("missing plugin source graph")?;
            assert_eq!(source.nodes().len(), if swiglu { 11 } else { 6 });
        }
        let weights = Tensor::from_raw(dtype, weight_shape, &bytes)?;
        for rows in [1, 1, 19, 2, 2] {
            let values = (0..rows * k)
                .map(|index| (index % 23) as f32 / 16.0 - 0.5)
                .collect::<Vec<_>>();
            let x = Tensor::from_f32(&[rows, k], &values)?;
            let mut inputs = vec![("x", &x)];
            if source == Source::Runtime {
                inputs.push(("weights", &weights));
                if let Some(second) = &second {
                    inputs.push(("second", second));
                }
                if let Some(down) = &down_input {
                    inputs.push(("down", down));
                }
            }
            let expected = reference.run(&inputs)?;
            let before = unsafe { runs() };
            let actual = session.run(&inputs)?;
            assert_eq!(
                unsafe { runs() },
                before + expected.len(),
                "packed rewrite did not execute"
            );
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.shape, expected.shape);
                for (index, (actual, expected)) in actual
                    .to_vec_f32()
                    .into_iter()
                    .zip(expected.to_vec_f32())
                    .enumerate()
                {
                    anyhow::ensure!(
                        (actual - expected).abs() <= 0.0002 * expected.abs().max(1.0),
                        "{dtype:?} rows={rows} output[{index}], expected {expected}, got {actual}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift Metal plugin and backend"]
fn packed_matrix_decode_tiles() -> anyhow::Result<()> {
    let _fixture = PACKED_MATRIX_FIXTURES
        .lock()
        .map_err(|_| anyhow::anyhow!("packed matrix fixture lock poisoned"))?;
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the Drift Metal plugin")?,
    );
    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);
    let depth = 512;
    let blocks = depth / 32;
    let row_bytes = blocks * 34;
    // Cross both prefill and resident decode boundaries with a nonempty tail.
    let width = (512 << 20) / row_bytes + 128;
    let mut bytes = Vec::with_capacity(width * row_bytes);
    let code = |column| (column % 17) as i8 - 8;
    for column in 0..width {
        for _ in 0..blocks {
            bytes.extend_from_slice(&half::f16::from_f32(1.0 / 32.0).to_bits().to_le_bytes());
            bytes.extend_from_slice(&[code(column) as u8; 32]);
        }
    }

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let rows = Dim::Symbolic(graph.intern_symbol("projection_rows"));
    let x = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(depth)]);
    let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([bytes.len()]));
    let decoded = graph.create_value(DataType::Float32, static_shape([width, depth]));
    let rhs = graph.create_value(DataType::Float32, static_shape([depth, width]));
    let y = graph.create_named_value("y", DataType::Float32, vec![rows, Dim::Static(width)]);
    graph.add_input(x);
    graph.add_output(y);
    graph.set_initializer(
        packed,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![bytes.len()],
            bytes,
        ))),
    );
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(packed)],
        vec![decoded],
    );
    decode
        .attributes
        .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
    decode.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![width as i64, depth as i64]),
    );
    graph.insert_node(decode);
    graph.insert_node(Node::new(
        NodeId(0),
        "Transpose",
        vec![Some(decoded)],
        vec![rhs],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(rhs)],
        vec![y],
    ));

    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    for (rows, value) in [
        (1, 1.0),
        (1, -1.0),
        (2, 1.0),
        (16, 0.25),
        (17, -0.25),
        (1, 0.5),
    ] {
        let x = Tensor::from_f32(&[rows, depth], &vec![value; rows * depth])?;
        let outputs = session.run(&[("x", &x)])?;
        assert_eq!(outputs[0].shape, [rows, width]);
        for (index, actual) in outputs[0].to_vec_f32().into_iter().enumerate() {
            let expected = value * blocks as f32 * f32::from(code(index % width));
            assert_eq!(actual, expected, "rows={rows} output[{index}]");
        }
    }
    Ok(())
}

fn check_grouped_matmul(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let make = |dtype, route_dtype, dims: [usize; 4], transposed, bias: Option<bool>| {
        let [m, k, n, groups] = dims;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let route_count = Dim::Symbolic(graph.intern_symbol("routes_per_token"));
        let x = graph.create_named_value("x", dtype, static_shape([m, k]));
        let weights = if transposed {
            [groups, n, k]
        } else {
            [groups, k, n]
        };
        let w = graph.create_named_value("w", dtype, static_shape(weights));
        let indices =
            graph.create_named_value("routes", route_dtype, vec![Dim::Static(m), route_count]);
        let y = graph.create_named_value(
            "y",
            dtype,
            vec![Dim::Static(m), route_count, Dim::Static(n)],
        );
        let mut inputs = vec![Some(x), Some(w), Some(indices)];
        for value in [x, w, indices] {
            graph.add_input(value);
        }
        if let Some(present) = bias {
            inputs.push(present.then(|| {
                let id = graph.create_named_value("bias", dtype, static_shape([groups, n]));
                graph.add_input(id);
                id
            }));
        }
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "GroupedMatMul", inputs, vec![y]);
        if transposed {
            node.attributes.insert("transB".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        graph
    };
    let tensor = |dtype, shape: &[usize], values: &[f32]| -> anyhow::Result<Tensor> {
        let data: Vec<_> = match dtype {
            DataType::Float16 => values
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
                .collect(),
            DataType::BFloat16 => values
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
                .collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        Ok(Tensor::from_raw(dtype, shape.to_vec(), &data)?)
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let midpoint = match dtype {
            DataType::Float16 => 2f32.powi(-11),
            DataType::BFloat16 => 2f32.powi(-8),
            _ => 2f32.powi(-24),
        };
        for transposed in [false, true] {
            let (m, k, n, groups) = (2, 2, 5, 3);
            let route_dtype = if transposed {
                DataType::Int64
            } else {
                DataType::Int32
            };
            let b = tensor(
                dtype,
                &[groups, n],
                &[
                    -1., 1., -1., -1., 1., 1., -2., 0., 1., 2., 1., 2., 4., -2., -4.,
                ],
            )?;
            let x_data = [1., 1., 2., -1.];
            let w_data = [
                1., 2., 3., 4., 5., midpoint, 1., 1., 1., 1., 2., 3., 4., 5., 6., 0., 1., 0., 1.,
                0., -1., -2., -3., -4., -5., 1., 1., 1., 1., 1.,
            ];
            let x = tensor(dtype, &[m, k], &x_data)?;
            let weights = if transposed {
                let mut data = Vec::new();
                for g in 0..groups {
                    for col in 0..n {
                        for inner in 0..k {
                            data.push(w_data[(g * k + inner) * n + col]);
                        }
                    }
                }
                tensor(dtype, &[groups, n, k], &data)?
            } else {
                tensor(dtype, &[groups, k, n], &w_data)?
            };
            let mut session = build(make(
                dtype,
                route_dtype,
                [m, k, n, groups],
                transposed,
                Some(true),
            ))?;
            for (slots, ids) in [(2, vec![0i64, 2, 1, 0]), (1, vec![1i64, 2]), (0, vec![])] {
                let indices = if route_dtype == DataType::Int64 {
                    Tensor::from_i64(&[m, slots], &ids)?
                } else {
                    let routes = ids
                        .iter()
                        .flat_map(|&g| (g as i32).to_le_bytes())
                        .collect::<Vec<_>>();
                    Tensor::from_raw(route_dtype, vec![m, slots], &routes)?
                };
                let result = session.run(&[
                    ("x", &x),
                    ("w", &weights),
                    ("routes", &indices),
                    ("bias", &b),
                ])?;
                let bis = [
                    -1., 1., -1., -1., 1., 1., -2., 0., 1., 2., 1., 2., 4., -2., -4.,
                ];
                let round = |v| match dtype {
                    DataType::Float16 => half::f16::from_f32(v).to_f32(),
                    DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
                    _ => v,
                };
                let mut expected = Vec::new();
                for (route, &group) in ids.iter().enumerate() {
                    let token = route / slots;
                    let group = group as usize;
                    for col in 0..n {
                        let sum = (0..k)
                            .map(|j| x_data[token * k + j] * w_data[(group * k + j) * n + col])
                            .sum::<f32>();
                        expected.push(round(sum) + bis[group * n + col]);
                    }
                }
                let want = tensor(dtype, &[m, slots, n], &expected)?;
                assert_eq!(result[0].shape, [m, slots, n]);
                assert_eq!(
                    result[0].as_bytes(),
                    want.as_bytes(),
                    "{dtype:?} {transposed} {slots}"
                );
            }
            if transposed {
                for bad in [-1, groups as i64, 1i64 << 32] {
                    let indices = Tensor::from_i64(&[m, 1], &[bad, 0])?;
                    // An execution error retires the plugin workspace lane.
                    let mut invalid = build(make(
                        dtype,
                        route_dtype,
                        [m, k, n, groups],
                        transposed,
                        Some(true),
                    ))?;
                    let error = invalid
                        .run(&[
                            ("x", &x),
                            ("w", &weights),
                            ("routes", &indices),
                            ("bias", &b),
                        ])
                        .unwrap_err();
                    assert!(
                        format!("{error:#}").contains(&format!("group_indices[0] is {bad}")),
                        "{error:#}"
                    );
                }
            }
        }
    }
    for bias in [None, Some(false), Some(true)] {
        let x = tensor(DataType::Float32, &[2, 0], &[])?;
        let w = tensor(DataType::Float32, &[2, 0, 3], &[])?;
        let indices = Tensor::from_i64(&[2, 1], &[1, 0])?;
        let b = Tensor::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.])?;
        let mut session = build(make(
            DataType::Float32,
            DataType::Int64,
            [2, 0, 3, 2],
            false,
            bias,
        ))?;
        let mut feeds = vec![("x", &x), ("w", &w), ("routes", &indices)];
        if bias == Some(true) {
            feeds.push(("bias", &b));
        }
        let result = session.run(&feeds)?;
        assert_eq!(
            result[0].to_vec_f32(),
            if bias == Some(true) {
                [4., 5., 6., 1., 2., 3.]
            } else {
                [0.; 6]
            }
        );
    }
    let x = tensor(DataType::Float32, &[1, 2], &[1., 1.])?;
    let w = tensor(DataType::Float32, &[1, 2, 0], &[])?;
    let indices = Tensor::from_i64(&[1, 1], &[1])?;
    let mut session = build(make(
        DataType::Float32,
        DataType::Int64,
        [1, 2, 0, 1],
        false,
        None,
    ))?;
    let error = session
        .run(&[("x", &x), ("w", &w), ("routes", &indices)])
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("group_indices[0] is 1"),
        "{error:#}"
    );
    println!(
        "PASS: strict GroupedMatMul route replay, both layouts, packed rounding and empty operands"
    );
    Ok(())
}

fn check_log_cum_sum_exp(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let graph = |dtype, rank: usize, axis: Option<i64>| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let shape: Vec<_> = (0..rank)
            .map(|i| Dim::Symbolic(graph.intern_symbol(&format!("scan_dim_{i}"))))
            .collect();
        let x = graph.create_named_value("x", dtype, shape.clone());
        let y = graph.create_named_value("y", dtype, shape);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "LogCumSumExp", vec![Some(x)], vec![y]);
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        graph.insert_node(node);
        graph
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let round = |x| match dtype {
            DataType::Float16 => half::f16::from_f32(x).to_f32(),
            DataType::BFloat16 => half::bf16::from_f32(x).to_f32(),
            _ => x,
        };
        let verify = |session: &mut InferenceSession,
                      shape: &[usize],
                      axis: usize,
                      data: &[f32]|
         -> anyhow::Result<()> {
            let raw: Vec<_> = match dtype {
                DataType::Float16 => data
                    .iter()
                    .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
                    .collect(),
                DataType::BFloat16 => data
                    .iter()
                    .flat_map(|&x| half::bf16::from_f32(x).to_bits().to_le_bytes())
                    .collect(),
                _ => data.iter().flat_map(|x| x.to_le_bytes()).collect(),
            };
            let input = Tensor::from_raw(dtype, shape.to_vec(), &raw)?;
            let outputs = session.run(&[("x", &input)])?;
            let output = &outputs[0];
            assert_eq!(output.dtype, dtype);
            assert_eq!(output.shape, shape);
            if shape[axis] == 1 {
                assert_eq!(output.as_bytes(), raw);
            }
            let actual = if dtype == DataType::Float32 {
                output.to_vec_f32()
            } else {
                output
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|bytes| {
                        let bits = u16::from_le_bytes(bytes.try_into().unwrap());
                        if dtype == DataType::Float16 {
                            half::f16::from_bits(bits).to_f32()
                        } else {
                            half::bf16::from_bits(bits).to_f32()
                        }
                    })
                    .collect()
            };
            let stride = shape[axis + 1..].iter().product::<usize>();
            let reference_data: Vec<_> =
                data.iter().map(|&value| f64::from(round(value))).collect();
            for (i, &output) in actual.iter().enumerate() {
                let first = i - (i / stride % shape[axis]) * stride;
                let prefix = (first..=i).step_by(stride).map(|j| reference_data[j]);
                let maximum = prefix.clone().fold(f64::NEG_INFINITY, f64::max);
                let expected = if prefix.clone().any(f64::is_nan) {
                    f32::NAN
                } else if maximum.is_infinite() {
                    maximum as f32
                } else {
                    // Evaluate a separate FP64 reference using each entire prefix.
                    let mut values = prefix.collect::<Vec<_>>();
                    let argmax = values.iter().position(|&value| value == maximum).unwrap();
                    values.swap_remove(argmax);
                    round(
                        (maximum
                            + values
                                .into_iter()
                                .map(|value| (value - maximum).exp())
                                .sum::<f64>()
                                .ln_1p()) as f32,
                    )
                };
                if expected.is_nan() {
                    assert!(output.is_nan(), "{dtype:?} {shape:?} {axis} {i}: {output}");
                } else if expected.is_infinite() || expected == 0.0 {
                    assert_eq!(output, expected, "{dtype:?} {shape:?} {axis} {i}");
                } else {
                    let tolerance = match dtype {
                        DataType::Float16 => 0.001,
                        DataType::BFloat16 => 0.008,
                        _ => 0.000004,
                    };
                    assert!(
                        (output - expected).abs() <= tolerance * expected.abs(),
                        "{dtype:?} {shape:?} {axis} {i}: {output} != {expected}"
                    );
                }
            }
            Ok(())
        };
        let mut default = build(graph(dtype, 1, None))?;
        verify(
            &mut default,
            &[9],
            0,
            &[-200., -100., 100., 0., 99.5, 100.125, 90., 101., 100.5],
        )?;
        verify(&mut default, &[2], 0, &[-15., 0.])?;
        verify(&mut default, &[2049], 0, &vec![0.; 2049])?;
        verify(&mut default, &[1], 0, &[1.75])?;
        verify(&mut default, &[0], 0, &[])?;

        if dtype == DataType::Float32 {
            let large = 1e8f32;
            let input = Tensor::from_f32(&[2049], &vec![large; 2049])?;
            let output = default.run(&[("x", &input)])?;
            let actual = output[0].to_vec_f32();
            assert_eq!(actual[2048], (f64::from(large) + 2049f64.ln()) as f32);
            assert!(actual[2048] > large);
        }

        let mut strided = build(graph(dtype, 3, Some(-2)))?;
        let values: Vec<_> = (1..=30).map(|value| (value as f32).ln()).collect();
        verify(&mut strided, &[2, 5, 3], 1, &values)?;
        verify(&mut strided, &[2, 0, 3], 1, &[])?;

        let mut special = build(graph(dtype, 2, Some(-1)))?;
        const INF: f32 = f32::INFINITY;
        const NINF: f32 = f32::NEG_INFINITY;
        const NAN: f32 = f32::NAN;
        verify(&mut special, &[4, 1], 1, &[-0., NAN, NINF, INF])?;
        verify(
            &mut special,
            &[5, 4],
            1,
            &[
                NINF, NINF, NINF, NINF, NINF, 0., INF, NINF, 0., INF, INF, 1., 0., NAN, INF, NINF,
                INF, NINF, NAN, 0.,
            ],
        )?;
    }
    println!(
        "PASS: strict LogCumSumExp stable GPU prefixes, dynamic axes, packed floats and IEEE boundaries"
    );
    Ok(())
}

fn check_stable_unary(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let values = [
        -0.0,
        0.0,
        1.0e-8,
        -1.0e-8,
        0.001,
        -0.001,
        0.0625,
        0.5,
        -0.5,
        -1.0,
        -2.0,
        4.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for op in ["Expm1", "Log1p"] {
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let encode = |values: &[f32]| -> Vec<u8> {
                match dtype {
                    DataType::Float32 => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    DataType::Float16 => values
                        .iter()
                        .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
                        .collect(),
                    DataType::BFloat16 => values
                        .iter()
                        .flat_map(|&x| half::bf16::from_f32(x).to_bits().to_le_bytes())
                        .collect(),
                    _ => unreachable!(),
                }
            };
            let decode = |bytes: &[u8]| -> Vec<f32> {
                match dtype {
                    DataType::Float32 => bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                    DataType::Float16 | DataType::BFloat16 => bytes
                        .chunks_exact(2)
                        .map(|b| {
                            let bits = u16::from_le_bytes(b.try_into().unwrap());
                            if dtype == DataType::Float16 {
                                half::f16::from_bits(bits).to_f32()
                            } else {
                                half::bf16::from_bits(bits).to_f32()
                            }
                        })
                        .collect(),
                    _ => unreachable!(),
                }
            };
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 29);
            let x = graph.create_named_value("x", dtype, static_shape([values.len()]));
            let y = graph.create_named_value("y", dtype, static_shape([values.len()]));
            graph.add_input(x);
            graph.add_output(y);
            graph.insert_node(Node::new(NodeId(0), op, vec![Some(x)], vec![y]));
            let mut session = build(graph)?;
            let bytes = encode(&values);
            let tensor = Tensor::from_raw(dtype, vec![values.len()], &bytes)?;
            let output = session.run(&[("x", &tensor)])?;
            let actual = decode(output[0].as_bytes());
            let expected = decode(&bytes)
                .into_iter()
                .map(|x| {
                    let x = f64::from(x);
                    (if op == "Expm1" { x.exp_m1() } else { x.ln_1p() }) as f32
                })
                .collect::<Vec<_>>();
            for (&actual, expected) in actual.iter().zip(decode(&encode(&expected))) {
                let tolerance = match dtype {
                    DataType::Float32 => 0.000003,
                    DataType::Float16 => 0.001,
                    _ => 0.008,
                };
                anyhow::ensure!(
                    if expected.is_nan() {
                        actual.is_nan()
                    } else if expected == 0.0 || expected.is_infinite() {
                        actual.to_bits() == expected.to_bits()
                    } else {
                        (actual - expected).abs() <= tolerance * expected.abs()
                    },
                    "{op} {dtype:?}: got {actual:?}, expected {expected:?}"
                );
            }
        }
    }
    println!("PASS: strict stable Expm1 and Log1p preserve small values and IEEE boundaries");
    Ok(())
}

fn check_unary_math(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    region_count: impl Fn() -> usize,
) -> anyhow::Result<()> {
    let ops = [
        ("Abs", f32::abs as fn(f32) -> f32),
        ("Exp", f32::exp),
        ("Log", f32::ln),
        ("Tanh", f32::tanh),
        ("Ceil", f32::ceil),
        ("Floor", f32::floor),
        ("Relu", |x| x.max(0.0)),
        ("HardSwish", |x| x * (x / 6.0 + 0.5).clamp(0.0, 1.0)),
        ("Sign", |x| if x == 0.0 { 0.0 } else { x.signum() }),
        ("Mish", |x| x * x.exp().ln_1p().tanh()),
        ("Reciprocal", f32::recip),
        ("Softsign", |x| x / (1.0 + x.abs())),
        ("Tan", f32::tan),
        ("Sinh", f32::sinh),
        ("Cosh", f32::cosh),
        ("Atan", f32::atan),
        ("Asinh", f32::asinh),
        ("Asin", f32::asin),
        ("Acos", f32::acos),
        ("Erf", |x| {
            if x.is_infinite() {
                x.signum()
            } else if x.abs() == 1.0 {
                x.signum() * 0.8427008
            } else {
                x * std::f32::consts::FRAC_2_SQRT_PI
            }
        }),
        ("Acosh", f32::acosh),
        ("Atanh", f32::atanh),
        ("Round", f32::round_ties_even),
        ("Softplus", |x| x.max(0.0) + (-x.abs()).exp().ln_1p()),
        ("Gelu", |x| {
            let gate = match x.abs() as u32 {
                0 => 0.0,
                1 => 0.6826895,
                _ => 0.9544997,
            };
            x * (1.0 + x.signum() * gate) * 0.5
        }),
        ("GeluTanh", |x| {
            0.5 * x * (1.0 + (0.7978846 * (x + 0.044715 * x.powi(3))).tanh())
        }),
    ];
    for (op, reference) in ops {
        let values = if op == "Log" {
            [0.0, -0.0, -1.0, 0.125, f32::INFINITY]
        } else if matches!(op, "Asin" | "Acos") {
            [-1., -0.5, -0., 1., 1.5]
        } else if op == "Erf" {
            [f32::NEG_INFINITY, -1., -0., 0.0001, 1.]
        } else if op == "Acosh" {
            [0.5, 1., 2., f32::MAX, f32::INFINITY]
        } else if op == "Atanh" {
            [-1., -0.25, -0., 1., 1.1]
        } else if op == "Round" {
            [-3.5, -0.5, 0.5, 1.5, 2.5]
        } else if op == "Softplus" {
            [-100., -10., 0., 10., 100.]
        } else if matches!(op, "Gelu" | "GeluTanh") {
            [-2., -1., 0., 1., 2.]
        } else {
            [-3.25, -0.5, 0.0, 0.25, 2.75]
        };
        let data = Tensor::from_f32(&[1, 5], &values)?;
        for fused in [false, true] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 20);
            let mut value =
                |name| graph.create_named_value(name, DataType::Float32, static_shape([1, 5]));
            let (input, unary, result) = (value("input"), value("unary"), value("result"));
            graph.add_input(input);
            graph.add_output(unary);
            let mut node = Node::new(
                NodeId(0),
                if op == "GeluTanh" { "Gelu" } else { op },
                vec![Some(input)],
                vec![unary],
            );
            if op == "GeluTanh" {
                node.attributes
                    .insert("approximate".into(), Attribute::String("tanh".into()));
            }
            graph.insert_node(node);
            if fused {
                graph.add_output(result);
                graph.insert_node(Node::new(NodeId(1), "Neg", vec![Some(unary)], vec![result]));
            }
            let before = region_count();
            let actual = build(graph)?.run(&[("input", &data)])?;
            anyhow::ensure!(
                region_count() == before + usize::from(fused),
                "Drift {op} with fused={fused} selected the wrong compilation path"
            );
            for (index, output) in actual.iter().enumerate() {
                for (x, produced) in values.into_iter().zip(output.to_vec_f32()) {
                    let expected = reference(x);
                    let expected = if index == 0 { expected } else { -expected };
                    if op == "Round" {
                        anyhow::ensure!(
                            produced.to_bits() == expected.to_bits(),
                            "strict round-to-even changed the value or its zero sign for {x}"
                        );
                    }
                    anyhow::ensure!(
                        produced == expected
                            || (produced.is_nan() && expected.is_nan())
                            || (produced - expected).abs() <= 2e-5,
                        "Drift {op} with fused={fused}, output {index}, input {x}: expected {expected}, got {produced}"
                    );
                }
            }
        }
        println!("PASS: strict FP32 {op} as a standalone kernel and within a region");
    }
    Ok(())
}

fn check_scatter_nd(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let shape = [2, 2, 3];
    let data: Vec<f32> = (0..12).map(|value| value as f32 + 1.).collect();
    let data_tensor = Tensor::from_f32(&shape, &data)?;
    for (opset, dtype, reduction) in [
        (18, DataType::Int64, "none"),
        (18, DataType::Int64, "add"),
        (29, DataType::Int32, "max"),
    ] {
        let indices_shape = [3, 2];
        let updates_shape = [3, 3];
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let i = graph.create_named_value("i", dtype, static_shape(indices_shape));
        let u = graph.create_named_value("u", DataType::Float32, static_shape(updates_shape));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        for input in [x, i, u] {
            graph.add_input(input);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "ScatterND",
            vec![Some(x), Some(i), Some(u)],
            vec![y],
        );
        node.attributes
            .insert("reduction".into(), Attribute::String(reduction.into()));
        graph.insert_node(node);
        let mut session = build(graph)?;
        let changes = [21., -2., 23., 31., 32., -4., 3., 42., 43.];
        let updates = Tensor::from_f32(&updates_shape, &changes)?;
        for coordinates in [[0_i32, -1, 1, 0, 0, 1], [1, 1, 1, 1, -1, 0]] {
            let index = if dtype == DataType::Int64 {
                Tensor::from_i64(&indices_shape, &coordinates.map(i64::from))?
            } else {
                let raw = coordinates.map(i32::to_le_bytes).concat();
                Tensor::from_raw(dtype, indices_shape.to_vec(), &raw)?
            };
            let mut expected = data.clone();
            for (coords, updates) in coordinates.chunks_exact(2).zip(changes.chunks_exact(3)) {
                let offset = (coords[0].rem_euclid(2) * 2 + coords[1].rem_euclid(2)) as usize * 3;
                for (i, &update) in updates.iter().enumerate() {
                    let value = &mut expected[offset + i];
                    *value = match reduction {
                        "add" => *value + update,
                        "max" => value.max(update),
                        _ => update,
                    };
                }
            }
            let result = session.run(&[("x", &data_tensor), ("i", &index), ("u", &updates)])?;
            anyhow::ensure!(
                result[0].shape == shape && result[0].to_vec_f32() == expected,
                "strict ScatterND-{opset} {reduction}: expected {expected:?}, got {:?}",
                result[0].to_vec_f32()
            );
        }
        println!("PASS: strict FP32 ScatterND-{opset} {reduction} with {dtype:?} slice indices");
    }
    Ok(())
}

fn check_scatter_elements(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let x_shape = [2, 3, 2];
    let update_shape = [1, 3, 2];
    let values = [
        2.,
        3.,
        5.,
        7.,
        11.,
        -0.,
        17.,
        19.,
        23.,
        29.,
        f32::from_bits(0x7fc0_001f),
        37.,
    ];
    let delta = [-2., 0.5, -3., 4., f32::NAN, -2.];
    let data = Tensor::from_f32(&x_shape, &values)?;
    let update = Tensor::from_f32(&update_shape, &delta)?;
    for reduction in ["none", "add", "mul", "max", "min"] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(x_shape));
        let idx = graph.create_named_value("index", DataType::Int64, static_shape(update_shape));
        let src =
            graph.create_named_value("updates", DataType::Float32, static_shape(update_shape));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(x_shape));
        for input in [x, idx, src] {
            graph.add_input(input);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "ScatterElements",
            vec![Some(x), Some(idx), Some(src)],
            vec![y],
        );
        node.attributes.insert("axis".into(), Attribute::Int(-2));
        node.attributes
            .insert("reduction".into(), Attribute::String(reduction.into()));
        graph.insert_node(node);
        let mut session = build(graph)?;
        for indices in [[-1, 0, 2, 0, 1, 1], [0, 1, 0, 2, 0, 1]] {
            let index = Tensor::from_i64(&update_shape, &indices)?;
            let result = session.run(&[("x", &data), ("index", &index), ("updates", &update)])?;
            let mut expected = values;
            for (i, (index, delta)) in indices.into_iter().zip(delta).enumerate() {
                let target = index.rem_euclid(3) as usize * 2 + i % 2;
                let old = expected[target];
                expected[target] = match reduction {
                    "add" => old + delta,
                    "mul" => old * delta,
                    "max" | "min" if old.is_nan() || delta.is_nan() => f32::NAN,
                    "max" => old.max(delta),
                    "min" => old.min(delta),
                    _ => delta,
                };
            }
            let actual = result[0].to_vec_f32();
            anyhow::ensure!(
                result[0].shape == x_shape
                    && actual.len() == expected.len()
                    && actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())),
                "strict ScatterElements {reduction} expected {expected:?}, got {actual:?}"
            );
            anyhow::ensure!(
                actual[10].to_bits() == values[10].to_bits(),
                "ScatterElements changed untouched payload"
            );
        }
        let invalid = Tensor::from_i64(&update_shape, &[3, 0, 2, 0, 1, 1])?;
        let error = session
            .run(&[("x", &data), ("index", &invalid), ("updates", &update)])
            .unwrap_err();
        anyhow::ensure!(
            error.to_string().contains("outside"),
            "unexpected ScatterElements bounds error: {error:#}"
        );
        println!(
            "PASS: strict FP32 ScatterElements reduction={reduction} with ordered repeated updates"
        );
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let shape = [4101];
    let updates_shape = [4];
    let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
    let idx = graph.create_named_value("index", DataType::Int64, static_shape(updates_shape));
    let src = graph.create_named_value("updates", DataType::Float32, static_shape(updates_shape));
    let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
    for input in [x, idx, src] {
        graph.add_input(input);
    }
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(x), Some(idx), Some(src)],
        vec![y],
    );
    node.attributes
        .insert("reduction".into(), Attribute::String("add".into()));
    graph.insert_node(node);
    let initial = vec![-0.0_f32; shape[0]];
    let data = Tensor::from_f32(&shape, &initial)?;
    let indices = Tensor::from_i64(&updates_shape, &[-1, -1, -1, 0])?;
    let updates = Tensor::from_f32(&updates_shape, &[1e20, -1e20, 3., 11.])?;
    let result = build(graph)?.run(&[("x", &data), ("index", &indices), ("updates", &updates)])?;
    let mut expected = initial;
    expected[0] = 11.;
    expected[shape[0] - 1] = 3.;
    let expected = Tensor::from_f32(&shape, &expected)?;
    anyhow::ensure!(
        result[0].shape == shape && result[0].as_bytes() == expected.as_bytes(),
        "strict ScatterElements changed update order or untouched bits across grid rows"
    );
    println!("PASS: strict ScatterElements preserves ordered updates across grid rows");
    Ok(())
}

fn check_scatter_words(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (op, opset, dtype, update_shape, add) in [
        ("Scatter", 9, DataType::Int64, [2, 1], false),
        ("Scatter", 11, DataType::Int64, [2, 1], false),
        ("ScatterElements", 18, DataType::Int64, [3, 1], false),
        ("ScatterElements", 18, DataType::Int64, [3, 1], true),
        ("ScatterND", 18, DataType::Complex128, [3, 2], false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let shape = [2, 2];
        let index_shape = [update_shape[0], 1];
        let x = graph.create_named_value("data", dtype, static_shape(shape));
        let shape_for = |shape: [usize; 2]| {
            if op == "ScatterElements" {
                vec![
                    nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)),
                    nxrt_ir::Dim::Static(shape[1]),
                ]
            } else {
                static_shape(shape)
            }
        };
        let i = graph.create_named_value("indices", DataType::Int64, shape_for(index_shape));
        let u = graph.create_named_value("updates", dtype, shape_for(update_shape));
        let y = graph.create_named_value("output", dtype, static_shape(shape));
        for id in [x, i, u] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(x), Some(i), Some(u)], vec![y]);
        if add {
            node.attributes
                .insert("reduction".into(), Attribute::String(b"add".to_vec()));
        }
        graph.insert_node(node);

        let width = dtype.byte_size();
        let initial: Vec<_> = (0..4 * width).map(|n| (29 * n + 9) as u8).collect();
        let columns = update_shape[1];
        let changes: Vec<_> = (0..update_shape[0] * columns * width)
            .map(|n| (43 * n + 17) as u8)
            .collect();
        let data = Tensor::from_raw(dtype, shape.to_vec(), &initial)?;
        let index = Tensor::from_i64(&index_shape, &[1, 0, 1][..index_shape[0]])?;
        let updates = Tensor::from_raw(dtype, update_shape.to_vec(), &changes)?;
        let mut expected = initial;
        for (source, row) in [1, 0, 1].into_iter().take(index_shape[0]).enumerate() {
            let bytes = columns * width;
            let target = row * 2 * width;
            let update = &changes[source * bytes..(source + 1) * bytes];
            let output = &mut expected[target..target + bytes];
            if add {
                let lhs = u64::from_le_bytes(output.try_into().unwrap());
                let rhs = u64::from_le_bytes(update.try_into().unwrap());
                output.copy_from_slice(&lhs.wrapping_add(rhs).to_le_bytes());
            } else {
                output.copy_from_slice(update);
            }
        }
        let output =
            build(graph)?.run(&[("data", &data), ("indices", &index), ("updates", &updates)])?;
        anyhow::ensure!(
            output[0].shape == shape
                && output[0].dtype == dtype
                && output[0].as_bytes() == expected,
            "{op} changed {dtype:?} payloads or update order"
        );
        println!("PASS: strict {op}-{opset} updates complete {dtype:?} elements (add={add})");
    }
    Ok(())
}

fn check_tensor_scatter(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let cache_shape = [2, 2, 3, 2];
    let update_shape = [2, 2, 2, 2];
    let cache = Tensor::from_f32(&cache_shape, &[0.0; 24])?;
    let values: Vec<_> = (1..=16).map(|value| value as f32).collect();
    let update = Tensor::from_f32(&update_shape, &values)?;
    for (mode, starts, expected_starts) in [
        ("linear", None, [0, 0]),
        ("linear", Some([0, 1]), [0, 1]),
        ("circular", Some([2, i64::MAX]), [2, 1]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let past = graph.create_named_value("cache", DataType::Float32, static_shape(cache_shape));
        let new = graph.create_named_value("update", DataType::Float32, static_shape(update_shape));
        let present =
            graph.create_named_value("present", DataType::Float32, static_shape(cache_shape));
        graph.add_input(past);
        graph.add_input(new);
        graph.add_output(present);
        let mut ports = vec![Some(past), Some(new)];
        if starts.is_some() {
            let indices = graph.create_named_value("starts", DataType::Int64, static_shape([2]));
            graph.add_input(indices);
            ports.push(Some(indices));
        }
        let mut node = Node::new(NodeId(0), "TensorScatter", ports, vec![present]);
        node.attributes
            .insert("mode".into(), Attribute::String(mode.into()));
        graph.insert_node(node);
        let mut session = build(graph)?;
        let starts_tensor = match starts {
            Some(values) => Some(Tensor::from_i64(&[2], &values)?),
            None => None,
        };
        let mut inputs = vec![("cache", &cache), ("update", &update)];
        if let Some(indices) = &starts_tensor {
            inputs.push(("starts", indices));
        }
        let result = session.run(&inputs).with_context(|| {
            format!("strict TensorScatter mode={mode} rejected valid starts {starts:?}")
        })?;
        let mut expected = [0.0; 24];
        for (batch, start) in expected_starts.into_iter().enumerate() {
            for head in 0..2 {
                for step in 0..2 {
                    let source = (batch * 2 + head) * 4 + step * 2;
                    let target = (batch * 2 + head) * 6 + ((start + step) % 3) * 2;
                    expected[target..target + 2].copy_from_slice(&values[source..source + 2]);
                }
            }
        }
        anyhow::ensure!(
            result[0].shape == cache_shape && result[0].to_vec_f32() == expected,
            "TensorScatter {mode} changed the batch, head or sequence layout"
        );
        if starts.is_some() {
            let (slot, index) = if mode == "linear" {
                (1, i64::MAX)
            } else {
                (0, -1)
            };
            let mut invalid = [0; 2];
            invalid[slot] = index;
            let invalid = Tensor::from_i64(&[2], &invalid)?;
            let error = session
                .run(&[("cache", &cache), ("update", &update), ("starts", &invalid)])
                .unwrap_err();
            anyhow::ensure!(
                error
                    .to_string()
                    .contains(&format!("write_indices[{slot}]={index}")),
                "strict TensorScatter mode={mode} lost the offending write index: {error}"
            );
        }
        println!(
            "PASS: strict TensorScatter mode={mode}, explicit indices={}",
            starts.is_some()
        );
    }
    Ok(())
}

fn check_compress(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let shape = [2, 3, 2];
    for (axis, dtype, cond_len) in [(Some(-2), DataType::Float32, 4), (None, DataType::Int64, 5)] {
        let width = dtype.byte_size();
        let bytes: Vec<_> = (0..12 * width).map(|i| (i * 113 + 5) as u8).collect();
        let data = Tensor::from_raw(dtype, shape.to_vec(), &bytes)?;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let n = nxrt_ir::Dim::Symbolic(graph.intern_symbol("selected"));
        let output_shape = if axis.is_some() {
            vec![nxrt_ir::Dim::Static(2), n, nxrt_ir::Dim::Static(2)]
        } else {
            vec![n]
        };
        let x = graph.create_named_value("x", dtype, static_shape(shape));
        let condition =
            graph.create_named_value("condition", DataType::Bool, static_shape([cond_len]));
        let y = graph.create_named_value("y", dtype, output_shape);
        graph.add_input(x);
        graph.add_input(condition);
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "Compress",
            vec![Some(x), Some(condition)],
            vec![y],
        );
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        for mask in [[1, 0, 1, 1, 0], [0, 1, 1, 0, 1], [1, 0, 0, 0, 0], [0; 5]] {
            let condition = Tensor::from_raw(DataType::Bool, vec![cond_len], &mask[..cond_len])?;
            let result = session.run(&[("x", &data), ("condition", &condition)])?;
            let (outer, rows, inner) = if axis.is_some() {
                (2, 3, 2)
            } else {
                (1, 12, 1)
            };
            let selected: Vec<_> = mask[..cond_len.min(rows)]
                .iter()
                .enumerate()
                .filter_map(|(index, &flag)| (flag != 0).then_some(index))
                .collect();
            let mut expected = Vec::new();
            for prefix in 0..outer {
                for &index in &selected {
                    let start = (prefix * rows + index) * inner * width;
                    expected.extend_from_slice(&bytes[start..start + inner * width]);
                }
            }
            let expected_shape = if axis.is_some() {
                vec![2, selected.len(), 2]
            } else {
                vec![selected.len()]
            };
            anyhow::ensure!(
                result[0].shape == expected_shape
                    && result[0].dtype == dtype
                    && result[0].as_bytes() == expected,
                "strict {dtype:?} Compress axis={axis:?}, mask={mask:?} returned the wrong shape or bytes"
            );
        }
        println!("PASS: strict {dtype:?} Compress with runtime selection on axis={axis:?}");
    }
    Ok(())
}

fn check_dropout(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (opset, dtype, mask, count) in [
        (13, DataType::Float16, true, 5),
        (13, DataType::Float16, true, 16_389),
        (22, DataType::Float8E4M3FN, false, 5),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", dtype, static_shape([count]));
        let ratio = graph.create_named_value("ratio", DataType::Float32, vec![]);
        let training = graph.create_named_value("train", DataType::Bool, vec![]);
        let y = graph.create_named_value("y", dtype, static_shape([count]));
        let all_true = graph.create_named_value("mask", DataType::Bool, static_shape([count]));
        for input in [x, ratio, training] {
            graph.add_input(input);
        }
        graph.add_output(y);
        let mut outputs = vec![Some(y)];
        if mask {
            graph.add_output(all_true);
            outputs.push(Some(all_true));
        } else {
            outputs.push(None);
        }
        graph.insert_node(Node::new_with_output_slots(
            NodeId(0),
            "Dropout",
            vec![Some(x), Some(ratio), Some(training)],
            outputs,
        ));
        let mut session = build(graph)?;
        let raw: Vec<_> = [0, 0x80, 0x11, 0x7e, 0xfc, 0x7c, 0x55, 0xaa, 1, 0]
            .into_iter()
            .cycle()
            .take(count * dtype.byte_size())
            .collect();
        let data = Tensor::from_raw(dtype, vec![count], &raw)?;
        for (training, ratio) in [(0, f32::NAN), (1, -0.0)] {
            let train = Tensor::from_raw(DataType::Bool, vec![], &[training])?;
            let ratio = Tensor::from_f32(&[], &[ratio])?;
            let actual = session.run(&[("x", &data), ("ratio", &ratio), ("train", &train)])?;
            anyhow::ensure!(
                actual[0].dtype == dtype && actual[0].as_bytes() == raw,
                "Dropout changed {dtype:?} payload"
            );
            if mask {
                anyhow::ensure!(
                    actual[1].dtype == DataType::Bool
                        && actual[1].shape == [count]
                        && actual[1].as_bytes().iter().all(|&byte| byte == 1),
                    "Dropout mask is not all true"
                );
            }
        }
        let train = Tensor::from_raw(DataType::Bool, vec![], &[1])?;
        let ratio = Tensor::from_f32(&[], &[0.25])?;
        let error = session
            .run(&[("x", &data), ("ratio", &ratio), ("train", &train)])
            .unwrap_err();
        anyhow::ensure!(
            error.to_string().contains("non-zero training dropout"),
            "unexpected Dropout error: {error:#}"
        );
        println!(
            "PASS: strict Dropout-{opset} with {dtype:?}, evaluation and zero training ratio, mask={mask}, elements={count}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_shape_metadata() -> anyhow::Result<()> {
    check_shape_metadata(strict_test_builder()?)
}

fn check_shape_metadata(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let batch = nxrt_ir::Dim::Symbolic(graph.intern_symbol("batch"));
    let length = nxrt_ir::Dim::Symbolic(graph.intern_symbol("length"));
    let x = graph.create_named_value(
        "x",
        DataType::Float32,
        vec![batch, length, nxrt_ir::Dim::Static(3)],
    );
    let dims = graph.create_named_value("dims", DataType::Int64, static_shape([2]));
    let size = graph.create_named_value("size", DataType::Int64, vec![]);
    graph.add_input(x);
    graph.add_output(dims);
    graph.add_output(size);
    let mut shape = Node::new(NodeId(0), "Shape", vec![Some(x)], vec![dims]);
    shape.attributes.insert("start".into(), Attribute::Int(-3));
    shape.attributes.insert("end".into(), Attribute::Int(-1));
    graph.insert_node(shape);
    graph.insert_node(Node::new(NodeId(1), "Size", vec![Some(x)], vec![size]));
    let mut session = build(graph)?;
    for (batch, length) in [(2, 4), (1, 7), (0, 5)] {
        let count = batch * length * 3;
        let x = Tensor::from_f32(&[batch, length, 3], &vec![f32::NAN; count])?;
        let result = session.run(&[("x", &x)])?;
        anyhow::ensure!(
            result[0].shape == [2]
                && result[0].as_bytes()
                    == [batch as i64, length as i64].map(i64::to_le_bytes).concat(),
            "strict Shape returned incorrect dimension metadata for [{batch}, {length}, 3]"
        );
        anyhow::ensure!(
            result[1].shape.is_empty() && result[1].as_bytes() == (count as i64).to_le_bytes(),
            "strict Size returned incorrect element count for [{batch}, {length}, 3]"
        );
    }
    println!("PASS: strict Shape and Size use runtime tensor metadata including an empty input");
    Ok(())
}

fn check_eye_like(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let shape = [3, 5];
    let matrix = Tensor::from_f32(&shape, &[f32::NAN; 15])?;
    for (dtype, diagonal, pattern) in [
        (None, 0, u64::from(1.0_f32.to_bits())),
        (Some(DataType::Bool), -1, 1),
        (Some(DataType::Float16), 1, 0x3c00),
        (Some(DataType::BFloat16), 2, 0x3f80),
        (Some(DataType::Int32), i64::MIN, 1),
        (Some(DataType::Float64), 0, 1.0_f64.to_bits()),
        (Some(DataType::Uint64), i64::MAX, 1),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 22);
        let output_type = dtype.unwrap_or(DataType::Float32);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let y = graph.create_named_value("y", output_type, static_shape(shape));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "EyeLike", vec![Some(x)], vec![y]);
        if let Some(dtype) = dtype {
            node.attributes
                .insert("dtype".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        }
        if diagonal != 0 {
            node.attributes.insert("k".into(), Attribute::Int(diagonal));
        }
        graph.insert_node(node);
        let result = build(graph)?.run(&[("x", &matrix)])?;
        let width = output_type.byte_size();
        let expected: Vec<_> = (0..15_i64)
            .flat_map(|i| {
                let bits = if i % 5 - i / 5 == diagonal {
                    pattern
                } else {
                    0
                };
                bits.to_le_bytes().into_iter().take(width)
            })
            .collect();
        anyhow::ensure!(
            result[0].dtype == output_type
                && result[0].shape == shape
                && result[0].as_bytes() == expected,
            "strict EyeLike {output_type:?}, diagonal={diagonal}, returned {:?}",
            result[0].as_bytes()
        );
        println!("PASS: strict EyeLike {output_type:?} diagonal={diagonal}");
    }
    Ok(())
}

fn check_high_rank_transpose(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let input_shape = [2, 1, 3, 1, 2, 3];
    let words: Vec<_> = (0..36_u32)
        .map(|i| match i {
            0 => 0x8000_0000,
            1 => 0x7fc0_0246,
            2 => 1,
            _ => 0x3f80_0000 | i,
        })
        .collect();
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let input = Tensor::from_raw(DataType::Float32, input_shape.to_vec(), &bytes)?;
    for explicit in [false, true] {
        let perm = if explicit {
            [4, 0, 3, 5, 1, 2]
        } else {
            [5, 4, 3, 2, 1, 0]
        };
        let output_shape = perm.map(|axis| input_shape[axis]);
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let batch = Dim::Symbolic(graph.intern_symbol("batch"));
        let mut input_dims = static_shape(input_shape);
        input_dims[0] = batch;
        let output_dims = perm.iter().map(|&axis| input_dims[axis]).collect();
        let x = graph.create_named_value("x", DataType::Float32, input_dims);
        let y = graph.create_named_value("y", DataType::Float32, output_dims);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![y]);
        if explicit {
            node.attributes.insert(
                "perm".into(),
                Attribute::Ints(perm.map(|axis| axis as i64).to_vec()),
            );
        }
        graph.insert_node(node);
        let result = build(graph)?.run(&[("x", &input)])?;
        let expected: Vec<_> = (0..words.len())
            .flat_map(|mut linear| {
                let mut coords = [0; 6];
                for output_axis in (0..6).rev() {
                    coords[perm[output_axis]] = linear % output_shape[output_axis];
                    linear /= output_shape[output_axis];
                }
                let index = coords
                    .into_iter()
                    .zip(input_shape)
                    .fold(0, |index, (coord, extent)| index * extent + coord);
                words[index].to_le_bytes()
            })
            .collect();
        anyhow::ensure!(
            result[0].shape == output_shape && result[0].as_bytes() == expected,
            "strict rank-six Transpose changed payload with perm={perm:?}"
        );
        println!(
            "PASS: strict FP32 rank-six Transpose preserves bits with explicit_perm={explicit}"
        );
    }
    for dtype in [
        DataType::Uint8,
        DataType::BFloat16,
        DataType::Int32,
        DataType::Float64,
    ] {
        for (input_shape, output_shape, permutation) in [
            (vec![2, 3], vec![3, 2], vec![1, 0]),
            (vec![2, 2048], vec![2048, 2], vec![1, 0]),
            (vec![2, 2049], vec![2049, 2], vec![1, 0]),
            (
                vec![2, 1, 1, 1, 3],
                vec![3, 1, 1, 1, 2],
                vec![4, 1, 2, 3, 0],
            ),
        ] {
            let width = dtype.byte_size();
            let columns = *input_shape.last().unwrap();
            let payload: Vec<u8> = (0..2 * columns * width)
                .map(|i| (i * 137 + 125) as u8)
                .collect();
            let expected: Vec<u8> = (0..2 * columns)
                .map(|i| i % 2 * columns + i / 2)
                .flat_map(|i| payload[i * width..(i + 1) * width].iter().copied())
                .collect();
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 21);
            let x = graph.create_named_value("x", dtype, static_shape(input_shape.clone()));
            let y = graph.create_named_value("y", dtype, static_shape(output_shape.clone()));
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![y]);
            node.attributes
                .insert("perm".into(), Attribute::Ints(permutation));
            graph.insert_node(node);
            let input = Tensor::from_raw(dtype, input_shape, &payload)?;
            let output = build(graph)?.run(&[("x", &input)])?;
            assert_eq!(output[0].shape, output_shape);
            assert_eq!(output[0].as_bytes(), expected, "Transpose {dtype:?}");
        }
    }
    println!("PASS: strict rank-two and rank-five Transpose preserve raw words");
    Ok(())
}

fn check_group_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let data = [
        1., 2., 3., 4., 5., 6., -2., 4., 1., 7., 2., 1., 8., 8., 8., 8., 8., 8., 3., 6., -4., 0.,
        2., -1.,
    ];
    let shape = [2, 4, 1, 3];
    let input = Tensor::from_f32(&shape, &data)?;
    for (opset, weights, bias) in [
        (18, &[2., -1.][..], &[0.5, -0.25][..]),
        (21, &[2., -1., 0.5, 3.][..], &[0.5, -0.25, 2., -2.][..]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let w = graph.create_named_value("scale", DataType::Float32, static_shape([weights.len()]));
        let b = graph.create_named_value("bias", DataType::Float32, static_shape([bias.len()]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        for value in [x, w, b] {
            graph.add_input(value);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(w), Some(b)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.25));
        graph.insert_node(node);
        let scale = Tensor::from_f32(&[weights.len()], weights)?;
        let offset = Tensor::from_f32(&[bias.len()], bias)?;
        let output = build(graph)?.run(&[("x", &input), ("scale", &scale), ("bias", &offset)])?;
        let mut expected = Vec::new();
        for (group, values) in data.chunks_exact(6).enumerate() {
            let mean = values.iter().sum::<f32>() / 6.;
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f32>()
                / 6.;
            for (j, value) in values.iter().enumerate() {
                let affine = if opset == 18 {
                    group % 2
                } else {
                    group % 2 * 2 + j / 3
                };
                expected.push(
                    (value - mean) / (variance + 0.25).sqrt() * weights[affine] + bias[affine],
                );
            }
        }
        let actual = output[0].to_vec_f32();
        anyhow::ensure!(
            output[0].shape == shape
                && actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 1e-5),
            "strict GroupNormalization-{opset} expected {expected:?}, got {actual:?}"
        );
        println!("PASS: strict FP32 GroupNormalization-{opset} with runtime affine tensors");
    }
    Ok(())
}

fn check_center_crop_pad(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let input = Tensor::from_f32(
        &[3, 4],
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
    )?;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 4]));
    let shape = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    let rows = nxrt_ir::Dim::Symbolic(graph.intern_symbol("rows"));
    let cols = nxrt_ir::Dim::Symbolic(graph.intern_symbol("cols"));
    let y = graph.create_named_value("y", DataType::Float32, vec![rows, cols]);
    graph.add_input(x);
    graph.add_input(shape);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "CenterCropPad",
        vec![Some(x), Some(shape)],
        vec![y],
    );
    node.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1, 0]));
    graph.insert_node(node);
    let mut session = build(graph)?;
    for (target, expected) in [
        (
            [3, 6],
            vec![
                0., 0., 0., 1., 2., 3., 5., 6., 7., 9., 10., 11., 0., 0., 0., 0., 0., 0.,
            ],
        ),
        ([7, 1], vec![0., 5., 6., 7., 8., 0., 0.]),
        ([0, 2], vec![]),
    ] {
        let shape = Tensor::from_i64(&[2], &target)?;
        let result = session.run(&[("x", &input), ("shape", &shape)])?;
        anyhow::ensure!(
            result[0].shape == [target[1] as usize, target[0] as usize]
                && result[0].to_vec_f32() == expected,
            "strict CenterCropPad target {target:?} got {:?} {:?}",
            result[0].shape,
            result[0].to_vec_f32()
        );
    }
    println!("PASS: strict FP32 CenterCropPad changes target geometry with ordered negative axes");
    Ok(())
}

fn check_lp_pool(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let data = [
        -2_f32, 1., 0., 3., -4., 2., 1., -3., 2., 0., 4., -2., 5., 0., -1.,
    ];
    let x = Tensor::from_f32(&[1, 1, 3, 5], &data)?;
    for power in [1i32, 2, 3] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let a = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, 3, 5]));
        let b = graph.create_named_value("out", DataType::Float32, static_shape([1, 1, 4, 3]));
        graph.add_input(a);
        graph.add_output(b);
        let mut node = Node::new(NodeId(0), "LpPool", vec![Some(a)], vec![b]);
        node.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![2, 3]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![1, 2]));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![2, 1, 0, 1]));
        if power != 2 {
            node.attributes
                .insert("p".into(), Attribute::Int(i64::from(power)));
        }
        graph.insert_node(node);
        let actual = build(graph)?.run(&[("x", &x)])?;
        let mut expected = Vec::new();
        for y in 0..4_i32 {
            for x in 0..3_i32 {
                let mut sum = 0.0f32;
                for h in y - 2..y {
                    for w in 2 * x - 1..2 * x + 2 {
                        if (0..3).contains(&h) && (0..5).contains(&w) {
                            sum += data[(h * 5 + w) as usize].abs().powi(power);
                        }
                    }
                }
                expected.push(sum.powf(1.0 / power as f32));
            }
        }
        let values = actual[0].to_vec_f32();
        anyhow::ensure!(
            actual[0].shape == [1, 1, 4, 3]
                && values.len() == expected.len()
                && values
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 2e-5),
            "strict LpPool p={power} expected {expected:?}, got {values:?}"
        );
        println!("PASS: strict FP32 LpPool p={power} with strided asymmetric padding");
    }
    Ok(())
}

fn check_reverse_sequence(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (batch_first, dtype) in [(true, DataType::Uint8), (false, DataType::Float32)] {
        let shape = if batch_first { [2, 4, 3] } else { [4, 2, 3] };
        let width = dtype.byte_size();
        let data: Vec<_> = (0..24 * width).map(|i| (i * 123 + 57) as u8).collect();
        let input = Tensor::from_raw(dtype, shape.to_vec(), &data)?;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), if batch_first { 10 } else { 28 });
        let x = graph.create_named_value("x", dtype, static_shape(shape));
        let lengths = graph.create_named_value("lengths", DataType::Int64, static_shape([2]));
        let y = graph.create_named_value("y", dtype, static_shape(shape));
        graph.add_input(x);
        graph.add_input(lengths);
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "ReverseSequence",
            vec![Some(x), Some(lengths)],
            vec![y],
        );
        if batch_first {
            node.attributes
                .insert("batch_axis".into(), Attribute::Int(0));
            node.attributes
                .insert("time_axis".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        let offsets = |batch, time| {
            if batch_first {
                batch * 4 + time
            } else {
                time * 2 + batch
            }
        };
        for lengths in [[0, 3], [4, 1]] {
            let mut expected = vec![0; data.len()];
            for (batch, length) in lengths.into_iter().enumerate() {
                for time in 0..4 {
                    let src_time = if time < length {
                        length - 1 - time
                    } else {
                        time
                    };
                    let src = offsets(batch, src_time) * 3 * width;
                    let dst = offsets(batch, time) * 3 * width;
                    expected[dst..dst + 3 * width].copy_from_slice(&data[src..src + 3 * width]);
                }
            }
            let lengths = Tensor::from_i64(&[2], &lengths.map(|x| x as i64))?;
            let result = session.run(&[("x", &input), ("lengths", &lengths)])?;
            anyhow::ensure!(
                result[0].dtype == dtype
                    && result[0].shape == shape
                    && result[0].as_bytes() == expected,
                "strict ReverseSequence {dtype:?} returned incorrect bytes"
            );
        }
        let bad = Tensor::from_i64(&[2], &[3, 5])?;
        let error = session
            .run(&[("x", &input), ("lengths", &bad)])
            .unwrap_err();
        anyhow::ensure!(
            error.to_string().contains("outside"),
            "unexpected ReverseSequence error: {error:#}"
        );
        println!(
            "PASS: strict ReverseSequence {dtype:?} batch_first={batch_first} with changing lengths"
        );
    }
    Ok(())
}

fn check_bit_cast(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (from, to) in [
        (DataType::Uint2, DataType::Int2),
        (DataType::Uint4, DataType::Float4E2M1),
        (DataType::Float8E4M3FN, DataType::Uint8),
        (DataType::Uint16, DataType::BFloat16),
        (DataType::Float32, DataType::Uint32),
        (DataType::Int64, DataType::Float64),
        (DataType::Complex64, DataType::Uint64),
    ] {
        let shape = [7];
        let mut data: Vec<_> = (0..from.storage_bytes(7))
            .map(|i| (i * 137 + 125) as u8)
            .collect();
        if from == DataType::Uint2 {
            data[1] &= 0x3f;
        }
        if from == DataType::Uint4 {
            data[3] &= 0x0f;
        }
        let input = Tensor::from_raw(from, shape.to_vec(), &data)?;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 26);
        let x = graph.create_named_value("x", from, static_shape(shape));
        let y = graph.create_named_value("y", to, static_shape(shape));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "BitCast", vec![Some(x)], vec![y]);
        node.attributes
            .insert("to".into(), Attribute::Int(i64::from(to.to_onnx())));
        graph.insert_node(node);
        let output = build(graph)
            .map_err(|error| anyhow::anyhow!("strict BitCast {from:?} to {to:?}: {error:#}"))?
            .run(&[("x", &input)])?;
        anyhow::ensure!(
            output[0].dtype == to && output[0].shape == shape && output[0].as_bytes() == data,
            "strict BitCast {from:?} to {to:?} changed payload {:?}",
            output[0].as_bytes()
        );
        println!("PASS: strict BitCast {from:?} to {to:?} preserves raw storage");
    }
    Ok(())
}

fn check_cast_like(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let identity_bits = [0x7fc0_0001u32, 0x8000_0000, 1, 0x7f80_0000];
    let floats = Tensor::from_raw(
        DataType::Float32,
        vec![2, 2],
        &identity_bits.map(u32::to_le_bytes).concat(),
    )?;
    let ints = Tensor::from_i64(&[2, 2], &[i64::MIN, -16_777_217, 1, i64::MAX])?;
    let bools = Tensor::from_raw(DataType::Bool, vec![2, 2], &[0, 1, 1, 0])?;
    let float_template = Tensor::from_f32(&[3], &[42.; 3])?;
    let int_template = Tensor::from_i64(&[3], &[42; 3])?;
    for (source, template, expected) in [
        (&floats, &float_template, floats.clone()),
        (&ints, &int_template, ints.clone()),
        (
            &ints,
            &float_template,
            Tensor::from_f32(
                &[2, 2],
                &[i64::MIN as f32, -16_777_217i64 as f32, 1., i64::MAX as f32],
            )?,
        ),
        (
            &bools,
            &float_template,
            Tensor::from_f32(&[2, 2], &[0., 1., 1., 0.])?,
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 19);
        let input = graph.create_named_value("input", source.dtype, static_shape([2, 2]));
        let target = graph.create_named_value("type", template.dtype, static_shape([3]));
        let output = graph.create_named_value("output", template.dtype, static_shape([2, 2]));
        graph.add_input(input);
        graph.add_input(target);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "CastLike",
            vec![Some(input), Some(target)],
            vec![output],
        ));
        let result = build(graph)?.run(&[("input", source), ("type", template)])?;
        anyhow::ensure!(
            result[0].dtype == template.dtype
                && result[0].shape == [2, 2]
                && result[0].as_bytes() == expected.as_bytes(),
            "strict CastLike {:?} to {:?} returned incorrect result bytes {:?}",
            source.dtype,
            template.dtype,
            result[0].as_bytes()
        );
        println!(
            "PASS: strict CastLike {:?} to {:?} with independent template shape",
            source.dtype, template.dtype
        );
    }
    Ok(())
}

fn check_float_mod(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let a = [
        0.,
        -0.,
        7.,
        -7.,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x00ff_ffff),
        -f32::from_bits(3),
        f32::from_bits(0x476f_a948),
    ];
    let b = [
        0.,
        3.,
        -3.,
        0.1,
        -0.1,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::from_bits(0x0100_0000),
        f32::from_bits(7),
        -f32::from_bits(1),
    ];
    let x = Tensor::from_f32(&[a.len(), 1], &a)?;
    let y = Tensor::from_f32(&[1, b.len()], &b)?;
    for (version, fmod) in [(10, 1), (28, 0)] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), version);
        let x_id = graph.create_named_value("x", DataType::Float32, static_shape([a.len(), 1]));
        let y_id = graph.create_named_value("y", DataType::Float32, static_shape([1, b.len()]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([a.len(), b.len()]));
        graph.add_input(x_id);
        graph.add_input(y_id);
        graph.add_output(z);
        let mut node = Node::new(NodeId(0), "Mod", vec![Some(x_id), Some(y_id)], vec![z]);
        node.attributes.insert("fmod".into(), Attribute::Int(fmod));
        graph.insert_node(node);
        let actual = build(graph)?.run(&[("x", &x), ("y", &y)])?[0].to_vec_f32();
        anyhow::ensure!(actual.len() == a.len() * b.len(), "FP32 Mod output size");
        for ((lhs, rhs), observed) in a
            .into_iter()
            .flat_map(|lhs| b.map(|rhs| (lhs, rhs)))
            .zip(actual)
        {
            let trunc = lhs % rhs;
            let expected = if fmod != 0 || trunc.is_nan() {
                trunc
            } else if trunc == 0. {
                0.0_f32.copysign(rhs)
            } else if trunc.is_sign_negative() != rhs.is_sign_negative() {
                trunc + rhs
            } else {
                trunc
            };
            anyhow::ensure!(
                expected.to_bits() == observed.to_bits()
                    || (expected.is_nan() && observed.is_nan()),
                "FP32 Mod-{version} fmod={fmod} with {lhs:?}, {rhs:?} expected {expected:?}, got {observed:?}"
            );
        }
        println!("PASS: strict FP32 Mod-{version} fmod={fmod} with exact edge cases");
    }
    Ok(())
}

fn check_bitwise(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let patterns = [
        0x1234_abcd_fedc_9876,
        0x8000_0000_0000_0001,
        0,
        u64::MAX,
        0x5555_aaaa_5555_aaaa,
        0xaaaa_5555_aaaa_5555,
        0x0102_0304_0506_0708,
        0xdead_beef_f00d_cafe,
        1,
        u64::MAX - 1,
    ];
    let masks = [0x00ff_00ff_ff00_ff00, 0xff00_ff00_00ff_00ff];
    for (dtype, width) in [
        (DataType::Int8, 1),
        (DataType::Uint8, 1),
        (DataType::Int16, 2),
        (DataType::Uint16, 2),
        (DataType::Int32, 4),
        (DataType::Uint32, 4),
        (DataType::Int64, 8),
        (DataType::Uint64, 8),
    ] {
        let encode = |values: &[u64]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes()[..width].to_vec())
                .collect()
        };
        let data = Tensor::from_raw(dtype, vec![2, 5], &encode(&patterns))?;
        let mask = Tensor::from_raw(dtype, vec![2, 1], &encode(&masks))?;
        for op in ["BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot"] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 18);
            let width = Dim::Symbolic(graph.intern_symbol("width"));
            let x = graph.create_named_value("x", dtype, vec![Dim::Static(2), width]);
            let y = graph.create_named_value("y", dtype, vec![Dim::Static(2), width]);
            graph.add_input(x);
            graph.add_output(y);
            let mut inputs = vec![Some(x)];
            let mut feeds = vec![("x", &data)];
            if op != "BitwiseNot" {
                let b = graph.create_named_value("mask", dtype, static_shape([2, 1]));
                graph.add_input(b);
                inputs.push(Some(b));
                feeds.push(("mask", &mask));
            }
            graph.insert_node(Node::new(NodeId(0), op, inputs, vec![y]));
            let output = build(graph)
                .map_err(|error| anyhow::anyhow!("strict {op} with {dtype:?}: {error:#}"))?
                .run(&feeds)?;
            let expected: Vec<u64> = patterns
                .iter()
                .enumerate()
                .map(|(index, &value)| {
                    let mask = masks[index / 5];
                    match op {
                        "BitwiseAnd" => value & mask,
                        "BitwiseOr" => value | mask,
                        "BitwiseXor" => value ^ mask,
                        _ => !value,
                    }
                })
                .collect();
            anyhow::ensure!(
                output[0].dtype == dtype
                    && output[0].shape == [2, 5]
                    && output[0].as_bytes() == encode(&expected),
                "strict {op} with {dtype:?} returned incorrect bytes: {:?}",
                output[0].as_bytes()
            );
        }
        println!("PASS: strict {dtype:?} bitwise And, Or, Xor and Not");
        let bits = width * 8;
        let signed = matches!(
            dtype,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
        );
        let mut counts = vec![
            0,
            1,
            (bits / 2) as u64,
            (bits - 1) as u64,
            bits as u64,
            u64::MAX,
        ];
        if width == 8 {
            counts.extend([31, 32, 33, (1_u64 << 32) + 1]);
        }
        let left = [1, u64::MAX - 7];
        let left_tensor = Tensor::from_raw(dtype, vec![2, 1], &encode(&left))?;
        let count_tensor = Tensor::from_raw(dtype, vec![1, counts.len()], &encode(&counts))?;
        let width_mask = u64::MAX >> (64 - bits);
        for direction in ["LEFT", "RIGHT"] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), if signed { 28 } else { 11 });
            let x = graph.create_named_value("x", dtype, static_shape([2, 1]));
            let n = graph.create_named_value("n", dtype, static_shape([1, counts.len()]));
            let y = graph.create_named_value("y", dtype, static_shape([2, counts.len()]));
            graph.add_input(x);
            graph.add_input(n);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), "BitShift", vec![Some(x), Some(n)], vec![y]);
            node.attributes
                .insert("direction".into(), Attribute::String(direction.into()));
            graph.insert_node(node);
            let expected: Vec<_> = left
                .iter()
                .flat_map(|&value| {
                    counts.iter().map(move |&amount| {
                        if amount >= bits as u64 {
                            if signed && direction == "RIGHT" && value != 1 {
                                u64::MAX
                            } else {
                                0
                            }
                        } else if direction == "LEFT" {
                            value << amount
                        } else if signed {
                            ((value as i64) >> amount) as u64
                        } else {
                            (value & width_mask) >> amount
                        }
                    })
                })
                .collect();
            let output = build(graph)
                .map_err(|error| {
                    anyhow::anyhow!("strict {dtype:?} BitShift {direction}: {error:#}")
                })?
                .run(&[("x", &left_tensor), ("n", &count_tensor)])?;
            anyhow::ensure!(
                output[0].dtype == dtype
                    && output[0].shape == [2, counts.len()]
                    && output[0].as_bytes() == encode(&expected),
                "strict {dtype:?} BitShift {direction} expected {:?}, got {:?}",
                encode(&expected),
                output[0].as_bytes()
            );
        }
        println!("PASS: strict {dtype:?} BitShift left and right with broadcast counts");
        let left = [
            u64::MAX - 16,
            1_u64 << (bits - 1),
            (1_u64 << (bits - 1)) - 1,
        ];
        let divisors = [0, 1, 3, u64::MAX, u64::MAX - 4, 1_u64 << (bits - 1)];
        let left_tensor = Tensor::from_raw(dtype, vec![3, 1], &encode(&left))?;
        let right_tensor = Tensor::from_raw(dtype, vec![1, 6], &encode(&divisors))?;
        let decode = |raw| {
            let bits_value = i128::from(raw & width_mask);
            if signed && bits_value & (1_i128 << (bits - 1)) != 0 {
                bits_value - (1_i128 << bits)
            } else {
                bits_value
            }
        };
        for fmod in [0, 1] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 28);
            let rows = Dim::Symbolic(graph.intern_symbol("rows"));
            let x = graph.create_named_value("x", dtype, vec![rows, Dim::Static(1)]);
            let n = graph.create_named_value("n", dtype, static_shape([1, 6]));
            let y = graph.create_named_value("y", dtype, vec![rows, Dim::Static(6)]);
            graph.add_input(x);
            graph.add_input(n);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), "Mod", vec![Some(x), Some(n)], vec![y]);
            node.attributes.insert("fmod".into(), Attribute::Int(fmod));
            graph.insert_node(node);
            let expected: Vec<_> = left
                .iter()
                .flat_map(|&value| {
                    divisors.iter().map(move |&divisor| {
                        let value = decode(value);
                        let divisor = decode(divisor);
                        if divisor == 0 {
                            return 0;
                        }
                        let trunc = value % divisor;
                        let result = if fmod == 0 && trunc != 0 && (trunc < 0) != (divisor < 0) {
                            trunc + divisor
                        } else {
                            trunc
                        };
                        result as u64
                    })
                })
                .collect();
            let output = build(graph)
                .map_err(|error| anyhow::anyhow!("strict {dtype:?} Mod fmod={fmod}: {error:#}"))?
                .run(&[("x", &left_tensor), ("n", &right_tensor)])?;
            anyhow::ensure!(
                output[0].dtype == dtype
                    && output[0].shape == [3, 6]
                    && output[0].as_bytes() == encode(&expected),
                "strict {dtype:?} Mod fmod={fmod} expected {:?}, got {:?}",
                encode(&expected),
                output[0].as_bytes()
            );
        }
        println!("PASS: strict {dtype:?} Mod with floor and truncating remainder");
    }
    Ok(())
}

fn check_predicates(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let floats = (
        Tensor::from_f32(&[2, 3], &[0., 1., f32::NAN, 2., -1., 3.])?,
        Tensor::from_f32(&[3], &[0., 2., 3.])?,
    );
    let bools = (
        Tensor::from_raw(DataType::Bool, vec![2, 3], &[0, 1, 1, 1, 0, 1])?,
        Tensor::from_raw(DataType::Bool, vec![3], &[1, 0, 1])?,
    );
    for (op, dtype, expected) in [
        ("Less", DataType::Float32, [0, 1, 0, 0, 1, 0]),
        ("LessOrEqual", DataType::Float32, [1, 1, 0, 0, 1, 1]),
        ("Greater", DataType::Float32, [0, 0, 0, 1, 0, 0]),
        ("GreaterOrEqual", DataType::Float32, [1, 0, 0, 1, 0, 1]),
        ("And", DataType::Bool, [0, 0, 1, 1, 0, 1]),
        ("Or", DataType::Bool, [1, 1, 1, 1, 0, 1]),
        ("Xor", DataType::Bool, [1, 1, 0, 0, 0, 0]),
        ("Not", DataType::Bool, [1, 0, 0, 0, 1, 0]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let a = graph.create_named_value("a", dtype, static_shape([2, 3]));
        let output = graph.create_named_value("output", DataType::Bool, static_shape([2, 3]));
        let (left, right) = if dtype == DataType::Bool {
            &bools
        } else {
            &floats
        };
        let mut inputs = vec![Some(a)];
        let mut feeds = vec![("a", left)];
        graph.add_input(a);
        if op != "Not" {
            let b = graph.create_named_value("b", dtype, static_shape([3]));
            graph.add_input(b);
            inputs.push(Some(b));
            feeds.push(("b", right));
        }
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
        let actual = build(graph)?.run(&feeds)?;
        anyhow::ensure!(
            actual[0].as_bytes() == expected,
            "strict {op} result differs"
        );
        println!("PASS: strict {op} predicate");
    }
    let values = Tensor::from_f32(&[5], &[f32::NEG_INFINITY, f32::INFINITY, -0., 0., f32::NAN])?;
    for (op, flags, expected) in [
        ("IsNaN", None, [0, 0, 0, 0, 1]),
        ("IsInf", None, [1, 1, 0, 0, 0]),
        ("IsInf", Some((1, 0)), [0, 1, 0, 0, 0]),
        ("IsInf", Some((0, 1)), [1, 0, 0, 0, 0]),
        ("IsInf", Some((0, 0)), [0, 0, 0, 0, 0]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([5]));
        let y = graph.create_named_value("y", DataType::Bool, static_shape([5]));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
        if let Some((positive, negative)) = flags {
            node.attributes
                .insert("detect_positive".into(), Attribute::Int(positive));
            node.attributes
                .insert("detect_negative".into(), Attribute::Int(negative));
        }
        graph.insert_node(node);
        let result = build(graph)?.run(&[("x", &values)])?;
        anyhow::ensure!(
            result[0].as_bytes() == expected,
            "strict {op} flags={flags:?} differs"
        );
        println!("PASS: strict {op} predicate with flags {flags:?}");
    }
    Ok(())
}

fn check_reductions(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let input_shape = [2, 2, 1, 3];
    let data = Tensor::from_f32(
        &input_shape,
        &[1., -2., 3., 4., -5., 6., 7., 8., 9., 10., 11., 12.],
    )?;
    let with_nan = Tensor::from_f32(
        &input_shape,
        &[1., -2., f32::NAN, 4., -5., 6., 7., 8., 9., 10., 11., 12.],
    )?;
    let axes = Tensor::from_i64(&[2], &[0, -1])?;
    for (op, expected) in [
        ("ReduceSum", [26., 38.]),
        ("ReduceProd", [-3024., -158400.]),
        ("ReduceMax", [9., 12.]),
        ("ReduceMin", [-2., -5.]),
        ("ReduceMean", [26. / 6., 38. / 6.]),
        ("ReduceL1", [30., 48.]),
        ("ReduceL2", [208_f32.sqrt(), 442_f32.sqrt()]),
        ("ReduceSumSquare", [208., 442.]),
        ("ReduceLogSum", [26_f32.ln(), 38_f32.ln()]),
        (
            "ReduceLogSumExp",
            [
                [1_f32, -2., 3., 7., 8., 9.]
                    .map(f32::exp)
                    .into_iter()
                    .sum::<f32>()
                    .ln(),
                [4_f32, -5., 6., 10., 11., 12.]
                    .map(f32::exp)
                    .into_iter()
                    .sum::<f32>()
                    .ln(),
            ],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let input = graph.create_named_value("data", DataType::Float32, static_shape(input_shape));
        let dims = graph.create_named_value("axes", DataType::Int64, static_shape([2]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 1]));
        graph.add_input(input);
        graph.add_input(dims);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op, vec![Some(input), Some(dims)], vec![output]);
        node.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(node);
        let mut session = build(graph)?;
        let actual = session.run(&[("data", &data), ("axes", &axes)])?;
        let values = actual[0].to_vec_f32();
        anyhow::ensure!(
            values.len() == expected.len()
                && values
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-4),
            "strict {op} expected {expected:?}, got {values:?}"
        );
        if matches!(op, "ReduceMax" | "ReduceMin" | "ReduceLogSumExp") {
            let actual = session.run(&[("data", &with_nan), ("axes", &axes)])?;
            let values = actual[0].to_vec_f32();
            anyhow::ensure!(
                values[0].is_nan() && (values[1] - expected[1]).abs() < 1e-4,
                "strict {op} did not propagate NaN within the affected group"
            );
        }
        if op == "ReduceLogSumExp" {
            for (data, expected) in [
                ([1000.; 12], [1000. + 6_f32.ln(); 2]),
                (
                    [
                        f32::INFINITY,
                        0.,
                        1.,
                        f32::NEG_INFINITY,
                        f32::NEG_INFINITY,
                        f32::NEG_INFINITY,
                        2.,
                        3.,
                        4.,
                        f32::NEG_INFINITY,
                        f32::NEG_INFINITY,
                        f32::NEG_INFINITY,
                    ],
                    [f32::INFINITY, f32::NEG_INFINITY],
                ),
            ] {
                let data = Tensor::from_f32(&input_shape, &data)?;
                let actual = session.run(&[("data", &data), ("axes", &axes)])?;
                let values = actual[0].to_vec_f32();
                anyhow::ensure!(
                    values
                        .iter()
                        .zip(expected)
                        .all(|(&a, b)| a == b || (a - b).abs() < 1e-4),
                    "strict {op} failed with large or infinite inputs: expected {expected:?}, got {values:?}"
                );
            }
        }
        println!("PASS: strict FP32 {op} over runtime batch and channel axes");
    }
    for (op, dtype) in [
        ("ReduceSum", DataType::Float32),
        ("ReduceMin", DataType::Int64),
        ("ReduceMax", DataType::Int64),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let width = nxrt_ir::Dim::Symbolic(graph.intern_symbol("width"));
        let input = graph.create_named_value("input", dtype, vec![nxrt_ir::Dim::Static(2), width]);
        let axes = graph.create_named_value("axes", DataType::Int64, static_shape([1]));
        let output = graph.create_named_value("output", dtype, static_shape([2, 1]));
        graph.add_input(input);
        graph.add_input(axes);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(input), Some(axes)],
            vec![output],
        ));
        let mut session = build(graph)?;
        anyhow::ensure!(
            session
                .graph()
                .nodes()
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
            "dynamic {op} must execute in Drift"
        );
        let axis = Tensor::from_i64(&[1], &[-1])?;
        let data = [i64::MIN, (1_i64 << 45), -5, 2, i64::MAX, -3];
        for width in [3, 1, 0, 3] {
            let input = if dtype == DataType::Float32 {
                Tensor::from_f32(&[2, width], &[1., 2., 3., 4., 5., 6.][..width * 2])?
            } else {
                Tensor::from_i64(&[2, width], &data[..width * 2])?
            };
            let actual = session.run(&[("input", &input), ("axes", &axis)])?;
            let values = &actual[0];
            anyhow::ensure!(
                values.shape == [2, 1],
                "dynamic {op} returned the wrong shape"
            );
            if dtype == DataType::Float32 {
                let expected = match width {
                    3 => [6., 15.],
                    1 => [1., 2.],
                    _ => [0., 0.],
                };
                anyhow::ensure!(
                    values.to_vec_f32() == expected,
                    "dynamic {op} changed values"
                );
            } else {
                let expected: Vec<_> = [0, width]
                    .into_iter()
                    .map(|start| {
                        let values = &data[start..start + width];
                        if op == "ReduceMin" {
                            values.iter().copied().min().unwrap_or(i64::MAX)
                        } else {
                            values.iter().copied().max().unwrap_or(i64::MIN)
                        }
                    })
                    .collect();
                anyhow::ensure!(
                    values.to_vec_i64() == expected,
                    "dynamic {op} changed INT64 extrema"
                );
            }
        }
        println!("PASS: Drift {op} specializes dynamic axes and empty groups for {dtype:?}");
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let input = graph.create_named_value("data", DataType::Float32, static_shape([3]));
    let axes = graph.create_named_value("axes", DataType::Int64, static_shape([0]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_input(input);
    graph.add_input(axes);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "ReduceL2",
        vec![Some(input), Some(axes)],
        vec![output],
    );
    node.attributes
        .insert("noop_with_empty_axes".into(), Attribute::Int(1));
    graph.insert_node(node);
    let data = Tensor::from_f32(&[3], &[-3., -0., f32::from_bits(0x7fc0_1234)])?;
    let axes = Tensor::from_i64(&[0], &[])?;
    let actual = build(graph)?.run(&[("data", &data), ("axes", &axes)])?;
    anyhow::ensure!(
        actual[0].shape == [3] && actual[0].as_bytes() == data.as_bytes(),
        "strict ReduceL2 changed input bits despite noop_with_empty_axes=1"
    );
    println!("PASS: strict ReduceL2 preserves input bits for empty axes with noop enabled");
    Ok(())
}

fn check_fused_matmul(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let check = |dtype,
                 shapes: [&[usize]; 3],
                 lhs: &[f32],
                 rhs: &[f32],
                 alpha,
                 flags: &[(&str, i64)],
                 expected: &[f32]|
     -> anyhow::Result<()> {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let [a, b, y] = ["a", "b", "y"]
            .into_iter()
            .zip(shapes)
            .map(|(name, shape)| {
                graph.create_named_value(name, dtype, static_shape(shape.iter().copied()))
            })
            .collect::<Vec<_>>()
            .try_into()
            .expect("three ports");
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "FusedMatMul", vec![Some(a), Some(b)], vec![y]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("alpha".into(), Attribute::Float(alpha));
        for &(name, flag) in flags {
            node.attributes.insert(name.into(), Attribute::Int(flag));
        }
        graph.insert_node(node);
        let mut session = build(graph).with_context(|| {
            format!("build strict FusedMatMul for {dtype:?} {shapes:?}, {flags:?}")
        })?;
        let encode = |input: &[f32]| -> Vec<u8> {
            match dtype {
                DataType::Float16 => input
                    .iter()
                    .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
                    .collect(),
                DataType::BFloat16 => input
                    .iter()
                    .flat_map(|&x| half::bf16::from_f32(x).to_bits().to_le_bytes())
                    .collect(),
                _ => input.iter().flat_map(|x| x.to_le_bytes()).collect(),
            }
        };
        let left = Tensor::from_raw(dtype, shapes[0].to_vec(), &encode(lhs))?;
        let right = Tensor::from_raw(dtype, shapes[1].to_vec(), &encode(rhs))?;
        let actual = session
            .run(&[("a", &left), ("b", &right)])
            .with_context(|| {
                format!("execute strict FusedMatMul for {dtype:?} {shapes:?}, {flags:?}")
            })?;
        anyhow::ensure!(actual[0].shape == shapes[2], "FusedMatMul output shape");
        anyhow::ensure!(
            actual[0].as_bytes() == encode(expected),
            "FusedMatMul {dtype:?}, {shapes:?}: got {:?}, expected {:?}",
            actual[0].as_bytes(),
            encode(expected)
        );
        Ok(())
    };
    let lhs = [1., 2., 3., 2., 0., 1., 4., 5., 6., 3., 1., 2.];
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        check(
            dtype,
            [&[2, 2, 3], &[2, 2, 3], &[2, 2, 2]],
            &lhs,
            &[1., 0., 2., 0., 1., 1., 2., 1., 0., 1., 0., 1.],
            0.5,
            &[("transBatchA", 1), ("transB", 1)],
            &[3.5, 2.5, 8., 5.5, 2., 1.5, 3.5, 2.5],
        )?;
        check(
            dtype,
            [&[2, 2, 3], &[1, 2, 3], &[2, 2, 2]],
            &lhs,
            &[1., 0., 2., 0., 1., 1.],
            1.,
            &[("transBatchA", 1), ("transB", 1)],
            &[7., 5., 16., 11., 4., 1., 7., 3.],
        )?;
        check(
            dtype,
            [&[3], &[3], &[]],
            &[1., 2., 3.],
            &[4., 5., 6.],
            2.,
            &[("transA", 1), ("transB", 1)],
            &[64.],
        )?;
        check(
            dtype,
            [&[2, 0], &[0, 3], &[2, 3]],
            &[],
            &[],
            f32::NAN,
            &[],
            &[0.; 6],
        )?;
        check(
            dtype,
            [&[0, 2], &[2, 3], &[0, 3]],
            &[],
            &[1.; 6],
            1.,
            &[],
            &[],
        )?;
    }
    // The unscaled product overflows FP16. The FP16-rounded scale applies
    // to the FP32 accumulator before the output is rounded.
    check(
        DataType::Float16,
        [&[1, 1], &[1, 1], &[1, 1]],
        &[49984.],
        &[2.],
        0.50024,
        &[],
        &[49984.],
    )?;
    // The BF16 unscaled product is at a tie; rounding it before scaling
    // changes the final BF16 result even when neither value overflows.
    check(
        DataType::BFloat16,
        [&[1, 1], &[1, 1], &[1, 1]],
        &[1.0078125],
        &[1.5],
        0.75,
        &[],
        &[1.1328125],
    )?;
    check(
        DataType::BFloat16,
        [&[32, 64], &[64, 32], &[32, 32]],
        &[65_536.; 32 * 64],
        &[1.; 64 * 32],
        0.5,
        &[],
        &[2_097_152.; 32 * 32],
    )?;
    println!(
        "PASS: strict FusedMatMul batch relocation, broadcasting, narrow alpha and empty shapes"
    );
    Ok(())
}

fn check_symbolic_narrow_fused_matmul(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use nxrt_ir::Dim::{Static, Symbolic};
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let encode = |data: &[f32]| {
            data.iter()
                .flat_map(|&x| {
                    if dtype == DataType::Float16 {
                        half::f16::from_f32(x).to_le_bytes()
                    } else {
                        half::bf16::from_f32(x).to_le_bytes()
                    }
                })
                .collect::<Vec<_>>()
        };
        for (alpha, rows, columns) in [(1.0, 2, 4), (0.50024, 2, 4), (0.50024, 1, 1)] {
            let (rhs, expected): (&[f32], &[f32]) = if columns == 4 {
                (
                    &[1., 0., 0., 1., 0., 1., 0., 1., 0., 0., 1., 1.],
                    &[1., 2., 3., 6., 4., 5., 6., 15.],
                )
            } else {
                (&[1., 1., 1.], &[6.])
            };
            let rhs = Tensor::from_raw(dtype, vec![3, columns], &encode(rhs))?;
            let mut graph = Graph::new();
            graph.set_opset_import("com.microsoft", 1);
            let batch = Symbolic(graph.intern_symbol("batch"));
            let a = graph.create_named_value("a", dtype, vec![batch, Static(rows), Static(3)]);
            let b = graph.create_named_value("b", dtype, static_shape([3, columns]));
            let y =
                graph.create_named_value("y", dtype, vec![batch, Static(rows), Static(columns)]);
            graph.set_inputs(vec![a, b]);
            graph.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "FusedMatMul", vec![Some(a), Some(b)], vec![y]);
            node.set_domain("com.microsoft");
            node.attributes
                .insert("alpha".into(), Attribute::Float(alpha));
            graph.insert_node(node);
            let mut session = build(graph)?;
            let rounded_scale = if alpha == 1.0 { 1.0 } else { 0.5 };
            let expected = encode(
                &expected
                    .iter()
                    .map(|x| x * rounded_scale)
                    .collect::<Vec<_>>(),
            );
            let input = encode(&[1., 2., 3., 4., 5., 6.][..rows * 3]);
            for batch in [1, 0, 2, 1] {
                let a = Tensor::from_raw(dtype, vec![batch, rows, 3], &input.repeat(batch))?;
                let output = session.run(&[("a", &a), ("b", &rhs)]).with_context(|| {
                    format!(
                        "symbolic {dtype:?} MatMul, alpha={alpha}, [{batch}, {rows}, {columns}]"
                    )
                })?;
                assert_eq!(output[0].shape, [batch, rows, columns]);
                assert_eq!(output[0].dtype, dtype);
                assert_eq!(output[0].as_bytes(), expected.repeat(batch));
            }
        }
    }
    Ok(())
}

fn check_symbolic_scaled_matrix_layout(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use nxrt_ir::Dim::{Static, Symbolic};
    let dtype = DataType::BFloat16;
    let encode = |data: &mut dyn Iterator<Item = f32>| {
        data.flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    for transposed in [true, false] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let variable = Symbolic(graph.intern_symbol("batch"));
        let (a_shape, b_shape, y_shape, a_dims, b_dims, y_dims) = if transposed {
            (
                [variable, Static(3), Static(1)],
                [Static(1), Static(1), Static(1)],
                [Static(3), variable, Static(1)],
                [3, 3, 1],
                [1, 1, 1],
                [3, 3, 1],
            )
        } else {
            (
                [Static(1), Static(1024), Static(1024)],
                [variable, Static(1024), Static(1)],
                [variable, Static(1024), Static(1)],
                [1, 1024, 1024],
                [18, 1024, 1],
                [18, 1024, 1],
            )
        };
        let [a, b, y] = ["a", "b", "y"]
            .into_iter()
            .zip([a_shape, b_shape, y_shape])
            .map(|(name, shape)| graph.create_named_value(name, dtype, shape.to_vec()))
            .collect::<Vec<_>>()
            .try_into()
            .expect("three matrix ports");
        graph.set_inputs(vec![a, b]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "FusedMatMul", vec![Some(a), Some(b)], vec![y]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("alpha".into(), Attribute::Float(0.5));
        if transposed {
            node.attributes
                .insert("transBatchA".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        let a = Tensor::from_raw(
            dtype,
            a_dims.to_vec(),
            &encode(
                &mut (0..a_dims.iter().product::<usize>())
                    .map(|i| if transposed { (i + 1) as f32 } else { 1. }),
            ),
        )?;
        let b = Tensor::from_raw(
            dtype,
            b_dims.to_vec(),
            &encode(&mut (0..b_dims.iter().product::<usize>()).map(|i| {
                if transposed {
                    2.
                } else {
                    (1 + i / 1024) as f32
                }
            })),
        )?;
        let expected = if transposed {
            encode(&mut [1., 4., 7., 2., 5., 8., 3., 6., 9.].into_iter())
        } else {
            encode(&mut (0..18).flat_map(|b| std::iter::repeat_n((b + 1) as f32 * 512., 1024)))
        };
        let result = build(graph)?
            .run(&[("a", &a), ("b", &b)])
            .with_context(|| format!("symbolic scaled MatMul layout (transposed={transposed})"))?;
        assert_eq!(result[0].shape, y_dims);
        assert_eq!(result[0].dtype, dtype);
        assert!(
            result[0].as_bytes() == expected,
            "wrong scaled output (transposed={transposed})"
        );
    }
    Ok(())
}

fn check_empty_contraction_and_packed_view(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use nxrt_ir::Dim::{Static, Symbolic};
    for dynamic in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 18);
        let k = if dynamic {
            Symbolic(graph.intern_symbol("contraction"))
        } else {
            Static(0)
        };
        let a = graph.create_named_value("a", DataType::Float32, vec![Static(2), k]);
        let b = graph.create_named_value("b", DataType::Float32, vec![k, Static(3)]);
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3]));
        graph.set_inputs(vec![a, b]);
        graph.set_outputs(vec![y]);
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(b)],
            vec![y],
        ));
        let mut session = build(graph)?;
        for &k in if dynamic { &[2, 0, 1][..] } else { &[0][..] } {
            let a = Tensor::from_f32(&[2, k], &vec![1.; 2 * k])?;
            let b = Tensor::from_f32(&[k, 3], &vec![1.; k * 3])?;
            let y = session.run(&[("a", &a), ("b", &b)])?;
            assert_eq!(y[0].shape, [2, 3]);
            assert_eq!(y[0].to_vec_f32(), vec![k as f32; 6]);
        }
    }

    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let x = graph.create_named_value("x", DataType::BFloat16, static_shape([1, 3]));
    let y = graph.create_named_value("y", DataType::BFloat16, static_shape([3, 1]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![y]));
    let data: Vec<_> = [1., 2., 3.]
        .into_iter()
        .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
        .collect();
    let x = Tensor::from_raw(DataType::BFloat16, vec![1, 3], &data)?;
    let y = build(graph)?.run(&[("x", &x)])?;
    assert_eq!(y[0].shape, [3, 1]);
    assert_eq!(y[0].as_bytes(), data);
    Ok(())
}

fn check_gemm(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let a = Tensor::from_f32(&[3, 2], &[1., 2., 3., 4., 5., 6.])?;
    let b = Tensor::from_f32(&[4, 3], &[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.])?;
    for (beta, expected) in [
        (0.5, [3., 8., 13., 22., 5., 10., 15., 28.]),
        (0., [2., 6., 10., 18., 4., 8., 12., 24.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let left = graph.create_named_value("a", DataType::Float32, static_shape([3, 2]));
        let right = graph.create_named_value("b", DataType::Float32, static_shape([4, 3]));
        let bias = graph.create_named_value("c", DataType::Float32, static_shape([4]));
        let output = graph.create_named_value("y", DataType::Float32, static_shape([2, 4]));
        for value in [left, right, bias] {
            graph.add_input(value);
        }
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "Gemm",
            vec![Some(left), Some(right), Some(bias)],
            vec![output],
        );
        node.attributes.insert("transA".into(), Attribute::Int(1));
        node.attributes.insert("transB".into(), Attribute::Int(1));
        node.attributes
            .insert("alpha".into(), Attribute::Float(2.0));
        node.attributes
            .insert("beta".into(), Attribute::Float(beta));
        graph.insert_node(node);
        let bias = if beta == 0. {
            [f32::NAN; 4]
        } else {
            [2., 4., 6., 8.]
        };
        let c = Tensor::from_f32(&[4], &bias)?;
        let actual = build(graph)?.run(&[("a", &a), ("b", &b), ("c", &c)])?;
        anyhow::ensure!(
            actual[0].to_vec_f32() == expected,
            "strict Gemm beta={beta} differs"
        );
    }
    println!("PASS: strict FP32 Gemm with transposes, alpha, and broadcast bias");
    Ok(())
}

fn check_variadic(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let a = Tensor::from_f32(&[], &[2.])?;
    let b = Tensor::from_f32(&[3], &[1., 4., -3.])?;
    let c = Tensor::from_f32(&[2, 1], &[-1., 3.])?;
    let with_nan = Tensor::from_f32(&[2, 1], &[-1., f32::NAN])?;
    for (op, expected) in [
        ("Sum", [2., 5., -2., 6., 9., 2.]),
        ("Mean", [2. / 3., 5. / 3., -2. / 3., 2., 3., 2. / 3.]),
        ("Max", [2., 4., 2., 3., 4., 3.]),
        ("Min", [-1., -1., -3., 1., 2., -3.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let a_id = graph.create_named_value("a", DataType::Float32, static_shape([]));
        let b_id = graph.create_named_value("b", DataType::Float32, static_shape([3]));
        let c_id = graph.create_named_value("c", DataType::Float32, static_shape([2, 1]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 3]));
        for value in [a_id, b_id, c_id] {
            graph.add_input(value);
        }
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(a_id), Some(b_id), Some(c_id)],
            vec![output],
        ));
        let mut session = build(graph)?;
        let actual = session.run(&[("a", &a), ("b", &b), ("c", &c)])?;
        let values = actual[0].to_vec_f32();
        anyhow::ensure!(
            values.len() == expected.len()
                && values
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-6),
            "strict broadcast {op}: expected {expected:?}, got {values:?}"
        );
        if matches!(op, "Max" | "Min") {
            let actual = session.run(&[("a", &a), ("b", &b), ("c", &with_nan)])?;
            let values = actual[0].to_vec_f32();
            anyhow::ensure!(
                values[..3] == expected[..3] && values[3..].iter().all(|value| value.is_nan()),
                "strict {op} did not propagate NaN across the broadcast row"
            );
        }
        println!("PASS: strict FP32 three-input broadcast {op}");
    }
    Ok(())
}

fn check_skip_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let shape = [2, 2, 3];
    let x = Tensor::from_f32(&shape, &[1., 2., 3., 4., 5., 6., -1., 2., 4., 4., 4., 4.])?;
    let skip_data = [-1., 0., 1., 2., 0., -2., 0., 1., 1., 0., -1., 1.];
    let gamma = Tensor::from_f32(&[3], &[0.5, 2., -1.])?;
    let beta = Tensor::from_f32(&[3], &[1., 0., -1.])?;
    let bias = Tensor::from_f32(&[3], &[1., 2., -3.])?;
    for (rms, sparse) in [(true, false), (true, true), (false, false), (false, true)] {
        let op = if rms {
            "SkipSimplifiedLayerNormalization"
        } else {
            "SkipLayerNormalization"
        };
        let skip_shape = if rms { &[2, 3][..] } else { &shape[..] };
        let skip = Tensor::from_f32(skip_shape, &skip_data[..skip_shape.iter().product()])?;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        graph.set_opset_import("com.microsoft", 1);
        let x_id = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let skip_id = graph.create_named_value(
            "skip",
            DataType::Float32,
            static_shape(skip_shape.iter().copied()),
        );
        let gamma_id = graph.create_named_value("gamma", DataType::Float32, static_shape([3]));
        let bias_id = graph.create_named_value("bias", DataType::Float32, static_shape([3]));
        let mut inputs = vec![Some(x_id), Some(skip_id), Some(gamma_id)];
        let mut feeds = vec![
            ("x", &x),
            ("skip", &skip),
            ("gamma", &gamma),
            ("bias", &bias),
        ];
        for value in [x_id, skip_id, gamma_id, bias_id] {
            graph.add_input(value);
        }
        if !rms {
            if sparse {
                inputs.push(None);
            } else {
                let beta_id =
                    graph.create_named_value("beta", DataType::Float32, static_shape([3]));
                graph.add_input(beta_id);
                inputs.push(Some(beta_id));
                feeds.push(("beta", &beta));
            }
        }
        inputs.push(Some(bias_id));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        let mean = graph.create_named_value("mean", DataType::Float32, static_shape([2, 2, 1]));
        let inverse = graph.create_named_value("inv", DataType::Float32, static_shape([2, 2, 1]));
        let sum = graph.create_named_value("sum", DataType::Float32, static_shape(shape));
        let mut node = Node::new(NodeId(0), op, inputs, vec![y, mean, inverse, sum]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.25));
        if sparse {
            node.set_output(1, None);
        }
        for output in node.outputs().iter().flatten() {
            graph.add_output(*output);
        }
        graph.insert_node(node);
        let output = build(graph)?.run(&feeds)?;
        let sum_values = output[if sparse { 2 } else { 3 }].to_vec_f32();
        let inv_values = output[if sparse { 1 } else { 2 }].to_vec_f32();
        let y_values = output[0].to_vec_f32();
        let x_values = x.to_vec_f32();
        for (row, raw) in x_values.chunks_exact(3).enumerate() {
            let skip_row = if rms { row % 2 } else { row };
            let sum: Vec<_> = raw
                .iter()
                .zip(&skip_data[skip_row * 3..])
                .zip([1., 2., -3.])
                .map(|((&x, &skip), bias)| x + skip + bias)
                .collect();
            let mean = if rms {
                0.
            } else {
                sum.iter().sum::<f32>() / 3.
            };
            let variance = sum.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 3.;
            let inv = (variance + 0.25).sqrt().recip();
            anyhow::ensure!(
                (inv_values[row] - inv).abs() < 1e-6,
                "{op} incorrect inverse at row {row}: expected {inv}, got {:?}; sums={sum_values:?}",
                inv_values[row]
            );
            if !sparse {
                anyhow::ensure!(
                    (output[1].to_vec_f32()[row] - mean).abs() < 1e-6,
                    "{op} incorrect mean at row {row}"
                );
            }
            anyhow::ensure!(
                sum_values[row * 3..row * 3 + 3] == sum,
                "{op} incorrect sum at row {row}"
            );
            for (lane, value) in sum.into_iter().enumerate() {
                let offset = if rms || sparse {
                    0.
                } else {
                    [1., 0., -1.][lane]
                };
                let expected = (value - mean) * inv * [0.5, 2., -1.][lane] + offset;
                anyhow::ensure!(
                    (y_values[row * 3 + lane] - expected).abs() < 1e-5,
                    "{op} incorrect normalized output at row {row} lane {lane}"
                );
            }
        }
        println!("PASS: strict FP32 {op} with optional outputs sparse={sparse}");
    }
    Ok(())
}

fn check_packed_group_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    const EPSILON: f32 = 0.0625;

    fn graph(
        dtype: DataType,
        opset: u64,
        shape: &[usize],
        affine: usize,
        groups: i64,
        stash: Option<i64>,
    ) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        let y = graph.create_named_value("y", dtype, static_shape(shape.iter().copied()));
        let scale = graph.create_named_value("scale", dtype, static_shape([affine]));
        let bias = graph.create_named_value("bias", dtype, static_shape([affine]));
        for id in [x, scale, bias] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(groups));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(EPSILON));
        if let Some(stash) = stash {
            node.attributes
                .insert("stash_type".into(), Attribute::Int(stash));
        }
        graph.insert_node(node);
        graph
    }

    for dtype in [DataType::Float16, DataType::BFloat16] {
        let input_stash = if dtype == DataType::Float16 { 10 } else { 16 };
        let round = |value, dtype| match dtype {
            10 => half::f16::from_f32(value).to_f32(),
            16 => half::bf16::from_f32(value).to_f32(),
            _ => value,
        };
        let encode = |values: &[f32]| {
            values
                .iter()
                .flat_map(|&v| {
                    if dtype == DataType::Float16 {
                        half::f16::from_f32(v).to_bits()
                    } else {
                        half::bf16::from_f32(v).to_bits()
                    }
                    .to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let data = [
            0.25, -1.5, 2.5, -0.75, 1.25, 0.8, 1.125, 2.01, -0.6, 2.3, -1.1, 1.9, 1.3, -1.6, -0.75,
            0.75, 1.25, 0.11, -1.34, 2.2, 0.6, 2.2, -0.17, 1.2,
        ]
        .map(|x| round(x, input_stash));
        let scale = [1.234, 0.859, -0.71, 2.1].map(|x| round(x, input_stash));
        let bias = [0.11, -0.3, 0.15, -0.7].map(|x| round(x, input_stash));
        for (opset, stash, shape) in [
            (18, None, &[2, 4, 1, 1, 3][..]),
            (21, None, &[2, 4, 1, 1, 3]),
            (21, Some(10), &[2, 4, 1, 1, 3]),
            (21, Some(16), &[2, 4, 1, 1, 3]),
            (21, None, &[2, 4]),
            (21, None, &[2, 4, 0]),
        ] {
            let count: usize = shape.iter().product();
            let affine = if opset < 21 { 2 } else { 4 };
            let spatial: usize = shape[2..].iter().product();
            let stat_dtype = stash.unwrap_or(if opset < 21 { input_stash } else { 1 });
            let rs = |x| round(x, stat_dtype);
            let rt = |x| round(x, input_stash);
            let mut expected = Vec::new();
            if spatial != 0 {
                for (row, chunk) in data[..count].chunks_exact(2 * spatial).enumerate() {
                    let width = chunk.len() as f32;
                    let mean = rs(chunk.iter().map(|&x| rs(x)).sum::<f32>() / width);
                    let squares = rs(chunk.iter().map(|&x| rs(rs(x) * rs(x))).sum::<f32>() / width);
                    let variance = rs(squares - rs(mean * mean));
                    let stddev = rs(rs(variance + rs(EPSILON)).sqrt());
                    for (i, &x) in chunk.iter().enumerate() {
                        let group = row % 2;
                        let index = if opset < 21 {
                            group
                        } else {
                            group * 2 + i / spatial
                        };
                        let normalized = rt(rs(rs(rs(x) - mean) / stddev));
                        expected.push(rt(rt(normalized * scale[index]) + bias[index]));
                    }
                }
            }
            let mut session = build(graph(dtype, opset, shape, affine, 2, stash))?;
            let x = Tensor::from_raw(dtype, shape.to_vec(), &encode(&data[..count]))?;
            let scale = Tensor::from_raw(dtype, vec![affine], &encode(&scale[..affine]))?;
            let bias = Tensor::from_raw(dtype, vec![affine], &encode(&bias[..affine]))?;
            let outputs = session.run(&[("x", &x), ("scale", &scale), ("bias", &bias)])?;
            assert_eq!(outputs[0].dtype, dtype);
            assert_eq!(outputs[0].shape, shape);
            assert_eq!(
                outputs[0].as_bytes(),
                encode(&expected),
                "{dtype:?} opset {opset} stash {stash:?} shape {shape:?}"
            );
        }
        assert!(build(graph(dtype, 18, &[1, 4, 3], 4, 2, None)).is_err());
        assert!(build(graph(dtype, 21, &[1, 4, 3], 2, 2, None)).is_err());
        assert!(build(graph(dtype, 21, &[1, 4, 3], 4, 3, None)).is_err());
        assert!(build(graph(dtype, 18, &[1, 4, 3], 2, 2, Some(1))).is_err());
        assert!(build(graph(dtype, 21, &[1, 4, 3], 4, 2, Some(11))).is_err());
    }
    println!("PASS: FP16/BF16 GroupNormalization uses versioned affine and stash precision");
    Ok(())
}

fn check_packed_instance_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    fn graph(dtype: DataType, opset: u64, shape: &[usize], affine: &[usize]) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        let y = graph.create_named_value("y", dtype, static_shape(shape.iter().copied()));
        let scale = graph.create_named_value("scale", dtype, static_shape(affine.iter().copied()));
        let bias = graph.create_named_value("bias", dtype, static_shape(affine.iter().copied()));
        for id in [x, scale, bias] {
            graph.add_input(id);
        }
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "InstanceNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![y],
        ));
        graph
    }

    for (dtype, opset) in [(DataType::Float16, 6), (DataType::BFloat16, 22)] {
        let encode = |values: &[f32]| {
            values
                .iter()
                .flat_map(|&v| {
                    match dtype {
                        DataType::Float16 => half::f16::from_f32(v).to_bits(),
                        _ => half::bf16::from_f32(v).to_bits(),
                    }
                    .to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let round = |v| match dtype {
            DataType::Float16 => half::f16::from_f32(v).to_f32(),
            _ => half::bf16::from_f32(v).to_f32(),
        };
        let data = [0.25, -1.5, 2.5, 510., -112., 38., 1., 4., -2., 2., 2.5, -1.].map(round);
        let scale = [1.234, 0.859, -0.71].map(round);
        let bias = [0.11, -0.3, 0.15].map(round);
        for shape in [&[1, 3, 3][..], &[2, 2, 1, 1, 3], &[2, 2, 0]] {
            let count: usize = shape.iter().product();
            let c = shape[1];
            let mut session = build(graph(dtype, opset, shape, &[c]))?;
            let mut expected = Vec::new();
            for (row, values) in data[..count].chunks_exact(3).enumerate() {
                let mean = values.iter().sum::<f32>() / 3.;
                let centered = values.iter().map(|&v| v - mean).collect::<Vec<_>>();
                let residual = centered.iter().sum::<f32>() / 3.;
                let centered = centered.iter().map(|v| v - residual).collect::<Vec<_>>();
                let variance = centered.iter().map(|v| v * v).sum::<f32>() / 3.;
                let deviation = (variance + 1e-5).sqrt();
                expected.extend(
                    centered
                        .iter()
                        .map(|&v| v / deviation * scale[row % c] + bias[row % c]),
                );
            }
            let x = Tensor::from_raw(dtype, shape.to_vec(), &encode(&data[..count]))?;
            let scale = Tensor::from_raw(dtype, vec![c], &encode(&scale[..c]))?;
            let bias = Tensor::from_raw(dtype, vec![c], &encode(&bias[..c]))?;
            let outputs = session.run(&[("x", &x), ("scale", &scale), ("bias", &bias)])?;
            assert_eq!(outputs[0].dtype, dtype);
            assert_eq!(outputs[0].shape, shape);
            assert_eq!(outputs[0].as_bytes(), encode(&expected));
        }
        assert!(build(graph(dtype, opset, &[1, 2, 3], &[1, 2])).is_err());
        assert!(build(graph(dtype, opset, &[1, 2, 3], &[3])).is_err());
    }
    assert!(build(graph(DataType::BFloat16, 21, &[1, 2, 3], &[2])).is_err());
    println!(
        "PASS: FP16/BF16 InstanceNormalization uses FP32 GPU statistics and exact channel affine shapes"
    );
    Ok(())
}

fn check_packed_layer_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    fn graph(
        dtype: DataType,
        shape: &[usize],
        scale_shape: &[usize],
        bias_shape: Option<&[usize]>,
        axis: i64,
        stats: &[bool],
    ) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        let scale =
            graph.create_named_value("scale", dtype, static_shape(scale_shape.iter().copied()));
        let y = graph.create_named_value("y", dtype, static_shape(shape.iter().copied()));
        graph.add_input(x);
        graph.add_input(scale);
        graph.add_output(y);
        let mut inputs = vec![Some(x), Some(scale), None];
        if let Some(shape) = bias_shape {
            let bias = graph.create_named_value("bias", dtype, static_shape(shape.iter().copied()));
            graph.add_input(bias);
            inputs[2] = Some(bias);
        }
        let mut outputs = vec![y];
        let axis_index = (axis + shape.len() as i64) as usize % shape.len();
        let mut reduced = shape.to_vec();
        reduced[axis_index..].fill(1);
        let mut slots = vec![Some(y)];
        for (name, &present) in ["mean", "inv_std"].into_iter().zip(stats) {
            let output = present.then(|| {
                let id = graph.create_named_value(
                    name,
                    DataType::Float32,
                    static_shape(reduced.iter().copied()),
                );
                outputs.push(id);
                id
            });
            slots.push(output);
        }
        for id in outputs.into_iter().skip(1) {
            graph.add_output(id);
        }
        let mut node = Node::new(NodeId(0), "LayerNormalization", inputs, vec![y]);
        node.set_outputs(slots);
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.0));
        node.attributes
            .insert("stash_type".into(), Attribute::Int(1));
        graph.insert_node(node);
        graph
    }

    for dtype in [DataType::Float16, DataType::BFloat16] {
        let round = |x| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(x).to_f32()
            } else {
                half::bf16::from_f32(x).to_f32()
            }
        };
        let encode = |data: &[f32]| {
            data.iter()
                .flat_map(|&value| {
                    let bits = if dtype == DataType::Float16 {
                        half::f16::from_f32(value).to_bits()
                    } else {
                        half::bf16::from_f32(value).to_bits()
                    };
                    bits.to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let data = [0.25, -1.5, 2.5, 0.75, -2., 3., 1., 4., -2., 2., 2.5, -1.].map(round);
        let scale_values = [1.234, 0.859, -0.71].map(round);
        let bias_values = [0.11, -0.3].map(round);
        let x = Tensor::from_raw(dtype, vec![2, 2, 3], &encode(&data))?;
        let scale = Tensor::from_raw(dtype, vec![3], &encode(&scale_values))?;
        let b = Tensor::from_raw(dtype, vec![2, 1], &encode(&bias_values))?;
        let mut mean = Vec::new();
        let mut inverse = Vec::new();
        let mut want = Vec::new();
        let mut one_round_only = Vec::new();
        for row in data.chunks_exact(6) {
            let average = row.iter().sum::<f32>() / 6.0;
            let variance = row.iter().map(|&x| (x - average).powi(2)).sum::<f32>() / 6.0;
            let factor = variance.sqrt().recip();
            mean.push(average);
            inverse.push(factor);
            for (i, &value) in row.iter().enumerate() {
                let norm = (value - average) * factor;
                let gamma = scale_values[i % 3];
                let beta = bias_values[i / 3];
                want.push(round(round(round(norm) * gamma) + beta));
                one_round_only.push(round(norm * gamma + beta));
            }
        }
        assert_ne!(
            want, one_round_only,
            "fixture must detect affinity-stage rounding"
        );
        for stats in [
            &[][..],
            &[false][..],
            &[true][..],
            &[false, false][..],
            &[false, true][..],
            &[true, false][..],
            &[true, true][..],
        ] {
            let mut session = build(graph(dtype, &[2, 2, 3], &[3], Some(&[2, 1]), -2, stats))?;
            let outputs = session.run(&[("x", &x), ("scale", &scale), ("bias", &b)])?;
            assert_eq!(outputs[0].shape, [2, 2, 3]);
            assert_eq!(outputs[0].as_bytes(), encode(&want), "{dtype:?} {stats:?}");
            assert_eq!(
                outputs.len(),
                1 + stats.iter().filter(|&&present| present).count()
            );
            for (out, expected) in outputs[1..].iter().zip(
                stats
                    .iter()
                    .zip([&mean, &inverse])
                    .filter_map(|(&present, expected)| present.then_some(expected)),
            ) {
                assert_eq!(out.dtype, DataType::Float32);
                assert_eq!(out.shape, [2, 1, 1]);
                for (a, b) in out.to_vec_f32().into_iter().zip(expected) {
                    assert!((a - b).abs() <= 2e-6, "{dtype:?} {stats:?} {a} != {b}");
                }
            }
        }
        for (shape, stats_len) in [([2, 0, 3], 2), ([0, 2, 3], 0)] {
            let x = Tensor::from_raw(dtype, shape.to_vec(), &[])?;
            let mut session = build(graph(dtype, &shape, &[3], None, 1, &[true, true]))?;
            let result = session.run(&[("x", &x), ("scale", &scale)])?;
            assert_eq!(result[0].shape, shape);
            assert!(result[0].as_bytes().is_empty());
            for statistic in &result[1..] {
                assert_eq!(statistic.shape, [stats_len, 1, 1]);
                assert!(statistic.to_vec_f32().iter().all(|value| value.is_nan()));
            }
        }
        let x = Tensor::from_raw(dtype, vec![3], &encode(&[-1., 0., 1.]))?;
        let scale = Tensor::from_raw(dtype, vec![], &encode(&[1.]))?;
        let mut session = build(graph(dtype, &[3], &[], None, -1, &[false, true]))?;
        let result = session.run(&[("x", &x), ("scale", &scale)])?;
        let scale_factor = (2.0f32 / 3.0).sqrt().recip();
        assert_eq!(
            result[0].as_bytes(),
            encode(&[-scale_factor, 0., scale_factor])
        );
        assert_eq!(result[1].shape, [1]);
        assert!((result[1].to_vec_f32()[0] - scale_factor).abs() <= 2e-6);
    }
    println!(
        "PASS: FP16/BF16 LayerNormalization staged affine rounding, suffix axes and optional FP32 statistics"
    );
    Ok(())
}

fn check_packed_rms_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    const EPSILON: f32 = 0.0625;

    #[allow(clippy::too_many_arguments)]
    fn graph(
        name: &str,
        domain: &str,
        x_type: DataType,
        scale_type: DataType,
        shape: &[usize],
        scale_shape: &[usize],
        stash: i64,
        stats: bool,
    ) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        if !domain.is_empty() {
            graph.set_opset_import(domain, 1);
        }
        let x = graph.create_named_value("x", x_type, static_shape(shape.iter().copied()));
        let y_type = if name == "RMSNormalization" {
            scale_type
        } else {
            x_type
        };
        let y = graph.create_named_value("y", y_type, static_shape(shape.iter().copied()));
        let scale = graph.create_named_value(
            "scale",
            scale_type,
            static_shape(scale_shape.iter().copied()),
        );
        graph.add_input(x);
        graph.add_input(scale);
        graph.add_output(y);
        let mut outputs = vec![y];
        if stats {
            let inv = graph.create_named_value("inv", x_type, static_shape([shape[0], 1, 1]));
            graph.add_output(inv);
            outputs.push(inv);
        }
        let mut node = Node::new(NodeId(0), name, vec![Some(x), Some(scale)], outputs);
        node.set_domain(domain);
        node.attributes.insert("axis".into(), Attribute::Int(-2));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(EPSILON));
        node.attributes
            .insert("stash_type".into(), Attribute::Int(stash));
        graph.insert_node(node);
        graph
    }

    let encode = |dtype, values: &[f32]| {
        let mut bytes = Vec::new();
        for &value in values {
            match dtype {
                DataType::Float16 => {
                    bytes.extend(half::f16::from_f32(value).to_bits().to_le_bytes())
                }
                DataType::BFloat16 => {
                    bytes.extend(half::bf16::from_f32(value).to_bits().to_le_bytes())
                }
                DataType::Float32 => bytes.extend(value.to_le_bytes()),
                _ => unreachable!(),
            }
        }
        bytes
    };
    let cast = |dtype, value| match dtype {
        DataType::Float16 => half::f16::from_f32(value).to_f32(),
        DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
        _ => value,
    };
    let data = [0.25, -1.5, 2.5, 0.75, -2., 3.];
    let gains = [1.234, 0.859, -0.71];
    let cases = [
        (
            "RMSNormalization",
            "",
            DataType::Float16,
            DataType::Float16,
            1,
            false,
        ),
        (
            "RMSNormalization",
            "",
            DataType::BFloat16,
            DataType::BFloat16,
            1,
            false,
        ),
        (
            "RMSNormalization",
            "",
            DataType::Float16,
            DataType::BFloat16,
            1,
            false,
        ),
        (
            "RMSNormalization",
            "",
            DataType::BFloat16,
            DataType::Float16,
            10,
            false,
        ),
        (
            "RMSNormalization",
            "",
            DataType::Float32,
            DataType::Float16,
            16,
            false,
        ),
        (
            "SimplifiedLayerNormalization",
            "",
            DataType::BFloat16,
            DataType::Float32,
            1,
            true,
        ),
        (
            "SimplifiedLayerNormalization",
            "com.microsoft",
            DataType::Float16,
            DataType::BFloat16,
            1,
            true,
        ),
    ];
    for (name, domain, x_type, scale_type, stash, stats) in cases {
        let dims = if stats { [1, 1, 3] } else { [2, 1, 3] };
        let data = &data[..dims[0] * 3];
        let simplified = name == "SimplifiedLayerNormalization";
        let y_type = if simplified { x_type } else { scale_type };
        let mut session = build(graph(
            name,
            domain,
            x_type,
            scale_type,
            &dims,
            &[3],
            stash,
            stats,
        ))?;
        let x = Tensor::from_raw(x_type, dims.to_vec(), &encode(x_type, data))?;
        let scale = Tensor::from_raw(scale_type, vec![3], &encode(scale_type, &gains))?;
        let outputs = session.run(&[("x", &x), ("scale", &scale)])?;
        let stash_type = match stash {
            10 => DataType::Float16,
            16 => DataType::BFloat16,
            _ => DataType::Float32,
        };
        let r = |value| cast(stash_type, value);
        let mut expected = Vec::new();
        let mut inverse = Vec::new();
        for row in data.chunks_exact(3) {
            let values = row.iter().map(|&x| r(cast(x_type, x))).collect::<Vec<_>>();
            let mean_square = r(values.iter().map(|x| r(x * x)).sum::<f32>() / 3.);
            let rms = r(r(mean_square + r(EPSILON)).sqrt());
            inverse.push(rms.recip());
            expected.extend(values.iter().zip(gains).map(|(&x, scale)| {
                let normalized = if simplified {
                    x / rms
                } else {
                    cast(scale_type, r(x / rms))
                };
                normalized * cast(scale_type, scale)
            }));
        }
        assert_eq!(outputs[0].dtype, y_type);
        assert_eq!(outputs[0].shape, dims);
        if y_type == DataType::Float32 {
            assert!(
                outputs[0]
                    .to_vec_f32()
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 2e-6)
            );
        } else {
            assert_eq!(
                outputs[0].as_bytes(),
                encode(y_type, &expected),
                "{name} {x_type:?}/{scale_type:?} stash {stash}"
            );
        }
        if stats {
            assert_eq!(outputs[1].dtype, x_type);
            assert_eq!(outputs[1].shape, [dims[0], 1, 1]);
            assert_eq!(outputs[1].as_bytes(), encode(x_type, &inverse));
        }
    }
    let dtype = DataType::Float16;
    let mut empty = build(graph(
        "SimplifiedLayerNormalization",
        "",
        dtype,
        dtype,
        &[2, 0, 3],
        &[3],
        1,
        true,
    ))?;
    let x = Tensor::from_raw(dtype, vec![2, 0, 3], &[])?;
    let scale = Tensor::from_raw(dtype, vec![3], &encode(dtype, &gains))?;
    let output = empty.run(&[("x", &x), ("scale", &scale)])?;
    assert!(output[0].as_bytes().is_empty());
    assert_eq!(output[1].as_bytes(), encode(dtype, &[f32::NAN; 2]));
    assert!(
        build(graph(
            "RMSNormalization",
            "",
            dtype,
            dtype,
            &[2, 1, 3],
            &[4],
            1,
            false
        ))
        .is_err()
    );
    assert!(
        build(graph(
            "RMSNormalization",
            "",
            dtype,
            dtype,
            &[2, 1, 3],
            &[3],
            11,
            false
        ))
        .is_err()
    );
    println!(
        "PASS: packed RMSNormalization and SimplifiedLayerNormalization use typed scale, stash and optional statistics"
    );
    let mut dynamic = Graph::new();
    dynamic.set_opset_import(String::new(), 23);
    let shape = vec![
        nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)),
        nxrt_ir::Dim::Static(3),
    ];
    let input = dynamic.create_named_value("input", DataType::Float32, shape.clone());
    let scale = dynamic.create_named_value("scale", DataType::Float32, static_shape([3]));
    let output = dynamic.create_named_value("output", DataType::Float32, shape);
    dynamic.add_input(input);
    dynamic.add_input(scale);
    dynamic.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(input), Some(scale)],
        vec![output],
    );
    node.attributes
        .insert("epsilon".into(), Attribute::Float(EPSILON));
    dynamic.insert_node(node);
    let mut session = build(dynamic)?;
    anyhow::ensure!(
        session
            .graph()
            .nodes()
            .values()
            .all(|node| node.op_type == "NativePluginFused"),
        "dynamic FP32 RMSNormalization must run in Drift"
    );
    let scale = Tensor::from_f32(&[3], &gains)?;
    for rows in [1, 2, 0, 1] {
        let input = Tensor::from_f32(&[rows, 3], &data[..rows * 3])?;
        let result = session.run(&[("input", &input), ("scale", &scale)])?;
        let expected: Vec<_> = data[..rows * 3]
            .chunks_exact(3)
            .flat_map(|row| {
                let rms = (row.iter().map(|&x| x * x).sum::<f32>() / 3. + EPSILON).sqrt();
                row.iter().zip(gains).map(move |(&x, gain)| x / rms * gain)
            })
            .collect();
        anyhow::ensure!(
            result[0].shape == [rows, 3]
                && result[0]
                    .to_vec_f32()
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 2e-6),
            "dynamic FP32 RMSNormalization differed for {rows} rows"
        );
    }
    println!("PASS: Drift FP32 RMSNormalization specializes dynamic and empty batches");
    Ok(())
}

fn check_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let shape = [2, 2, 2];
    let values = [1., 2., 3., 4., 3., 5., 7., 9.];
    let gains = [1., 2., -1., 3.];
    let offsets = [0.5, -0.5];
    let epsilon = 0.001;
    let mut high_rank = Graph::new();
    high_rank.set_opset_import(String::new(), 23);
    let rows = Dim::Symbolic(high_rank.intern_symbol("rows"));
    let mut dims = static_shape([1, 1, 2, 1, 2]);
    dims[1] = rows;
    let x = high_rank.create_named_value("x", DataType::Float32, dims.clone());
    let scale = high_rank.create_named_value("scale", DataType::Float32, static_shape([1, 2]));
    let y = high_rank.create_named_value("y", DataType::Float32, dims);
    high_rank.add_input(x);
    high_rank.add_input(scale);
    high_rank.add_output(y);
    high_rank.insert_node(Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![y],
    ));
    let mut session = build(high_rank)?;
    let scale = Tensor::from_f32(&[1, 2], &[1., 2.])?;
    for rows in [1, 2] {
        let x = Tensor::from_f32(&[1, rows, 2, 1, 2], &[3., 4.].repeat(rows * 2))?;
        let y = session.run(&[("x", &x), ("scale", &scale)])?;
        let root = (12.5_f32 + 1e-5).sqrt();
        anyhow::ensure!(
            y[0].to_vec_f32()
                .chunks_exact(2)
                .all(|row| (row[0] - 3. / root).abs() < 1e-5 && (row[1] - 8. / root).abs() < 1e-5),
            "rank-five RMS changed row normalization or scale broadcasting"
        );
    }
    let data = Tensor::from_f32(&shape, &values)?;
    let weights = Tensor::from_f32(&[2, 2], &gains)?;
    let bias = Tensor::from_f32(&[2], &offsets)?;
    for (name, domain, rms, axis, stats) in [
        ("LayerNormalization", "", false, Some(1), false),
        ("RMSNormalization", "", true, Some(1), false),
        ("LayerNormalization", "", false, None, false),
        ("RMSNormalization", "", true, None, false),
        ("SimplifiedLayerNormalization", "", true, Some(1), true),
        (
            "SimplifiedLayerNormalization",
            "com.microsoft",
            true,
            None,
            true,
        ),
        (
            "SimplifiedLayerNormalization",
            "com.microsoft",
            true,
            Some(1),
            false,
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        if !domain.is_empty() {
            graph.set_opset_import(domain, 1);
        }
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let scale = graph.create_named_value("scale", DataType::Float32, static_shape([2, 2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        graph.add_input(x);
        graph.add_input(scale);
        graph.add_output(y);
        let mut inputs = vec![Some(x), Some(scale)];
        let mut feeds = vec![("x", &data), ("scale", &weights)];
        if !rms {
            let id = graph.create_named_value("bias", DataType::Float32, static_shape([2]));
            graph.add_input(id);
            inputs.push(Some(id));
            feeds.push(("bias", &bias));
        }
        let mut outputs = vec![y];
        if stats {
            let stats_shape = if axis.is_some() { [2, 1, 1] } else { [2, 2, 1] };
            let inverse =
                graph.create_named_value("inv_rms", DataType::Float32, static_shape(stats_shape));
            graph.add_output(inverse);
            outputs.push(inverse);
        }
        let mut node = Node::new(NodeId(0), name, inputs, outputs);
        node.set_domain(domain);
        if !stats && name == "SimplifiedLayerNormalization" {
            node.push_output(None);
        }
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        node.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        graph.insert_node(node);
        let actual = build(graph)?.run(&feeds)?;
        let output = actual[0].to_vec_f32();
        let width = if axis.is_some() { 4 } else { 2 };
        let inverse = stats.then(|| actual[1].to_vec_f32());
        anyhow::ensure!(output.len() == values.len(), "strict {name} output length");
        if let Some(inverse) = &inverse {
            anyhow::ensure!(
                inverse.len() == values.len() / width,
                "strict {name} statistic length"
            );
        }
        for (row, (input, output)) in values
            .chunks_exact(width)
            .zip(output.chunks_exact(width))
            .enumerate()
        {
            let mean = if rms {
                0.
            } else {
                input.iter().sum::<f32>() / width as f32
            };
            let variance = input
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f32>()
                / width as f32;
            let divisor = (variance + epsilon).sqrt();
            if let Some(inverse) = &inverse {
                anyhow::ensure!(
                    (inverse[row] - 1.0 / divisor).abs() < 1e-6,
                    "strict {name} inverse RMS differs at {row}"
                );
            }
            for (index, (&value, &actual)) in input.iter().zip(output).enumerate() {
                let gain = gains[(row * width + index) % gains.len()];
                let offset = if rms { 0. } else { offsets[index % 2] };
                let expected = (value - mean) / divisor * gain + offset;
                anyhow::ensure!(
                    (actual - expected).abs() < 1e-5,
                    "strict {name} differs at {index}: expected {expected}, got {actual}"
                );
            }
        }
        println!("PASS: strict FP32 {domain} {name} axis={axis:?} stats={stats}");
    }
    Ok(())
}

fn check_global_pooling(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let input_shape = [1, 2, 2, 2];
    let data = Tensor::from_f32(&input_shape, &[-1., 2., 3., 4., 2., -2., 2., -2.])?;
    for (name, power, expected) in [
        ("GlobalAveragePool", None, [2., 0.]),
        ("GlobalMaxPool", None, [4., 2.]),
        ("GlobalLpPool", Some(1), [10., 8.]),
        ("GlobalLpPool", Some(2), [30_f32.sqrt(), 4.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let input = graph.create_named_value("x", DataType::Float32, static_shape(input_shape));
        let output = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 1, 1]));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), name, vec![Some(input)], vec![output]);
        if let Some(power) = power {
            node.attributes.insert("p".into(), Attribute::Int(power));
        }
        graph.insert_node(node);
        let actual = build(graph)?.run(&[("x", &data)])?;
        let values = actual[0].to_vec_f32();
        anyhow::ensure!(
            values.len() == expected.len()
                && values
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-5),
            "strict {name} p={power:?}: expected {expected:?}, got {values:?}"
        );
        println!("PASS: strict FP32 {name} p={power:?}");
    }
    Ok(())
}

fn check_packed_softmax(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    fn graph(op: &str, dtype: DataType, opset: u64, shape: &[usize], axis: Option<i64>) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        let y = graph.create_named_value("y", dtype, static_shape(shape.iter().copied()));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        graph.insert_node(node);
        graph
    }

    let values = [1000., 1000., 1000., 999., 998., 1000., 995., 998., 999.];
    for (logarithmic, op) in [(false, "Softmax"), (true, "LogSoftmax")] {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let round = |v| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_f32()
                } else {
                    half::bf16::from_f32(v).to_f32()
                }
            };
            let encode = |values: &[f32]| {
                values
                    .iter()
                    .flat_map(|&v| {
                        if dtype == DataType::Float16 {
                            half::f16::from_f32(v).to_bits()
                        } else {
                            half::bf16::from_f32(v).to_bits()
                        }
                        .to_le_bytes()
                    })
                    .collect::<Vec<_>>()
            };
            let rounded = values.map(round);
            for (opset, axis, shape, length, inner) in [
                (1, None, &[1, 3, 3][..], 9, 1),
                (11, Some(-2), &[1, 3, 3], 9, 1),
                (13, None, &[1, 3, 3], 3, 1),
                (13, Some(-3), &[1, 1, 3, 3, 1], 3, 3),
                (13, Some(1), &[1, 3, 3], 3, 3),
                (13, Some(1), &[1, 0, 3], 0, 3),
            ] {
                if dtype == DataType::BFloat16 && opset < 13 {
                    continue;
                }
                let count: usize = shape.iter().product();
                let mut expected = vec![0.; count];
                if length != 0 {
                    for base in (0..count).step_by(length * inner) {
                        for j in 0..inner {
                            let indices = || (0..length).map(|k| base + j + k * inner);
                            let max = indices()
                                .map(|k| rounded[k])
                                .fold(f32::NEG_INFINITY, f32::max);
                            let sum = indices().map(|k| (rounded[k] - max).exp()).sum::<f32>();
                            for k in indices() {
                                let centered = rounded[k] - max;
                                expected[k] = if logarithmic {
                                    centered - sum.ln()
                                } else {
                                    centered.exp() / sum
                                };
                            }
                        }
                    }
                }
                let mut session = build(graph(op, dtype, opset, shape, axis))?;
                let input = Tensor::from_raw(dtype, shape.to_vec(), &encode(&values[..count]))?;
                let outputs = session.run(&[("x", &input)])?;
                assert_eq!(outputs[0].dtype, dtype);
                assert_eq!(outputs[0].shape, shape);
                assert_eq!(
                    outputs[0].as_bytes(),
                    encode(&expected),
                    "{op} {dtype:?} opset {opset} axis {axis:?}"
                );
            }
            let mut session = build(graph(op, dtype, 13, &[4, 3], None))?;
            let infinities = [
                0.,
                f32::NEG_INFINITY,
                0.,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                1.,
                f32::NAN,
                2.,
                f32::INFINITY,
                1.,
                0.,
            ];
            let input = Tensor::from_raw(dtype, vec![4, 3], &encode(&infinities))?;
            let outputs = session.run(&[("x", &input)])?;
            let finite_row = if logarithmic {
                [
                    -std::f32::consts::LN_2,
                    f32::NEG_INFINITY,
                    -std::f32::consts::LN_2,
                ]
            } else {
                [0.5, 0., 0.5]
            };
            assert_eq!(&outputs[0].as_bytes()[..6], encode(&finite_row));
            let invalid_rows = outputs[0].as_bytes()[6..]
                .chunks_exact(2)
                .map(|word| {
                    let bits = u16::from_le_bytes([word[0], word[1]]);
                    if dtype == DataType::Float16 {
                        half::f16::from_bits(bits).to_f32()
                    } else {
                        half::bf16::from_bits(bits).to_f32()
                    }
                })
                .collect::<Vec<_>>();
            assert!(
                invalid_rows.iter().all(|v| v.is_nan()),
                "{op} {dtype:?} did not propagate invalid rows: {invalid_rows:?}"
            );

            if logarithmic {
                let mut session = build(graph(op, dtype, 13, &[2], None))?;
                let input = Tensor::from_raw(dtype, vec![2], &encode(&[0., -17.]))?;
                let outputs = session.run(&[("x", &input)])?;
                assert_eq!(
                    outputs[0].as_bytes(),
                    encode(&[-(-17_f32).exp().ln_1p(), -17.]),
                    "{op} {dtype:?} lost the representable log probability of the maximal input"
                );
            }
            assert!(build(graph(op, dtype, 13, &[2, 3], Some(-3))).is_err());
            assert!(build(graph(op, dtype, 13, &[], None)).is_err());
        }
        assert!(build(graph(op, DataType::BFloat16, 11, &[1, 3, 3], None)).is_err());
    }
    println!(
        "PASS: FP16/BF16 Softmax and LogSoftmax preserve versioned axes and stable accumulation"
    );
    Ok(())
}

fn check_packed_lp_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    fn graph(
        dtype: DataType,
        opset: u64,
        shape: &[usize],
        axis: Option<i64>,
        power: Option<i64>,
    ) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        let y = graph.create_named_value("y", dtype, static_shape(shape.iter().copied()));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "LpNormalization", vec![Some(x)], vec![y]);
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        if let Some(power) = power {
            node.attributes.insert("p".into(), Attribute::Int(power));
        }
        graph.insert_node(node);
        graph
    }

    for (dtype, opset) in [(DataType::Float16, 1), (DataType::BFloat16, 22)] {
        let encode = |values: &[f32]| {
            values
                .iter()
                .flat_map(|&value| {
                    if dtype == DataType::Float16 {
                        half::f16::from_f32(value).to_bits()
                    } else {
                        half::bf16::from_f32(value).to_bits()
                    }
                    .to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        for (shape, axis, power, values, expected) in [
            (
                &[3, 3][..],
                None,
                None,
                &[0., -300., 400., -0., 0., -0., 6., 0., -8.][..],
                &[0., -0.6, 0.8, 0., 0., 0., 0.6, 0., -0.8][..],
            ),
            (
                &[1, 1, 3, 3, 1],
                Some(-3),
                Some(1),
                &[0., -3., 4., -0., 0., -4., 0., 6., 0.],
                &[0., -1. / 3., 0.5, 0., 0., -0.5, 0., 2. / 3., 0.],
            ),
            (
                &[3],
                Some(0),
                Some(1),
                &[0., -3., 4.],
                &[0., -3. / 7., 4. / 7.],
            ),
            (&[2, 0, 3], Some(1), Some(2), &[], &[]),
        ] {
            let mut session = build(graph(dtype, opset, shape, axis, power))?;
            let input = Tensor::from_raw(dtype, shape.to_vec(), &encode(values))?;
            let output = session.run(&[("x", &input)])?;
            assert_eq!(output[0].dtype, dtype);
            assert_eq!(output[0].shape, shape);
            assert_eq!(
                output[0].as_bytes(),
                encode(expected),
                "{dtype:?} shape {shape:?} axis {axis:?}"
            );
        }
        assert!(build(graph(dtype, opset, &[2, 3], Some(2), None)).is_err());
        assert!(build(graph(dtype, opset, &[2, 3], None, Some(3))).is_err());
        assert!(build(graph(dtype, opset, &[], None, None)).is_err());
    }
    assert!(build(graph(DataType::BFloat16, 21, &[3], None, None)).is_err());
    println!(
        "PASS: FP16/BF16 LpNormalization widens L1/L2 arithmetic and emits positive zero for zero norms"
    );
    Ok(())
}

fn check_lp_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let x = Tensor::from_f32(&[2, 3], &[0., -3., 4., 0., 0., 0.])?;
    for (power, axis, expected) in [
        (1, -1, [0., -3. / 7., 4. / 7., 0., 0., 0.]),
        (2, -1, [0., -0.6, 0.8, 0., 0., 0.]),
        (2, 0, [0., -1., 1., 0., 0., 0.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
        let normalized =
            graph.create_named_value("normalized", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("z", DataType::Float32, static_shape([2, 3]));
        graph.add_input(input);
        graph.add_output(normalized);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "LpNormalization",
            vec![Some(input)],
            vec![normalized],
        );
        node.attributes.insert("p".into(), Attribute::Int(power));
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        graph.insert_node(node);
        graph.insert_node(Node::new(
            NodeId(1),
            "Neg",
            vec![Some(normalized)],
            vec![output],
        ));
        let mut session = build(graph)?;
        anyhow::ensure!(
            session.graph().nodes().len() == 1
                && session
                    .graph()
                    .nodes()
                    .values()
                    .all(|node| node.op_type == "NativePluginFused"),
            "LpNormalization and Neg must compile as one Drift region"
        );
        let output = session.run(&[("x", &x)])?;
        let actual = output[0].to_vec_f32();
        let negated = output[1].to_vec_f32();
        anyhow::ensure!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-6)
                && negated
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a + b).abs() < 1e-6),
            "strict LpNormalization p={power} axis={axis}: got {actual:?}, expected {expected:?}"
        );
    }
    println!("PASS: strict FP32 LpNormalization with L1, L2, zero norms, and non-final axes");
    Ok(())
}

fn check_mean_variance_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let shape = [2, 2, 1, 2];
    let input = Tensor::from_f32(&shape, &[1., 3., 5., 5., 5., 7., 5., 5.])?;
    for (axes, expected) in [
        (
            None,
            [
                -3. / (5_f32.sqrt() + 1.),
                -1. / (5_f32.sqrt() + 1.),
                0.,
                0.,
                1. / (5_f32.sqrt() + 1.),
                3. / (5_f32.sqrt() + 1.),
                0.,
                0.,
            ],
        ),
        (Some(vec![-1]), [-0.5, 0.5, 0., 0., -0.5, 0.5, 0., 0.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "MeanVarianceNormalization",
            vec![Some(x)],
            vec![y],
        );
        node.attributes
            .insert("epsilon".into(), Attribute::Float(1.));
        let fused = axes.is_some();
        if let Some(axes) = axes {
            node.attributes.insert("axes".into(), Attribute::Ints(axes));
        }
        graph.insert_node(node);
        if fused {
            let z = graph.create_named_value("z", DataType::Float32, static_shape(shape));
            graph.insert_node(Node::new(NodeId(1), "Neg", vec![Some(y)], vec![z]));
            graph.add_output(z);
        }
        let mut session = build(graph)?;
        if fused {
            anyhow::ensure!(
                session.graph().nodes().len() == 1
                    && session
                        .graph()
                        .nodes()
                        .values()
                        .all(|node| node.op_type == "NativePluginFused"),
                "MeanVarianceNormalization and Neg must compile as one Drift region"
            );
        }
        let output = session.run(&[("x", &input)])?;
        let actual = output[0].to_vec_f32();
        if fused {
            let negated = output[1].to_vec_f32();
            anyhow::ensure!(
                negated.len() == expected.len()
                    && negated
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| (a + b).abs() < 1e-6),
                "strict fused MeanVarianceNormalization followed by Neg got {negated:?}"
            );
        }
        anyhow::ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-6),
            "strict MeanVarianceNormalization expected {expected:?}, got {actual:?}"
        );
    }
    println!("PASS: strict FP32 MeanVarianceNormalization-29 on default and negative axes");
    Ok(())
}

fn check_dequantize(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (dtype, code, scale_shape, scales, zero, block, expected) in [
        (
            DataType::Uint8,
            vec![0, 2, 4, 16, 24, 32],
            vec![],
            vec![0.25],
            Some(vec![4]),
            0,
            [-1., -0.5, 0., 3., 5., 7.],
        ),
        (
            DataType::Int16,
            [-300_i16, 200, 90, -20, 500, -80]
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect(),
            vec![3],
            vec![0.5, 0.25, 0.125],
            Some(
                [10_i16, 0, -8]
                    .into_iter()
                    .flat_map(i16::to_le_bytes)
                    .collect(),
            ),
            0,
            [-155., 50., 12.25, -15., 125., -9.],
        ),
        (
            DataType::Int4,
            vec![0x78, 0x2f, 0x3d],
            vec![2, 2],
            vec![0.5, 0.25, 2., 4.],
            None,
            2,
            [-4., 3.5, -0.25, 4., -6., 12.],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let input = graph.create_named_value("x", dtype, static_shape([2, 3]));
        let scale = graph.create_named_value(
            "scale",
            DataType::Float32,
            static_shape(scale_shape.clone()),
        );
        let output = graph.create_named_value("y", DataType::Float32, static_shape([2, 3]));
        graph.add_input(input);
        graph.add_input(scale);
        graph.add_output(output);
        let mut inputs = vec![Some(input), Some(scale)];
        if zero.is_some() {
            let id = graph.create_named_value("zero", dtype, static_shape(scale_shape.clone()));
            graph.add_input(id);
            inputs.push(Some(id));
        }
        let mut node = Node::new(NodeId(0), "DequantizeLinear", inputs, vec![output]);
        if block > 0 {
            node.attributes
                .insert("block_size".into(), Attribute::Int(block));
        }
        graph.insert_node(node);

        let input = Tensor::from_raw(dtype, vec![2, 3], &code)?;
        let scale = Tensor::from_f32(&scale_shape, &scales)?;
        let zero = match zero {
            Some(data) => Some(Tensor::from_raw(dtype, scale_shape, &data)?),
            None => None,
        };
        let mut feeds = vec![("x", &input), ("scale", &scale)];
        if let Some(zero) = &zero {
            feeds.push(("zero", zero));
        }
        let actual = build(graph)?.run(&feeds)?[0].to_vec_f32();
        anyhow::ensure!(
            actual == expected,
            "strict DequantizeLinear {dtype:?} block={block}: got {actual:?}, expected {expected:?}"
        );
        println!("PASS: strict DequantizeLinear {dtype:?} block={block}");
    }
    Ok(())
}

fn check_quantize(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (dtype, data_shape, data, scale_shape, scales, zero, block, expected) in [
        (
            DataType::Uint8,
            vec![1, 7],
            vec![-1., 0.5, 1.5, 2.5, 3.5, 256., f32::NAN],
            vec![],
            vec![1.],
            None,
            0,
            vec![0, 0, 2, 2, 4, 255, 0],
        ),
        (
            DataType::Int16,
            vec![2, 3],
            vec![-1.25, 0.375, 1e6, 1.25, -0.375, -1e6],
            vec![3],
            vec![0.5, 0.25, 0.125],
            Some(
                [5_i16, -5, 0]
                    .into_iter()
                    .flat_map(i16::to_le_bytes)
                    .collect::<Vec<_>>(),
            ),
            0,
            [3_i16, -3, 32767, 7, -7, -32768]
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect::<Vec<_>>(),
        ),
        (
            DataType::Int4,
            vec![1, 5],
            vec![-9., -2.5, 1.25, 3.75, 8.],
            vec![1, 3],
            vec![1., 0.5, 2.],
            None,
            2,
            vec![0xe8, 0x72, 0x04],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let input =
            graph.create_named_value("x", DataType::Float32, static_shape(data_shape.clone()));
        let scale = graph.create_named_value(
            "scale",
            DataType::Float32,
            static_shape(scale_shape.clone()),
        );
        let output = graph.create_named_value("y", dtype, static_shape(data_shape.clone()));
        graph.add_input(input);
        graph.add_input(scale);
        graph.add_output(output);
        let mut inputs = vec![Some(input), Some(scale)];
        if zero.is_some() {
            let id = graph.create_named_value("zero", dtype, static_shape(scale_shape.clone()));
            graph.add_input(id);
            inputs.push(Some(id));
        }
        let mut node = Node::new(NodeId(0), "QuantizeLinear", inputs, vec![output]);
        if block > 0 {
            node.attributes
                .insert("block_size".into(), Attribute::Int(block));
            node.attributes.insert(
                "output_dtype".into(),
                Attribute::Int(i64::from(dtype.to_onnx())),
            );
        }
        graph.insert_node(node);
        let input = Tensor::from_f32(&data_shape, &data)?;
        let scale = Tensor::from_f32(&scale_shape, &scales)?;
        let zero = match zero {
            Some(data) => Some(Tensor::from_raw(dtype, scale_shape, &data)?),
            None => None,
        };
        let mut feeds = vec![("x", &input), ("scale", &scale)];
        if let Some(zero) = &zero {
            feeds.push(("zero", zero));
        }
        let actual = build(graph)?.run(&feeds)?;
        anyhow::ensure!(
            actual[0].as_bytes() == expected,
            "strict QuantizeLinear {dtype:?} block={block}: got {:?}, expected {expected:?}",
            actual[0].as_bytes()
        );
        println!("PASS: strict QuantizeLinear {dtype:?} block={block}");
    }
    Ok(())
}

fn check_dynamic_quantize(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let y = graph.create_named_value("y", DataType::Uint8, static_shape([2, 3]));
    let scale = graph.create_named_value("scale", DataType::Float32, static_shape([]));
    let zero = graph.create_named_value("zero", DataType::Uint8, static_shape([]));
    graph.add_input(input);
    for output in [y, scale, zero] {
        graph.add_output(output);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "DynamicQuantizeLinear",
        vec![Some(input)],
        vec![y, scale, zero],
    ));
    let mut session = build(graph)?;
    for (input, expected, scale, zero) in [
        (
            [-128., 127., -0.5, 0.5, 1.5, -1.5],
            [0, 255, 128, 128, 130, 126],
            1.,
            128,
        ),
        ([0., 510., 1., 3., 5., 7.], [0, 255, 0, 2, 2, 4], 2., 0),
        (
            [-255., -32., -0.5, -1.5, -3., -1.],
            [0, 223, 255, 253, 252, 254],
            1.,
            255,
        ),
        (
            [-128., 127., f32::NAN, 0.5, 1.5, -1.5],
            [0, 255, 0, 128, 130, 126],
            1.,
            128,
        ),
        ([0.; 6], [0; 6], 1., 0),
    ] {
        let x = Tensor::from_f32(&[2, 3], &input)?;
        let actual = session.run(&[("x", &x)])?;
        anyhow::ensure!(
            actual[0].as_bytes() == expected
                && actual[1].shape.is_empty()
                && actual[1].to_vec_f32() == [scale]
                && actual[2].shape.is_empty()
                && actual[2].as_bytes() == [zero],
            "strict DynamicQuantizeLinear for {input:?}: got {:?}, {:?}, {:?}",
            actual[0].as_bytes(),
            actual[1].to_vec_f32(),
            actual[2].as_bytes()
        );
    }
    println!(
        "PASS: strict DynamicQuantizeLinear recomputes integer codes, scale and zero point on the GPU"
    );
    Ok(())
}

fn check_matmul_integer(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (a_shape, a, b_shape, b, az, bz, output_shape, expected) in [
        (
            vec![2],
            vec![2, 3],
            vec![2],
            vec![255, 4],
            None,
            None,
            vec![],
            vec![10_i32],
        ),
        (
            vec![2, 3],
            vec![11, 7, 3, 10, 6, 2],
            vec![3, 2],
            vec![1, 4, 2, 5, 3, 6],
            Some((vec![2], vec![12, 10])),
            Some((vec![2], vec![0, 1])),
            vec![2, 2],
            vec![-38, -68, -32, -56],
        ),
        (
            vec![2, 1, 1, 2],
            vec![1, 2, 3, 4],
            vec![1, 3, 2, 2],
            vec![1, 2, 3, 4, 2, 0, 0, 2, 0, 3, 4, 0],
            None,
            Some((vec![2], vec![1, 0])),
            vec![2, 3, 1, 2],
            vec![4, 10, -1, 4, 5, 3, 8, 22, -1, 8, 9, 9],
        ),
        (
            vec![1, 40_000],
            vec![255; 40_000],
            vec![40_000, 1],
            vec![127; 40_000],
            None,
            Some((vec![], vec![128])),
            vec![1, 1],
            vec![255_i32.wrapping_mul(255).wrapping_mul(40_000)],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let left = graph.create_named_value("a", DataType::Uint8, static_shape(a_shape.clone()));
        let right = graph.create_named_value("b", DataType::Int8, static_shape(b_shape.clone()));
        let output =
            graph.create_named_value("y", DataType::Int32, static_shape(output_shape.clone()));
        graph.add_input(left);
        graph.add_input(right);
        graph.add_output(output);
        let mut slots = vec![Some(left), Some(right)];
        let a = Tensor::from_raw(DataType::Uint8, a_shape, &a)?;
        let b = Tensor::from_raw(DataType::Int8, b_shape, &b)?;
        let mut feeds = vec![("a", &a), ("b", &b)];
        let mut zero_values = Vec::new();
        for (name, dtype, zero) in [("az", DataType::Uint8, az), ("bz", DataType::Int8, bz)] {
            if let Some((shape, values)) = zero {
                let id = graph.create_named_value(name, dtype, static_shape(shape.clone()));
                graph.add_input(id);
                slots.push(Some(id));
                zero_values.push((name, Tensor::from_raw(dtype, shape, &values)?));
            } else {
                slots.push(None);
            }
        }
        feeds.extend(zero_values.iter().map(|(name, tensor)| (*name, tensor)));
        graph.insert_node(Node::new(NodeId(0), "MatMulInteger", slots, vec![output]));
        let actual = build(graph)?.run(&feeds)?;
        let bytes = expected
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        anyhow::ensure!(
            actual[0].shape == output_shape && actual[0].as_bytes() == bytes,
            "strict MatMulInteger shape {output_shape:?}: got {:?}, expected {bytes:?}",
            actual[0].as_bytes()
        );
        println!("PASS: strict MatMulInteger shape {output_shape:?}");
    }
    Ok(())
}

fn check_qlinear_matmul(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (
        ashape,
        a,
        azshape,
        az,
        a_scale,
        bshape,
        b,
        bzshape,
        bz,
        b_scale,
        yshape,
        y_dtype,
        y_zero,
        y_scale,
        expected,
    ) in [
        (
            vec![2, 3],
            vec![11, 7, 3, 10, 6, 2],
            vec![2],
            vec![12, 10],
            vec![0.5, 2.],
            vec![3, 2],
            vec![1, 4, 2, 5, 3, 6],
            vec![2],
            vec![0, 1],
            vec![0.25, 1.],
            vec![2, 2],
            DataType::Int8,
            251,
            0.25,
            vec![232, 128, 187, 128],
        ),
        (
            vec![3],
            vec![1, 2, 0],
            vec![],
            vec![0],
            vec![1.],
            vec![2, 3, 2],
            vec![1, 2, 1, 2, 0, 0, 2, 3, 1, 1, 1, 0],
            vec![],
            vec![0],
            vec![1.],
            vec![2, 2],
            DataType::Uint8,
            128,
            2.,
            vec![130, 131, 130, 130],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let a = Tensor::from_raw(DataType::Uint8, ashape, &a)?;
        let az = Tensor::from_raw(DataType::Uint8, azshape.clone(), &az)?;
        let a_scale = Tensor::from_f32(&azshape, &a_scale)?;
        let b = Tensor::from_raw(DataType::Int8, bshape, &b)?;
        let bz = Tensor::from_raw(DataType::Int8, bzshape.clone(), &bz)?;
        let b_scale = Tensor::from_f32(&bzshape, &b_scale)?;
        let y_scale = Tensor::from_f32(&[], &[y_scale])?;
        let yz = Tensor::from_raw(y_dtype, vec![], &[y_zero])?;
        let feeds = [
            ("a", &a),
            ("as", &a_scale),
            ("az", &az),
            ("b", &b),
            ("bs", &b_scale),
            ("bz", &bz),
            ("ys", &y_scale),
            ("yz", &yz),
        ];
        let slots = feeds
            .iter()
            .map(|(name, tensor)| {
                let id = graph.create_named_value(
                    *name,
                    tensor.dtype,
                    static_shape(tensor.shape.clone()),
                );
                graph.add_input(id);
                Some(id)
            })
            .collect();
        let output = graph.create_named_value("y", y_dtype, static_shape(yshape.clone()));
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), "QLinearMatMul", slots, vec![output]));
        let actual = build(graph)?.run(&feeds)?;
        anyhow::ensure!(
            actual[0].shape == yshape && actual[0].as_bytes() == expected,
            "strict QLinearMatMul {y_dtype:?}: got {:?}, expected {expected:?}",
            actual[0].as_bytes()
        );
        println!("PASS: strict QLinearMatMul with {y_dtype:?} output");
    }
    Ok(())
}

fn check_quantized_conv(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (output_type, output_zero, bounds) in [
        (DataType::Int32, 0i32, (0, 0)),
        (DataType::Int8, -3, (-128, 127)),
        (DataType::Uint8, 147, (0, 255)),
    ] {
        let linear = output_type != DataType::Int32;
        let use_bias = output_type == DataType::Int8;
        let x = (0..48).map(|i| 6 + (i % 11) as u8).collect::<Vec<_>>();
        let w = [0u8, 1, 2, 255, 3, 254, 0, 1, 255, 3, 5, 2, 2, 0, 1, 253];
        let zeros = [1u8, 255, 2, 0];
        let scales = [0.25f32, 0.5, 1.0, 2.0];
        let bias = [3i32, -5, 200, -200];
        let mut accumulators = Vec::new();
        let mut quantized = Vec::new();
        for n in 0..2 {
            for channel in 0..4 {
                for oh in 0..3 {
                    for ow in 0..2 {
                        let mut total = 0i32;
                        for kh in 0..2 {
                            for kw in 0..2 {
                                let ih = oh + 2 * kh as i32 - 1;
                                let iw = 2 * ow + kw;
                                if (0..3).contains(&ih) && iw < 4 {
                                    let x_i = ((n * 2 + channel / 2) * 3 + ih as usize) * 4 + iw;
                                    let w_i = (channel * 2 + kh) * 2 + kw;
                                    total += (i32::from(x[x_i]) - 10)
                                        * (i32::from(w[w_i] as i8)
                                            - i32::from(zeros[channel] as i8));
                                }
                            }
                        }
                        accumulators.extend(total.to_le_bytes());
                        let total = if use_bias {
                            total + bias[channel]
                        } else {
                            total
                        };
                        let quotient = total as f32 * scales[channel];
                        let code = (quotient.round_ties_even() as i32 + output_zero)
                            .clamp(bounds.0, bounds.1);
                        quantized.push(code as u8);
                    }
                }
            }
        }
        let input = Tensor::from_raw(DataType::Uint8, vec![2, 2, 3, 4], &x)?;
        let weights = Tensor::from_raw(DataType::Int8, vec![4, 1, 2, 2], &w)?;
        let x_zero = Tensor::from_raw(DataType::Uint8, vec![], &[10])?;
        let w_zero = Tensor::from_raw(DataType::Int8, vec![4], &zeros)?;
        let x_scale = Tensor::from_f32(&[], &[0.5])?;
        let w_scale = Tensor::from_f32(&[4], &scales)?;
        let y_scale = Tensor::from_f32(&[], &[0.5])?;
        let y_zero = Tensor::from_raw(
            if linear { output_type } else { DataType::Int8 },
            vec![],
            &[output_zero as u8],
        )?;
        let bias_bytes = bias
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        let bias = Tensor::from_raw(DataType::Int32, vec![4], &bias_bytes)?;
        let mut feeds = if linear {
            vec![
                ("x", &input),
                ("xs", &x_scale),
                ("xz", &x_zero),
                ("w", &weights),
                ("ws", &w_scale),
                ("wz", &w_zero),
                ("ys", &y_scale),
                ("yz", &y_zero),
            ]
        } else {
            vec![
                ("x", &input),
                ("w", &weights),
                ("xz", &x_zero),
                ("wz", &w_zero),
            ]
        };
        if use_bias {
            feeds.push(("bias", &bias));
        }
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let slots = feeds
            .iter()
            .map(|(name, tensor)| {
                let id = graph.create_named_value(
                    *name,
                    tensor.dtype,
                    static_shape(tensor.shape.clone()),
                );
                graph.add_input(id);
                Some(id)
            })
            .collect();
        let (name, expected) = if linear {
            ("QLinearConv", quantized)
        } else {
            ("ConvInteger", accumulators)
        };
        let output_shape = vec![2, 4, 3, 2];
        let y = graph.create_named_value("y", output_type, static_shape(output_shape.clone()));
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), name, slots, vec![y]);
        node.attributes.insert("group".into(), Attribute::Int(2));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 0, 1, 1]));
        node.attributes
            .insert("dilations".into(), Attribute::Ints(vec![2, 1]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![1, 2]));
        if output_type == DataType::Int32 {
            let mut invalid_graph = graph.clone();
            let mut invalid_node = node.clone();
            invalid_node
                .attributes
                .insert("strides".into(), Attribute::Ints(vec![0, 2]));
            invalid_graph.insert_node(invalid_node);
            anyhow::ensure!(
                build(invalid_graph).is_err(),
                "strict {name} admitted a zero stride"
            );
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        let actual = session.run(&feeds)?;
        anyhow::ensure!(
            actual[0].shape == output_shape
                && actual[0].dtype == output_type
                && actual[0].as_bytes() == expected,
            "strict {name}: got {:?}, expected {expected:?}",
            actual[0].as_bytes()
        );
        if linear {
            let invalid = Tensor::from_f32(&[4], &[0.25, 0.5, 0.0, 1.0])?;
            let mut feeds = feeds.clone();
            feeds[4].1 = &invalid;
            let error = session
                .run(&feeds)
                .err()
                .context("QLinearConv accepted zero scale")?;
            anyhow::ensure!(
                format!("{error:#}").contains("finite positive scales"),
                "{error:#}"
            );
        }
        println!(
            "PASS: strict {name} {output_type:?} output, groups, asymmetric padding, stride, dilation, and channel zero points"
        );
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let x_shape = vec![1, 40_000, 3];
    let w_shape = vec![1, 40_000, 2];
    let x = graph.create_named_value("x", DataType::Uint8, static_shape(x_shape.clone()));
    let w = graph.create_named_value("w", DataType::Uint8, static_shape(w_shape.clone()));
    let y = graph.create_named_value("y", DataType::Int32, static_shape([1, 1, 2]));
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "ConvInteger", vec![Some(x), Some(w)], vec![y]);
    node.attributes
        .insert("auto_pad".into(), Attribute::String("SAME_LOWER".into()));
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![2]));
    graph.insert_node(node);
    let x_values = [255, 1, 2].repeat(40_000);
    let x = Tensor::from_raw(DataType::Uint8, x_shape, &x_values)?;
    let w = Tensor::from_raw(DataType::Uint8, w_shape, &vec![255; 80_000])?;
    let expect = [65_025i32.wrapping_mul(40_000), 3 * 255 * 40_000]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    let result = build(graph)?.run(&[("x", &x), ("w", &w)])?;
    anyhow::ensure!(
        result[0].as_bytes() == expect,
        "strict ConvInteger overflow {:?}, expected {expect:?}",
        result[0].as_bytes()
    );
    println!(
        "PASS: strict ConvInteger one-dimensional input, omitted zero points, and wrapping accumulation"
    );
    Ok(())
}

fn check_gather_block_quantized(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (bits, dims, explicit_zero) in [
        (2, vec![3, 2], true),
        (4, vec![3], true),
        (4, vec![3], false),
        (8, vec![3], true),
    ] {
        let width = 36usize;
        let components = 8 / bits;
        let block = 16;
        let groups = width.div_ceil(block);
        let rows = dims.iter().product::<usize>();
        let inner = rows / dims[0];
        let mask = (1 << bits) - 1;
        let codes = (0..rows)
            .flat_map(|row| (0..width).map(move |col| ((col * 3 + row * 5) & mask) as u8))
            .collect::<Vec<_>>();
        let zeros = (0..rows)
            .flat_map(|row| (0..groups).map(move |group| ((group * 7 + row * 3) & mask) as u8))
            .collect::<Vec<_>>();
        let scales = (0..rows)
            .flat_map(|row| (0..groups).map(move |group| (row + group + 1) as f32 * 0.25))
            .collect::<Vec<_>>();
        let pack = |values: &[u8], stride| {
            values
                .chunks_exact(stride)
                .flat_map(|row| {
                    row.chunks(components).map(move |codes| {
                        codes
                            .iter()
                            .enumerate()
                            .fold(0, |byte, (i, code)| byte | (code << (i * bits)))
                    })
                })
                .collect::<Vec<_>>()
        };
        let mut data_shape = dims.clone();
        data_shape.push(width / components);
        let data = Tensor::from_raw(DataType::Uint8, data_shape, &pack(&codes, width))?;
        let indices_shape = if explicit_zero { vec![2, 2] } else { vec![] };
        let (index_type, index_bytes) = if explicit_zero {
            (
                DataType::Int64,
                [2i64, -3, -1, 1]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
        } else {
            (DataType::Int32, 1i32.to_le_bytes().to_vec())
        };
        let indices = Tensor::from_raw(index_type, indices_shape.clone(), &index_bytes)?;
        let mut scale_shape = dims.clone();
        scale_shape.push(groups);
        let scales_tensor = Tensor::from_f32(&scale_shape, &scales)?;
        let mut zero_shape = dims.clone();
        zero_shape.push(groups.div_ceil(components));
        let zeros_tensor = Tensor::from_raw(DataType::Uint8, zero_shape, &pack(&zeros, groups))?;
        let mut feeds = vec![
            ("data", &data),
            ("indices", &indices),
            ("scale", &scales_tensor),
        ];
        if explicit_zero {
            feeds.push(("zero_points", &zeros_tensor));
        }
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("com.microsoft", 1);
        let slots = feeds
            .iter()
            .map(|(name, tensor)| {
                let id = graph.create_named_value(
                    *name,
                    tensor.dtype,
                    static_shape(tensor.shape.clone()),
                );
                graph.add_input(id);
                Some(id)
            })
            .collect();
        let mut output_shape = indices_shape;
        output_shape.extend_from_slice(&dims[1..]);
        output_shape.push(width);
        let output =
            graph.create_named_value("y", DataType::Float32, static_shape(output_shape.clone()));
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "GatherBlockQuantized", slots, vec![output]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("bits".into(), Attribute::Int(bits as i64));
        node.attributes
            .insert("block_size".into(), Attribute::Int(block as i64));
        node.attributes.insert(
            "gather_axis".into(),
            Attribute::Int(-(data.shape.len() as i64)),
        );
        node.attributes
            .insert("quantize_axis".into(), Attribute::Int(-1));
        graph.insert_node(node);
        let mut session = build(graph)?;
        let result = session.run(&feeds)?;
        let selected: &[usize] = if explicit_zero { &[2, 0, 2, 1] } else { &[1] };
        let mut expected = Vec::new();
        for &outer in selected {
            for row in outer * inner..(outer + 1) * inner {
                for col in 0..width {
                    let scale_index = row * groups + col / block;
                    let zero = if explicit_zero {
                        i32::from(zeros[scale_index])
                    } else {
                        1 << (bits - 1)
                    };
                    let code = i32::from(codes[row * width + col]);
                    expected.extend(((code - zero) as f32 * scales[scale_index]).to_le_bytes());
                }
            }
        }
        anyhow::ensure!(
            result[0].shape == output_shape && result[0].as_bytes() == expected,
            "strict GatherBlockQuantized bits={bits} explicit_zero={explicit_zero} shape {:?}: got {:?}, expected {expected:?}",
            result[0].shape,
            result[0].as_bytes(),
        );
        if !explicit_zero {
            let bad = Tensor::from_raw(index_type, vec![], &(-4i32).to_le_bytes())?;
            feeds[1].1 = &bad;
            let error = session
                .run(&feeds)
                .err()
                .context("accepted an out-of-range quantized embedding index")?;
            anyhow::ensure!(
                format!("{error:#}").contains("index -4 is outside [-3, 3)"),
                "{error:#}"
            );
        }
        println!(
            "PASS: strict GatherBlockQuantized {bits}-bit, explicit zeros {explicit_zero}, packed row tails, signed IDs and FP32 bytes"
        );
    }
    Ok(())
}

fn check_resident_gather_block_quantized(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    resident_count: impl Fn() -> usize,
) -> anyhow::Result<()> {
    for runtime_table in [false, true] {
        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("com.microsoft", 1);
        let data = Tensor::from_raw(
            DataType::Uint8,
            vec![2, 18],
            &[vec![0x33; 18], vec![0x88; 18]].concat(),
        )?;
        let scales = Tensor::from_f32(&[2, 3], &[0.5, 0.5, 0.5, 0.25, 0.25, 0.25])?;
        let zeros = Tensor::from_raw(DataType::Uint8, vec![2, 2], &[0x11, 0x01, 0x22, 0x02])?;
        let mut constant = |name, tensor: &Tensor| {
            let value =
                graph.create_named_value(name, tensor.dtype, static_shape(tensor.shape.clone()));
            graph.set_initializer(
                value,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    tensor.dtype,
                    tensor.shape.clone(),
                    tensor.as_bytes().to_vec(),
                ))),
            );
            value
        };
        let scales = constant("scales", &scales);
        let zeros = constant("zeros", &zeros);
        let table = if runtime_table {
            graph.create_named_value("table", data.dtype, static_shape(data.shape.clone()))
        } else {
            constant("table", &data)
        };
        let indices = graph.create_named_value("indices", DataType::Int32, static_shape([]));
        graph.add_input(indices);
        if runtime_table {
            graph.add_input(table);
        }
        let output = graph.create_named_value("y", DataType::Float32, static_shape([36]));
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "GatherBlockQuantized",
            vec![Some(table), Some(indices), Some(scales), Some(zeros)],
            vec![output],
        );
        node.set_domain("com.microsoft");
        node.attributes
            .insert("block_size".into(), Attribute::Int(16));
        graph.insert_node(node);
        let before = resident_count();
        let mut session = build(graph)?;
        let expected_residents = before + if runtime_table { 2 } else { 3 };
        for (i, expected) in [(0i32, 1.0), (1, 1.5), (0, 1.0)] {
            let indices = Tensor::from_raw(DataType::Int32, vec![], &i.to_le_bytes())?;
            let mut feeds = vec![("indices", &indices)];
            if runtime_table {
                feeds.push(("table", &data));
            }
            let actual = session.run(&feeds)?;
            assert_eq!(actual[0].to_vec_f32(), vec![expected; 36]);
            assert_eq!(resident_count(), expected_residents);
        }
        if runtime_table {
            let indices = Tensor::from_raw(DataType::Int32, vec![], &1i32.to_le_bytes())?;
            let replacement = Tensor::from_raw(DataType::Uint8, vec![2, 18], &[0x44; 36])?;
            let first = session.run(&[("indices", &indices), ("table", &replacement)])?;
            assert_eq!(first[0].to_vec_f32(), vec![0.5; 36]);
            let second = session.run(&[("indices", &indices), ("table", &data)])?;
            assert_eq!(second[0].to_vec_f32(), vec![1.5; 36]);
            assert_eq!(resident_count(), expected_residents);
        }
        println!(
            "PASS: strict resident GatherBlockQuantized, runtime table={runtime_table}, initializer count stable across runs"
        );
    }
    Ok(())
}

fn check_gated_delta_prefill(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    // Forces large packed activation and slice-major state uploads and a
    // key-parallel prefill on hardware with 32-lane Metal SIMD groups.
    let (tokens, heads, query_heads, key, value) = (80, 4, 2, 64, 65);
    let width = 2 * query_heads * key + heads * value;
    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let mut tensor = |name, dtype, dimensions: &[usize]| {
        graph.create_named_value(name, dtype, static_shape(dimensions.iter().copied()))
    };
    let input = tensor("x", DataType::Float16, &[tokens, width]);
    let offsets = tensor("offsets", DataType::Int32, &[2]);
    let beta = tensor("beta", DataType::Float32, &[tokens, heads]);
    let past = tensor("past", DataType::Float32, &[1, heads, value, key]);
    let y = tensor("y", DataType::Float16, &[tokens, heads, value]);
    let present = tensor("present", DataType::Float32, &[1, heads, value, key]);
    for id in [input, offsets, beta, past] {
        graph.add_input(id);
    }
    graph.add_output(y);
    graph.add_output(present);
    let mut node = Node::new(
        NodeId(0),
        "GatedDeltaNet",
        vec![
            Some(input),
            None,
            None,
            Some(offsets),
            None,
            Some(beta),
            Some(past),
        ],
        vec![y, present],
    );
    node.set_domain("com.microsoft");
    node.attributes
        .insert("scale".into(), Attribute::Float(1.0));
    node.attributes
        .insert("qk_l2_norm".into(), Attribute::Int(1));
    node.attributes.insert(
        "beta_activation".into(),
        Attribute::String("sigmoid".into()),
    );
    graph.insert_node(node);
    let mut session = build(graph)?;
    let initial = (0..heads * value * key)
        .map(|i| (i % 19) as f32 / 32.0)
        .collect::<Vec<_>>();
    let past = Tensor::from_f32(&[1, heads, value, key], &initial)?;
    let beta = Tensor::from_f32(&[tokens, heads], &vec![0.0; tokens * heads])?;
    let offsets = Tensor::from_raw(
        DataType::Int32,
        vec![2],
        &[0i32.to_le_bytes(), (tokens as i32).to_le_bytes()].concat(),
    )?;

    let mut packed = vec![0.0; tokens * width];
    let mut state = initial;
    let mut expected = Vec::with_capacity(tokens * heads * value);
    let encode = |x: f32| half::f16::from_f32(x).to_bits().to_le_bytes();
    for token in 0..tokens {
        for h in 0..query_heads {
            let feature = (token * 5 + h * 13) % key;
            packed[token * width + h * key + feature] = 1.0;
            packed[token * width + (query_heads + h) * key + feature] = 1.0;
        }
        for h in 0..heads {
            let feature = (token * 5 + (h / (heads / query_heads)) * 13) % key;
            for v in 0..value {
                let x = ((token + h * 7 + v) % 23) as f32 / 16.0 - 0.5;
                packed[token * width + 2 * query_heads * key + h * value + v] = x;
                let entry = &mut state[(h * value + v) * key + feature];
                *entry += 0.5 * (x - *entry);
                expected.extend(encode(*entry));
            }
        }
    }
    let input = Tensor::from_raw(
        DataType::Float16,
        vec![tokens, width],
        &packed.into_iter().flat_map(encode).collect::<Vec<_>>(),
    )?;
    let outputs = session.run(&[
        ("x", &input),
        ("offsets", &offsets),
        ("beta", &beta),
        ("past", &past),
    ])?;
    anyhow::ensure!(outputs[0].as_bytes() == expected && outputs[1].to_vec_f32() == state);
    println!("PASS: strict GatedDeltaNet wide prefill preserves activation and replay state");
    Ok(())
}

fn check_packed_ssm(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let i32_tensor = |values: &[i32]| {
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Int32, vec![values.len()], &bytes)
    };
    let offsets = i32_tensor(&[0, 2, 2, 3])?;
    let counts = i32_tensor(&[1, 2, 1])?;
    let make_value = |graph: &mut Graph, name, dtype, shape, input| {
        let id = graph.create_named_value(name, dtype, shape);
        if input {
            graph.add_input(id);
        } else {
            graph.add_output(id);
        }
        id
    };
    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let tokens = Dim::Symbolic(graph.intern_symbol("tokens"));
    let x = make_value(
        &mut graph,
        "x",
        DataType::Float32,
        vec![tokens, 3.into()],
        true,
    );
    let w = make_value(
        &mut graph,
        "w",
        DataType::Float32,
        static_shape([3, 1, 2]),
        true,
    );
    let cu = make_value(
        &mut graph,
        "offsets",
        DataType::Int32,
        static_shape([4]),
        true,
    );
    let past = make_value(
        &mut graph,
        "past",
        DataType::Float32,
        static_shape([3, 3, 2]),
        true,
    );
    let count = make_value(
        &mut graph,
        "counts",
        DataType::Int32,
        static_shape([3]),
        true,
    );
    let y = make_value(
        &mut graph,
        "y",
        DataType::Float32,
        vec![tokens, 3.into()],
        false,
    );
    let state = make_value(
        &mut graph,
        "state",
        DataType::Float32,
        static_shape([3, 3, 2]),
        false,
    );
    let capsule = make_value(
        &mut graph,
        "capsule",
        DataType::Float32,
        static_shape([3, 2, 3]),
        false,
    );
    let mut node = Node::new(
        NodeId(0),
        "VarlenCausalConvWithState",
        vec![Some(x), Some(w), Some(cu), None, Some(past), Some(count)],
        vec![y, state, capsule],
    );
    node.set_domain("com.microsoft");
    node.attributes.insert("dilation".into(), Attribute::Int(2));
    node.attributes
        .insert("state_update_capacity".into(), Attribute::Int(2));
    graph.insert_node(node);
    let mut session = build(graph)?;
    let x = Tensor::from_f32(&[3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.])?;
    let w = Tensor::from_f32(&[3, 1, 2], &[1., 2., 1., 2., 1., 2.])?;
    let history = (1..=18).map(|i| i as f32).collect::<Vec<_>>();
    let past = Tensor::from_f32(&[3, 3, 2], &history)?;
    let outputs = session.run(&[
        ("x", &x),
        ("w", &w),
        ("offsets", &offsets),
        ("past", &past),
        ("counts", &counts),
    ])?;
    assert_eq!(
        outputs[0].to_vec_f32(),
        [3., 7., 11., 10., 14., 18., 27., 31., 35.]
    );
    assert_eq!(
        outputs[1].to_vec_f32(),
        [
            1., 4., 2., 5., 3., 6., 7., 8., 9., 10., 11., 12., 14., 7., 16., 8., 18., 9.
        ]
    );
    assert_eq!(
        outputs[2].to_vec_f32(),
        [
            1., 2., 3., 0., 0., 0., 0., 0., 0., 0., 0., 0., 7., 8., 9., 0., 0., 0.
        ]
    );
    let empty = Tensor::from_f32(&[0, 3], &[])?;
    let empty_offsets = i32_tensor(&[0, 0, 0, 0])?;
    let empty_output = session.run(&[
        ("x", &empty),
        ("w", &w),
        ("offsets", &empty_offsets),
        ("past", &past),
        ("counts", &counts),
    ])?;
    assert_eq!(empty_output[0].shape, [0, 3]);
    assert_eq!(empty_output[1].to_vec_f32(), history);
    assert_eq!(empty_output[2].to_vec_f32(), vec![0.; 18]);
    let bad = i32_tensor(&[0, 2, 1, 3])?;
    anyhow::ensure!(
        session
            .run(&[
                ("x", &x),
                ("w", &w),
                ("offsets", &bad),
                ("past", &past),
                ("counts", &counts)
            ])
            .is_err()
    );
    println!(
        "PASS: strict VarlenCausalConvWithState dilation, empty lane, empty token batch and compact state"
    );

    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let tokens = Dim::Symbolic(graph.intern_symbol("tokens"));
    let qkv = make_value(
        &mut graph,
        "qkv",
        DataType::Float32,
        vec![tokens, 10.into()],
        true,
    );
    let cu = make_value(
        &mut graph,
        "offsets",
        DataType::Int32,
        static_shape([4]),
        true,
    );
    let rate = make_value(
        &mut graph,
        "beta",
        DataType::Float32,
        vec![tokens, 2.into()],
        true,
    );
    let past = make_value(
        &mut graph,
        "past",
        DataType::Float32,
        static_shape([3, 2, 3, 2]),
        true,
    );
    let count = make_value(
        &mut graph,
        "counts",
        DataType::Int32,
        static_shape([3]),
        true,
    );
    let active = make_value(
        &mut graph,
        "active",
        DataType::Int32,
        static_shape([1]),
        true,
    );
    let y = make_value(
        &mut graph,
        "y",
        DataType::Float32,
        vec![tokens, 2.into(), 3.into()],
        false,
    );
    let state = make_value(
        &mut graph,
        "state",
        DataType::Float32,
        static_shape([3, 2, 3, 2]),
        false,
    );
    let capsule = make_value(
        &mut graph,
        "capsule",
        DataType::Float32,
        static_shape([3, 20]),
        false,
    );
    let mut node = Node::new(
        NodeId(0),
        "GatedDeltaNet",
        vec![
            Some(qkv),
            None,
            None,
            Some(cu),
            None,
            Some(rate),
            Some(past),
            None,
            None,
            Some(count),
            Some(active),
        ],
        vec![y, state, capsule],
    );
    node.set_domain("com.microsoft");
    node.attributes
        .insert("scale".into(), Attribute::Float(1.0));
    node.attributes
        .insert("qk_l2_norm".into(), Attribute::Int(1));
    node.attributes.insert(
        "beta_activation".into(),
        Attribute::String("sigmoid".into()),
    );
    node.attributes
        .insert("state_update_capacity".into(), Attribute::Int(2));
    graph.insert_node(node);
    let mut session = build(graph)?;
    let mut packed = Vec::new();
    let mut expected_y = Vec::new();
    let mut expected_state = [1.0; 36];
    let mut expected_capsule = [0.0; 60];
    for (token, batch) in [0usize, 0, 2].into_iter().enumerate() {
        packed.extend([2.0, 0.0, 3.0, 0.0]);
        for value in 0..6 {
            let data = (token + value) as f32 * 0.25;
            packed.push(data);
            let state = &mut expected_state[batch * 12 + value * 2];
            let update = (data - *state) * 0.5;
            *state += update;
            expected_y.push(*state);
            if token != 1 {
                expected_capsule[batch * 20 + 8 + value] = update;
            }
        }
        if token != 1 {
            expected_capsule[batch * 20..batch * 20 + 2].fill(1.0);
            expected_capsule[batch * 20 + 4] = 1.0;
        }
    }
    let qkv = Tensor::from_f32(&[3, 10], &packed)?;
    let past = Tensor::from_f32(&[3, 2, 3, 2], &[1.; 36])?;
    let beta = Tensor::from_f32(&[3, 2], &[0.; 6])?;
    for mask in [1, 0] {
        let active = i32_tensor(&[mask])?;
        let outputs = session.run(&[
            ("qkv", &qkv),
            ("offsets", &offsets),
            ("beta", &beta),
            ("past", &past),
            ("counts", &counts),
            ("active", &active),
        ])?;
        assert_eq!(outputs[0].shape, [3, 2, 3]);
        for (result, reference) in outputs.iter().zip([
            expected_y.as_slice(),
            expected_state.as_slice(),
            if mask != 0 {
                expected_capsule.as_slice()
            } else {
                &[0.; 60]
            },
        ]) {
            assert_eq!(result.to_vec_f32().len(), reference.len());
            anyhow::ensure!(
                result
                    .to_vec_f32()
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| (a - b).abs() < 1e-5)
            );
        }
    }
    println!(
        "PASS: strict GatedDeltaNet inverse-grouped heads, sigmoid, empty lane, V-major state and active capsule"
    );
    Ok(())
}

fn check_linear_attention(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use nxrt_session::DevicePreference;

    struct Case {
        domain: &'static str,
        opset: u64,
        q_heads: usize,
        k_heads: usize,
        state_heads: usize,
        rule: &'static str,
        decay: usize,
        beta: usize,
        trajectory: bool,
        dtype: DataType,
        state_type: DataType,
    }
    let cases = [
        Case {
            domain: "com.microsoft",
            opset: 1,
            q_heads: 4,
            k_heads: 1,
            state_heads: 2,
            rule: "linear",
            decay: 0,
            beta: 0,
            trajectory: false,
            dtype: DataType::Float32,
            state_type: DataType::Float32,
        },
        Case {
            domain: "com.microsoft",
            opset: 1,
            q_heads: 1,
            k_heads: 1,
            state_heads: 3,
            rule: "gated",
            decay: 1,
            beta: 0,
            trajectory: false,
            dtype: DataType::Float32,
            state_type: DataType::Float32,
        },
        Case {
            domain: "com.microsoft",
            opset: 1,
            q_heads: 4,
            k_heads: 1,
            state_heads: 2,
            rule: "delta",
            decay: 0,
            beta: 2,
            trajectory: false,
            dtype: DataType::Float32,
            state_type: DataType::Float32,
        },
        Case {
            domain: "com.microsoft",
            opset: 1,
            q_heads: 1,
            k_heads: 1,
            state_heads: 2,
            rule: "gated_delta",
            decay: 2,
            beta: 1,
            trajectory: false,
            dtype: DataType::Float32,
            state_type: DataType::Float32,
        },
        Case {
            domain: "",
            opset: 27,
            q_heads: 4,
            k_heads: 2,
            state_heads: 2,
            rule: "gated_delta",
            decay: 2,
            beta: 1,
            trajectory: false,
            dtype: DataType::Float16,
            state_type: DataType::BFloat16,
        },
        Case {
            domain: "",
            opset: 29,
            q_heads: 2,
            k_heads: 2,
            state_heads: 4,
            rule: "gated_delta",
            decay: 2,
            beta: 2,
            trajectory: true,
            dtype: DataType::Float32,
            state_type: DataType::Float32,
        },
    ];
    let tensor = |dtype, shape: &[usize], seed: usize| -> anyhow::Result<Tensor> {
        let values = (0..shape.iter().product())
            .map(|i: usize| ((i * 17 + seed * 7) % 37) as f32 / 64.0 - 0.25);
        Ok(match dtype {
            DataType::Float32 => Tensor::from_f32(shape, &values.collect::<Vec<_>>())?,
            DataType::Float16 => Tensor::from_raw(
                dtype,
                shape.to_vec(),
                &values
                    .flat_map(|x| half::f16::from_f32(x).to_bits().to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            DataType::BFloat16 => Tensor::from_raw(
                dtype,
                shape.to_vec(),
                &values
                    .flat_map(|x| half::bf16::from_f32(x).to_bits().to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            _ => anyhow::bail!("unexpected test dtype"),
        })
    };
    const B: usize = 2;
    const DK: usize = 3;
    const DV: usize = 5;
    for case in cases {
        let mut graph = Graph::new();
        graph.set_opset_import(case.domain, case.opset);
        let time = Dim::Symbolic(graph.intern_symbol("time"));
        let shape = |hidden: usize| vec![B.into(), time, hidden.into()];
        let state_shape = [B, case.state_heads, DK, DV];
        let q = graph.create_named_value("q", case.dtype, shape(case.q_heads * DK));
        let k = graph.create_named_value("k", case.dtype, shape(case.k_heads * DK));
        let v = graph.create_named_value("v", case.dtype, shape(case.state_heads * DV));
        let p = graph.create_named_value("past", case.state_type, static_shape(state_shape));
        for input in [q, k, v, p] {
            graph.add_input(input);
        }
        let decay_width = if case.decay == 2 {
            case.state_heads * DK
        } else {
            case.state_heads
        };
        let beta_width = if case.beta == 2 { case.state_heads } else { 1 };
        let decay = (case.decay != 0).then(|| {
            let d = graph.create_named_value("decay", case.dtype, shape(decay_width));
            graph.add_input(d);
            d
        });
        let beta = (case.beta != 0).then(|| {
            let d = graph.create_named_value("beta", case.dtype, shape(beta_width));
            graph.add_input(d);
            d
        });
        let y = graph.create_named_value(
            "y",
            case.dtype,
            shape(case.q_heads.max(case.state_heads) * DV),
        );
        let state = graph.create_named_value("present", case.state_type, static_shape(state_shape));
        graph.add_output(y);
        graph.add_output(state);
        let mut outputs = vec![y, state];
        if case.trajectory {
            let trajectory = graph.create_named_value(
                "states",
                case.state_type,
                vec![
                    B.into(),
                    time,
                    case.state_heads.into(),
                    DK.into(),
                    DV.into(),
                ],
            );
            graph.add_output(trajectory);
            outputs.push(trajectory);
        }
        let mut node = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(q), Some(k), Some(v), Some(p), decay, beta],
            outputs,
        );
        node.set_domain(case.domain);
        node.attributes
            .insert("q_num_heads".into(), Attribute::Int(case.q_heads as i64));
        node.attributes.insert(
            "kv_num_heads".into(),
            Attribute::Int(if case.domain.is_empty() {
                case.k_heads
            } else {
                case.state_heads
            } as i64),
        );
        if case.trajectory {
            node.attributes.insert(
                "v_num_heads".into(),
                Attribute::Int(case.state_heads as i64),
            );
        }
        node.attributes.insert(
            "update_rule".into(),
            Attribute::String(case.rule.as_bytes().to_vec()),
        );
        if case.rule == "linear" {
            node.attributes
                .insert("scale".into(), Attribute::Float(0.375));
        }
        graph.insert_node(node);
        let mut cpu = InferenceSession::builder()
            .device(DevicePreference::Cpu)
            .model_graph(graph.clone(), Arc::new(Default::default()))
            .build()?;
        let mut gpu = build(graph).with_context(|| {
            format!(
                "build strict LinearAttention {} opset {} ({:?} activations, {:?} state)",
                case.rule, case.opset, case.dtype, case.state_type
            )
        })?;
        let mut past = tensor(case.state_type, &state_shape, 4)?;
        let mut cpu_past = past.clone();
        for (step, seq) in [3, 1, 0].into_iter().enumerate() {
            let q = tensor(case.dtype, &[B, seq, case.q_heads * DK], 10 + step)?;
            let k = tensor(case.dtype, &[B, seq, case.k_heads * DK], 20 + step)?;
            let v = tensor(case.dtype, &[B, seq, case.state_heads * DV], 30 + step)?;
            let decay = (case.decay != 0)
                .then(|| tensor(case.dtype, &[B, seq, decay_width], 40 + step))
                .transpose()?;
            let beta = (case.beta != 0)
                .then(|| tensor(case.dtype, &[B, seq, beta_width], 50 + step))
                .transpose()?;
            let mut data = vec![("q", &q), ("k", &k), ("v", &v), ("past", &past)];
            data.extend(decay.as_ref().map(|t| ("decay", t)));
            data.extend(beta.as_ref().map(|t| ("beta", t)));
            let result = gpu.run(&data).with_context(|| {
                format!(
                    "run strict LinearAttention {} opset {} at sequence length {seq}",
                    case.rule, case.opset
                )
            })?;
            data[3].1 = &cpu_past;
            let expected = cpu.run(&data)?;
            anyhow::ensure!(
                result.len() == expected.len(),
                "LinearAttention output count"
            );
            let unpack = |t: &Tensor| -> anyhow::Result<Vec<f32>> {
                Ok(match t.dtype {
                    DataType::Float32 => t.to_vec_f32(),
                    DataType::Float16 => t
                        .as_bytes()
                        .chunks_exact(2)
                        .map(|bytes| {
                            half::f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
                        })
                        .collect(),
                    DataType::BFloat16 => t
                        .as_bytes()
                        .chunks_exact(2)
                        .map(|bytes| {
                            half::bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
                        })
                        .collect(),
                    _ => anyhow::bail!("unexpected LinearAttention output dtype"),
                })
            };
            for (index, (actual, reference)) in result.iter().zip(&expected).enumerate() {
                anyhow::ensure!(actual.shape == reference.shape);
                let a = unpack(actual)?;
                let r = unpack(reference)?;
                let tolerance = if actual.dtype == DataType::Float32 {
                    2e-6
                } else {
                    0.001
                };
                anyhow::ensure!(
                    a.len() == r.len() && a.iter().zip(&r).all(|(a, r)| (a - r).abs() <= tolerance),
                    "LinearAttention {} opset {} sequence {seq} output {index}: GPU {a:?}, CPU {r:?}",
                    case.rule,
                    case.opset
                );
            }
            if seq == 0 {
                assert_eq!(result[1].as_bytes(), past.as_bytes(), "zero-token carry");
            }
            past = result[1].clone();
            cpu_past = expected[1].clone();
        }
    }
    println!(
        "PASS: strict LinearAttention four update rules, GQA/inverse GQA, state replay, mixed state dtype, and opset 29 trajectory"
    );
    Ok(())
}

fn check_causal_conv_with_state(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use nxrt_ep_cpu::dtype::{
        narrow_bf16_slice_into, narrow_f16_slice_into, widen_bf16_slice_into, widen_f16_slice_into,
    };
    let encode = |dtype, shape: Vec<usize>, values: &[f32]| -> anyhow::Result<Tensor> {
        if dtype == DataType::Float32 {
            return Ok(Tensor::from_f32(&shape, values)?);
        }
        let mut bits = vec![0; values.len()];
        if dtype == DataType::Float16 {
            narrow_f16_slice_into(values, &mut bits);
        } else {
            narrow_bf16_slice_into(values, &mut bits);
        }
        let bytes = bits
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        Ok(Tensor::from_raw(dtype, shape, &bytes)?)
    };

    // Three channels and odd chunks exercise half-word tails across rows.
    let batch = 1;
    let channels = 3;
    let length = 5;
    let kernel = 3;
    let input = (0..channels * length)
        .map(|i| (i % 7) as f32 - 3.0)
        .collect::<Vec<_>>();
    let weights = [1.0, 2.0, -1.0, -1.0, 0.5, 1.0, 1.0, -0.5, 2.0];
    let bias = [1.0, -1.0, 0.5];
    for (dtype, opset, contrib, dilation, pad_bias, use_silu) in [
        (DataType::Float32, 27, false, 1, true, false),
        (DataType::Float32, 29, false, 2, false, false),
        (DataType::Float16, 27, false, 1, true, true),
        (DataType::BFloat16, 27, false, 1, false, false),
        (DataType::Float32, 18, true, 1, true, true),
    ] {
        let history = (kernel - 1) * dilation;
        let mut expected = Vec::new();
        for channel in 0..channels {
            for time in 0..length {
                let mut sum = if pad_bias { bias[channel] } else { 0.0 };
                for tap in 0..kernel {
                    let position = time + tap * dilation;
                    if position >= history {
                        sum += weights[channel * kernel + tap]
                            * input[channel * length + position - history];
                    }
                }
                if use_silu {
                    sum /= 1.0 + (-sum).exp();
                }
                expected.push(sum);
            }
        }
        let weight_tensor = encode(dtype, vec![channels, 1, kernel], &weights)?;
        let bias_tensor = encode(dtype, vec![channels], &bias)?;
        let graph_for = |chunk: usize, past: bool, present: bool| {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), opset);
            if contrib {
                graph.set_opset_import("com.microsoft", 1);
            }
            let mut input = |name, shape| {
                let value = graph.create_named_value(name, dtype, static_shape(shape));
                graph.add_input(value);
                value
            };
            let x = input("x", vec![batch, channels, chunk]);
            let w = input("w", vec![channels, 1, kernel]);
            let b = pad_bias.then(|| input("bias", vec![channels]));
            let state = past.then(|| input("past", vec![batch, channels, history]));
            let mut slots = vec![Some(x), Some(w)];
            if pad_bias || past {
                slots.push(b);
            }
            if past {
                slots.push(state);
            }
            let y = graph.create_named_value("y", dtype, static_shape([batch, channels, chunk]));
            graph.add_output(y);
            let mut outputs = vec![y];
            if present {
                let state = graph.create_named_value(
                    "present",
                    dtype,
                    static_shape([batch, channels, history]),
                );
                graph.add_output(state);
                outputs.push(state);
            }
            let mut node = Node::new(NodeId(0), "CausalConvWithState", slots, outputs);
            if contrib {
                node.set_domain("com.microsoft");
            }
            if dilation > 1 {
                node.attributes
                    .insert("dilation".into(), Attribute::Int(dilation as i64));
            }
            if use_silu {
                node.attributes
                    .insert("activation".into(), Attribute::String("silu".into()));
            }
            graph.insert_node(node);
            graph
        };
        let expected_tensor = encode(dtype, vec![batch, channels, length], &expected)?;
        let full = encode(dtype, vec![batch, channels, length], &input)?;
        let mut feeds = vec![("x", &full), ("w", &weight_tensor)];
        if pad_bias {
            feeds.push(("bias", &bias_tensor));
        }
        let compare = |actual: &Tensor, expected: &Tensor| {
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(actual.dtype, expected.dtype);
            if use_silu {
                let decode = |tensor: &Tensor| {
                    if dtype == DataType::Float32 {
                        return tensor.to_vec_f32();
                    }
                    let words = tensor
                        .as_bytes()
                        .chunks_exact(2)
                        .map(|x| u16::from_le_bytes([x[0], x[1]]))
                        .collect::<Vec<_>>();
                    let mut values = vec![0.0; words.len()];
                    if dtype == DataType::Float16 {
                        widen_f16_slice_into(&words, &mut values);
                    } else {
                        widen_bf16_slice_into(&words, &mut values);
                    }
                    values
                };
                let a = decode(actual);
                let b = decode(expected);
                assert!(
                    a.iter().zip(&b).all(|(a, b)| (a - b).abs()
                        <= if dtype == DataType::Float32 {
                            1e-5
                        } else {
                            0.002
                        }),
                    "{a:?} != {b:?}"
                );
            } else {
                assert_eq!(actual.as_bytes(), expected.as_bytes());
            }
        };
        let full_output = build(graph_for(length, false, true))?.run(&feeds)?;
        compare(&full_output[0], &expected_tensor);
        assert_eq!(full_output[1].shape, [batch, channels, history]);
        if contrib {
            let no_state = build(graph_for(length, false, false))?.run(&feeds)?;
            assert_eq!(no_state.len(), 1);
            compare(&no_state[0], &expected_tensor);
        }
        let mut past = None;
        let mut offset = 0;
        for chunk in [1, 3, 1] {
            let slice_rows = |values: &[f32]| {
                values
                    .chunks_exact(length)
                    .flat_map(|row| row[offset..offset + chunk].iter().copied())
                    .collect::<Vec<_>>()
            };
            let x = encode(dtype, vec![batch, channels, chunk], &slice_rows(&input))?;
            let mut feeds = vec![("x", &x), ("w", &weight_tensor)];
            if pad_bias {
                feeds.push(("bias", &bias_tensor));
            }
            if let Some(past) = past.as_ref() {
                feeds.push(("past", past));
            }
            let result = build(graph_for(chunk, past.is_some(), true))?.run(&feeds)?;
            compare(
                &result[0],
                &encode(dtype, vec![batch, channels, chunk], &slice_rows(&expected))?,
            );
            offset += chunk;
            let state = input
                .chunks_exact(length)
                .flat_map(|row| {
                    (0..history).map(move |i| {
                        (offset + i)
                            .checked_sub(history)
                            .map_or(0.0, |pos| row[pos])
                    })
                })
                .collect::<Vec<_>>();
            let expected_state = encode(dtype, vec![batch, channels, history], &state)?;
            assert_eq!(result[1].as_bytes(), expected_state.as_bytes());
            past = Some(result[1].clone());
        }
        assert_eq!(past.as_ref().unwrap().as_bytes(), full_output[1].as_bytes());
        println!(
            "PASS: strict CausalConvWithState {dtype:?} opset {opset}, contrib={contrib}, dilation={dilation}, state replay"
        );
    }
    Ok(())
}

fn check_block_fp8_matmul(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        for activation_qdq in [false, true] {
            let encode = |half: &[u16], bfloat: &[u16]| {
                let words = if dtype == DataType::Float16 {
                    half
                } else {
                    bfloat
                };
                words
                    .iter()
                    .copied()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>()
            };
            let mut graph = Graph::new();
            graph.set_opset_import("com.microsoft", 1);
            let input = graph.create_named_value("x", dtype, static_shape([1, 2, 3]));
            graph.add_input(input);
            let weight =
                graph.create_named_value("weight", DataType::Float8E4M3FN, static_shape([2, 3]));
            graph.set_initializer(
                weight,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float8E4M3FN,
                    vec![2, 3],
                    vec![0x38, 0x40, 0xb8, 0x30, 0xb8, 0x01],
                ))),
            );
            let scales =
                graph.create_named_value("scales", DataType::Float32, static_shape([2, 2]));
            graph.add_input(scales);
            let mut slots = vec![Some(input), Some(weight), Some(scales)];
            let mut values = vec![
                (
                    "x",
                    Tensor::from_raw(
                        dtype,
                        vec![1, 2, 3],
                        &if activation_qdq {
                            encode(
                                &[0x3c40, 0x4000, 0x4200, 0x4000, 0xbc00, 0x3800],
                                &[0x3f88, 0x4000, 0x4040, 0x4000, 0xbf80, 0x3f00],
                            )
                        } else {
                            encode(
                                &[0x3c00, 0x4000, 0x4200, 0x4000, 0xbc00, 0x3800],
                                &[0x3f80, 0x4000, 0x4040, 0x4000, 0xbf80, 0x3f00],
                            )
                        },
                    )?,
                ),
                (
                    "scales",
                    Tensor::from_f32(&[2, 2], &[0.5, 2.0, 2.0, 512.0])?,
                ),
            ];
            if activation_qdq {
                let scale = graph.create_named_value(
                    "activation_scale",
                    DataType::Float32,
                    static_shape([]),
                );
                graph.add_input(scale);
                slots.push(Some(scale));
                values.push(("activation_scale", Tensor::from_f32(&[], &[1.0])?));
                let bias = graph.create_named_value("bias", dtype, static_shape([2]));
                graph.add_input(bias);
                slots.push(Some(bias));
                values.push((
                    "bias",
                    Tensor::from_raw(
                        dtype,
                        vec![2],
                        &encode(&[0x3800, 0xbc00], &[0x3f00, 0xbf80]),
                    )?,
                ));
            }
            let output = graph.create_named_value("y", dtype, static_shape([1, 2, 2]));
            graph.add_output(output);
            let mut node = Node::new(
                NodeId(0),
                "MatMulBlockQuantizedFp8Weight",
                slots,
                vec![output],
            );
            node.set_domain("com.microsoft");
            node.attributes
                .insert("block_size".into(), Attribute::Int(2));
            graph.insert_node(node);
            let mut session = build(graph)?;
            let feeds: Vec<_> = values.iter().map(|(name, value)| (*name, value)).collect();
            let outputs = session.run(&feeds)?;
            let expected = if activation_qdq {
                encode(
                    &[0xc200, 0xbc00, 0xb800, 0x4300],
                    &[0xc040, 0xbf80, 0xbf00, 0x4060],
                )
            } else {
                encode(&[0xc300, 0, 0xbc00, 0x4480], &[0xc060, 0, 0xbf80, 0x4090])
            };
            anyhow::ensure!(
                outputs[0].as_bytes() == expected,
                "block FP8 MatMul {dtype:?}, activation_qdq={activation_qdq}: got {:?}, expected {expected:?}",
                outputs[0].as_bytes()
            );
        }
    }
    println!("PASS: strict block FP8 MatMul with FP16/BF16, partial blocks, scale and bias");
    Ok(())
}

fn check_matmul_nbits(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (bits, extra) in [(2_usize, false), (4, true), (8, false)] {
        let (rows, k, n, block) = (2, 17, 5, 16);
        let groups = 2;
        let blob = block * bits / 8;
        let zp_bytes = (groups * bits).div_ceil(8);
        let default = 1 << (bits - 1);
        let initial = if extra { 5 } else { default + 1 };
        let repeated = |code: usize| {
            ((0..8 / bits)
                .map(|lane| code << (lane * bits))
                .sum::<usize>()) as u8
        };
        let mut weights = vec![repeated(initial); n * groups * blob];
        for feature in 0..n {
            weights[(feature * groups + 1) * blob..(feature * groups + 2) * blob]
                .fill(repeated((initial + 1).min((1 << bits) - 1)));
        }
        let scales = [1., 0.5].repeat(n);
        let bias = (0..n).map(|feature| feature as f32).collect::<Vec<_>>();
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let mut feeds = vec![
            (
                "a",
                Tensor::from_f32(
                    &[rows, k],
                    &[1.; 17].into_iter().chain([2.; 17]).collect::<Vec<_>>(),
                )?,
            ),
            (
                "b",
                Tensor::from_raw(DataType::Uint8, vec![n, groups, blob], &weights)?,
            ),
            ("scales", Tensor::from_f32(&[n, groups], &scales)?),
        ];
        if extra {
            let mut ids = [1_i32; 17];
            ids[16] = 0;
            let group_bytes = ids
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            feeds.push((
                "zero",
                Tensor::from_raw(DataType::Uint8, vec![n, zp_bytes], &[0x43; 5])?,
            ));
            feeds.push((
                "groups",
                Tensor::from_raw(DataType::Int32, vec![k], &group_bytes)?,
            ));
            feeds.push(("bias", Tensor::from_f32(&[n], &bias)?));
        }
        let inputs = feeds
            .iter()
            .map(|(name, tensor)| {
                let value = graph.create_named_value(
                    *name,
                    tensor.dtype,
                    static_shape(tensor.shape.clone()),
                );
                graph.add_input(value);
                Some(value)
            })
            .collect();
        let output = graph.create_named_value("y", DataType::Float32, static_shape([rows, n]));
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "MatMulNBits", inputs, vec![output]);
        node.set_domain("com.microsoft");
        if extra {
            node.attributes
                .insert("accuracy_level".into(), Attribute::Int(4));
        }
        for (name, value) in [("K", k), ("N", n), ("bits", bits), ("block_size", block)] {
            node.attributes
                .insert(name.into(), Attribute::Int(value as i64));
        }
        graph.insert_node(node);
        let feeds = feeds
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect::<Vec<_>>();
        let output = build(graph)?.run(&feeds)?;
        let expected = if extra {
            bias.iter()
                .map(|b| 11. + b)
                .chain(bias.iter().map(|b| 22. + b))
                .collect()
        } else if bits == 2 {
            [[16.5; 5], [33.; 5]].concat()
        } else {
            [[17.; 5], [34.; 5]].concat()
        };
        anyhow::ensure!(
            output[0].to_vec_f32() == expected,
            "strict MatMulNBits {bits}-bit: got {:?}, expected {expected:?}",
            output[0].to_vec_f32()
        );
        println!("PASS: strict {bits}-bit MatMulNBits with incomplete final block");
    }
    Ok(())
}

fn check_mrotary(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    const BATCH: usize = 2;
    const HEADS: usize = 2;
    const WIDTH: usize = 11;
    const HALF: usize = 5;
    const ROWS: usize = 9;
    let c: Vec<_> = (0..ROWS * HALF).map(|i| (i as f32 - 15.0) / 16.0).collect();
    let s: Vec<_> = (0..ROWS * HALF).map(|i| (10.0 - i as f32) / 32.0).collect();
    let cos = Tensor::from_f32(&[ROWS, HALF], &c)?;
    let sin = Tensor::from_f32(&[ROWS, HALF], &s)?;
    for heads_first in [false, true] {
        for layout in [0, 1] {
            for interleaved in [false, true] {
                let mut graph = Graph::new();
                graph.set_opset_import("com.microsoft", 1);
                let seq = Dim::Symbolic(graph.intern_symbol("sequence"));
                let batch = Dim::Static(BATCH);
                let metadata = if heads_first {
                    vec![batch, Dim::Static(HEADS), seq, Dim::Static(WIDTH)]
                } else {
                    vec![batch, seq, Dim::Static(HEADS * WIDTH)]
                };
                let x = graph.create_named_value("x", DataType::Float32, metadata.clone());
                let p = graph.create_named_value(
                    "p",
                    DataType::Int64,
                    vec![Dim::Static(3), batch, seq],
                );
                let a =
                    graph.create_named_value("cos", DataType::Float32, static_shape([ROWS, HALF]));
                let b =
                    graph.create_named_value("sin", DataType::Float32, static_shape([ROWS, HALF]));
                let y = graph.create_named_value("y", DataType::Float32, metadata);
                for id in [x, p, a, b] {
                    graph.add_input(id);
                }
                graph.add_output(y);
                let mut node = Node::new(
                    NodeId(0),
                    "MRotaryEmbedding",
                    vec![Some(x), Some(p), Some(a), Some(b)],
                    vec![y],
                );
                node.set_domain("com.microsoft");
                for (attr, value) in [
                    ("num_heads", HEADS as i64),
                    ("rotary_embedding_dim", (2 * HALF) as i64),
                    ("mrope_layout", layout),
                    ("interleaved", i64::from(interleaved)),
                    ("is_packed_batching", 0),
                ] {
                    node.attributes.insert(attr.into(), Attribute::Int(value));
                }
                node.attributes
                    .insert("mrope_section".into(), Attribute::Ints(vec![1, 2, 2]));
                node.attributes
                    .insert("scale".into(), Attribute::Float(0.5));
                graph.insert_node(node);
                let mut session = build(graph)?;
                for sequence in [2, 1] {
                    let dims = if heads_first {
                        vec![BATCH, HEADS, sequence, WIDTH]
                    } else {
                        vec![BATCH, sequence, HEADS * WIDTH]
                    };
                    let inputs: Vec<_> = (0..BATCH * HEADS * sequence * WIDTH)
                        .map(|i| (i as f32 - 31.0) / 8.0)
                        .collect();
                    let ids: Vec<_> = (0..3 * BATCH * sequence)
                        .map(|i| ((i * 2 + i / (BATCH * sequence)) % ROWS) as i64)
                        .collect();
                    let x = Tensor::from_f32(&dims, &inputs)?;
                    let p = Tensor::from_i64(&[3, BATCH, sequence], &ids)?;
                    let result =
                        session.run(&[("x", &x), ("p", &p), ("cos", &cos), ("sin", &sin)])?;
                    let actual = result[0].to_vec_f32();
                    let mut expected = inputs.clone();
                    let streams = if layout == 0 {
                        [0, 1, 1, 2, 2]
                    } else {
                        [0, 1, 2, 0, 1]
                    };
                    for (row, source) in inputs.chunks_exact(WIDTH).enumerate() {
                        let token = if heads_first {
                            (row / (HEADS * sequence)) * sequence + row % sequence
                        } else {
                            row / HEADS
                        };
                        for (pair, stream) in streams.into_iter().enumerate() {
                            let (left, right) = if interleaved {
                                (2 * pair, 2 * pair + 1)
                            } else {
                                (pair, pair + HALF)
                            };
                            let index =
                                ids[stream * BATCH * sequence + token] as usize * HALF + pair;
                            expected[row * WIDTH + left] =
                                0.5 * (source[left] * c[index] - source[right] * s[index]);
                            expected[row * WIDTH + right] =
                                0.5 * (source[right] * c[index] + source[left] * s[index]);
                        }
                    }
                    anyhow::ensure!(
                        actual.len() == expected.len()
                            && actual
                                .iter()
                                .zip(&expected)
                                .all(|(a, b)| (a - b).abs() < 1e-6),
                        "strict MRotaryEmbedding mismatch for heads_first={heads_first}, layout={layout}, interleaved={interleaved}, sequence={sequence}: {actual:?} vs {expected:?}"
                    );
                    if sequence == 1 {
                        let mut invalid = ids.clone();
                        invalid[2 * BATCH * sequence] = i64::MAX;
                        let p = Tensor::from_i64(&[3, BATCH, sequence], &invalid)?;
                        let err = session
                            .run(&[("x", &x), ("p", &p), ("cos", &cos), ("sin", &sin)])
                            .unwrap_err()
                            .to_string();
                        anyhow::ensure!(
                            err.contains(&i64::MAX.to_string()),
                            "invalid stream position lost in error: {err}"
                        );
                    }
                }
            }
        }
    }
    println!(
        "PASS: strict MRotaryEmbedding distinct temporal/height/width positions, both stream layouts and pairings, dynamic sequence and untouched head tail"
    );
    Ok(())
}

fn check_mrotary_packed(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    if !cfg!(target_endian = "little") {
        return Ok(());
    }
    for (dtype, one, half, tie, tail_nan) in [
        (
            DataType::Float16,
            0x3c00u16,
            0x3800u16,
            0x1000u16,
            0x7c01u16,
        ),
        (
            DataType::BFloat16,
            0x3f80u16,
            0x3f00u16,
            0x3b80u16,
            0x7f81u16,
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let x = graph.create_named_value("x", dtype, static_shape([1, 1, 3]));
        let p = graph.create_named_value("p", DataType::Int64, static_shape([3, 1, 1]));
        let c = graph.create_named_value("cos", dtype, static_shape([1, 1]));
        let s = graph.create_named_value("sin", dtype, static_shape([1, 1]));
        let y = graph.create_named_value("y", dtype, static_shape([1, 1, 3]));
        for id in [x, p, c, s] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "MRotaryEmbedding",
            vec![Some(x), Some(p), Some(c), Some(s)],
            vec![y],
        );
        node.set_domain("com.microsoft");
        node.attributes
            .insert("num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("rotary_embedding_dim".into(), Attribute::Int(2));
        node.attributes
            .insert("mrope_section".into(), Attribute::Ints(vec![1, 0, 0]));
        graph.insert_node(node);

        let mut session = build(graph)?;
        let p = Tensor::from_i64(&[3, 1, 1], &[0, 0, 0])?;
        let encode = |words: &[u16]| -> Vec<u8> {
            words.iter().copied().flat_map(u16::to_le_bytes).collect()
        };
        for (activation, cache_cos, cache_sin, expected) in [
            ([one, tie, tail_nan], one, one, [one - 1, one, tail_nan]),
            ([1, 3, 0x8000], half, 0, [0, 2, 0x8000]),
            ([one, 0, tail_nan], 1, 0, [1, 0, tail_nan]),
        ] {
            let x = Tensor::from_raw(dtype, vec![1, 1, 3], &encode(&activation))?;
            let cos = Tensor::from_raw(dtype, vec![1, 1], &encode(&[cache_cos]))?;
            let sin = Tensor::from_raw(dtype, vec![1, 1], &encode(&[cache_sin]))?;
            let result = session.run(&[("x", &x), ("p", &p), ("cos", &cos), ("sin", &sin)])?;
            anyhow::ensure!(
                result[0].as_bytes() == encode(&expected),
                "strict packed {dtype:?} MRotaryEmbedding: expected {expected:x?}, got {:x?}",
                result[0].as_bytes()
            );
        }
    }
    println!(
        "PASS: strict packed FP16/BF16 MRotaryEmbedding, ties-to-even rounding and exact unrotated tail bytes"
    );
    Ok(())
}

fn check_rotary(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let (batch, sequence, heads, width, rotary) = (2, 3, 2, 7, 6);
    let positions = [4_i64, 0, 2, 3, 1, 4];
    for (heads_first, interleaved, indexed, contrib) in [
        (true, false, true, false),
        (false, true, false, false),
        (false, true, true, true),
    ] {
        let input_shape = if heads_first {
            vec![batch, heads, sequence, width]
        } else {
            vec![batch, sequence, heads * width]
        };
        let half = rotary / 2;
        let rows = if indexed { 5 } else { batch * sequence };
        let cache_shape = if indexed {
            vec![rows, half]
        } else {
            vec![batch, sequence, half]
        };
        let input = (0..batch * sequence * heads * width)
            .map(|i| i as f32 + 1.)
            .collect::<Vec<_>>();
        let cosine = (0..rows * half)
            .map(|i| (i % 4) as f32 * 0.25)
            .collect::<Vec<_>>();
        let sine = (0..rows * half)
            .map(|i| ((i + 1) % 5) as f32 * 0.25)
            .collect::<Vec<_>>();
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        graph.set_opset_import("com.microsoft", 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(input_shape.clone()));
        let cos =
            graph.create_named_value("cos", DataType::Float32, static_shape(cache_shape.clone()));
        let sin =
            graph.create_named_value("sin", DataType::Float32, static_shape(cache_shape.clone()));
        let output =
            graph.create_named_value("y", DataType::Float32, static_shape(input_shape.clone()));
        for value in [x, cos, sin] {
            graph.add_input(value);
        }
        graph.add_output(output);
        let mut slots = vec![Some(x), Some(cos), Some(sin)];
        let position_dtype = if contrib {
            DataType::Int32
        } else {
            DataType::Int64
        };
        if indexed {
            let ids = graph.create_named_value(
                "position",
                position_dtype,
                static_shape([batch, sequence]),
            );
            graph.add_input(ids);
            slots.insert(if contrib { 1 } else { 3 }, Some(ids));
        }
        let mut node = Node::new(NodeId(0), "RotaryEmbedding", slots, vec![output]);
        if contrib {
            node.set_domain("com.microsoft");
        }
        node.attributes
            .insert("interleaved".into(), Attribute::Int(i64::from(interleaved)));
        node.attributes
            .insert("rotary_embedding_dim".into(), Attribute::Int(rotary as i64));
        if !heads_first {
            node.attributes
                .insert("num_heads".into(), Attribute::Int(heads as i64));
        }
        graph.insert_node(node);
        let x = Tensor::from_f32(&input_shape, &input)?;
        let cos = Tensor::from_f32(&cache_shape, &cosine)?;
        let sin = Tensor::from_f32(&cache_shape, &sine)?;
        let position_bytes = if contrib {
            positions
                .into_iter()
                .flat_map(|p| (p as i32).to_le_bytes())
                .collect::<Vec<_>>()
        } else {
            positions.into_iter().flat_map(i64::to_le_bytes).collect()
        };
        let position = Tensor::from_raw(position_dtype, vec![batch, sequence], &position_bytes)?;
        let mut feeds = vec![("x", &x), ("cos", &cos), ("sin", &sin)];
        if indexed {
            feeds.push(("position", &position));
        }
        let mut session = build(graph)?;
        let actual = session.run(&feeds)?[0].to_vec_f32();

        let mut expected = input.clone();
        for b in 0..batch {
            for s in 0..sequence {
                for h in 0..heads {
                    let token = b * sequence + s;
                    let cache = if indexed {
                        positions[token] as usize
                    } else {
                        token
                    } * half;
                    let row = if heads_first {
                        (b * heads + h) * sequence + s
                    } else {
                        token * heads + h
                    };
                    for pair in 0..half {
                        let low = row * width + if interleaved { 2 * pair } else { pair };
                        let high = low + if interleaved { 1 } else { half };
                        let c = cosine[cache + pair];
                        let s = sine[cache + pair];
                        expected[low] = input[low] * c - input[high] * s;
                        expected[high] = input[high] * c + input[low] * s;
                    }
                }
            }
        }
        anyhow::ensure!(
            actual == expected,
            "strict RotaryEmbedding heads_first={heads_first} interleaved={interleaved} indexed={indexed}: got {actual:?}, expected {expected:?}"
        );
        if indexed && !contrib {
            let mut bad_positions = positions;
            bad_positions[0] = rows as i64;
            let bytes = bad_positions
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>();
            let position = Tensor::from_raw(DataType::Int64, vec![batch, sequence], &bytes)?;
            let error = session
                .run(&[
                    ("x", &x),
                    ("cos", &cos),
                    ("sin", &sin),
                    ("position", &position),
                ])
                .err()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "RotaryEmbedding unexpectedly accepted an out-of-range position"
                    )
                })?;
            anyhow::ensure!(
                error.to_string().contains("outside cache rows"),
                "unexpected bounds error: {error}"
            );
        }
        println!(
            "PASS: strict RotaryEmbedding heads_first={heads_first} interleaved={interleaved} indexed={indexed}"
        );
    }
    Ok(())
}

fn check_attention(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let mut masked = Graph::new();
    masked.set_opset_import(String::new(), 24);
    let q = masked.create_named_value("q", DataType::Float32, static_shape([1, 2, 2, 3]));
    let k = masked.create_named_value("k", DataType::Float32, static_shape([1, 1, 3, 3]));
    let v = masked.create_named_value("v", DataType::Float32, static_shape([1, 1, 3, 2]));
    let mask = masked.create_named_value("mask", DataType::Bool, static_shape([2, 3]));
    let y = masked.create_named_value("y", DataType::Float32, static_shape([1, 2, 2, 2]));
    for id in [q, k, v, mask] {
        masked.add_input(id);
    }
    masked.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![y],
    );
    node.attributes
        .insert("scale".into(), Attribute::Float(1.0));
    masked.insert_node(node);
    let q = Tensor::from_f32(
        &[1, 2, 2, 3],
        &[0., 0., 0., 1., 0., 0., 0., 0., 0., -1., 0., 0.],
    )?;
    let k = Tensor::from_f32(&[1, 1, 3, 3], &[0., 0., 0., 3_f32.ln(), 0., 0., 0., 0., 0.])?;
    let v = Tensor::from_f32(&[1, 1, 3, 2], &[2., 4., 6., 8., 10., 12.])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 3], &[0, 0, 0, 1, 1, 0])?;
    let actual =
        build(masked)?.run(&[("q", &q), ("k", &k), ("v", &v), ("mask", &mask)])?[0].to_vec_f32();
    let expected = [0., 0., 5., 7., 0., 0., 3., 5.];
    anyhow::ensure!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-5),
        "strict Attention masked GQA: got {actual:?}, expected {expected:?}"
    );
    println!("PASS: strict Attention grouped heads, broadcast mask and fully masked rows");

    let mut cached = Graph::new();
    cached.set_opset_import(String::new(), 24);
    let q = cached.create_named_value("q", DataType::Float32, static_shape([1, 1, 4]));
    let k = cached.create_named_value("k", DataType::Float32, static_shape([1, 1, 2]));
    let v = cached.create_named_value("v", DataType::Float32, static_shape([1, 1, 2]));
    let pk = cached.create_named_value("pk", DataType::Float32, static_shape([1, 1, 2, 2]));
    let pv = cached.create_named_value("pv", DataType::Float32, static_shape([1, 1, 2, 2]));
    let y = cached.create_named_value("y", DataType::Float32, static_shape([1, 1, 4]));
    let new_k = cached.create_named_value("new_k", DataType::Float32, static_shape([1, 1, 3, 2]));
    let new_v = cached.create_named_value("new_v", DataType::Float32, static_shape([1, 1, 3, 2]));
    for id in [q, k, v, pk, pv] {
        cached.add_input(id);
    }
    for id in [y, new_k, new_v] {
        cached.add_output(id);
    }
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, new_k, new_v],
    );
    for (name, value) in [("q_num_heads", 2), ("kv_num_heads", 1), ("is_causal", 1)] {
        node.attributes.insert(name.into(), Attribute::Int(value));
    }
    cached.insert_node(node);
    let q = Tensor::from_f32(&[1, 1, 4], &[0.; 4])?;
    let k = Tensor::from_f32(&[1, 1, 2], &[5., 6.])?;
    let v = Tensor::from_f32(&[1, 1, 2], &[9., 12.])?;
    let pk = Tensor::from_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.])?;
    let pv = Tensor::from_f32(&[1, 1, 2, 2], &[3., 6., 6., 9.])?;
    let actual =
        build(cached)?.run(&[("q", &q), ("k", &k), ("v", &v), ("pk", &pk), ("pv", &pv)])?;
    let y = actual[0].to_vec_f32();
    anyhow::ensure!(
        y.iter()
            .zip([6., 9., 6., 9.])
            .all(|(a, b)| (a - b).abs() < 1e-5)
            && actual[1].to_vec_f32() == [1., 2., 3., 4., 5., 6.]
            && actual[2].to_vec_f32() == [3., 6., 6., 9., 9., 12.],
        "strict cached Attention: got {y:?}, {:?}, {:?}",
        actual[1].to_vec_f32(),
        actual[2].to_vec_f32()
    );
    println!("PASS: strict causal Attention with cached decode and present key/value outputs");
    Ok(())
}

fn check_paged_attention_binding(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    if !cfg!(target_endian = "little") {
        return Ok(());
    }
    let cache_shape = vec![3, 16, 1, 1];
    let int = DataType::Int32;
    let i32_tensor = |dims: Vec<usize>, values: &[i32]| {
        Tensor::from_raw(
            int,
            dims,
            &values
                .iter()
                .copied()
                .flat_map(i32::to_ne_bytes)
                .collect::<Vec<_>>(),
        )
    };
    for (dtype, four, six, eight, twelve, two, noise) in [
        (
            DataType::Float16,
            0x4400u16,
            0x4600u16,
            0x4800u16,
            0x4a00u16,
            0x4000u16,
            0x7c01u16,
        ),
        (
            DataType::BFloat16,
            0x4080u16,
            0x40c0u16,
            0x4100u16,
            0x4140u16,
            0x4000u16,
            0x7f81u16,
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let token = Dim::Symbolic(graph.intern_symbol("tokens"));
        let mut input = |name, dtype, shape| {
            let id = graph.create_named_value(name, dtype, shape);
            graph.add_input(id);
            Some(id)
        };
        let q = input("q", dtype, vec![token, Dim::Static(2)]);
        let k = input("k", dtype, vec![token, Dim::Static(1)]);
        let v = input("v", dtype, vec![token, Dim::Static(1)]);
        let k_cache = input("k_cache", dtype, static_shape(cache_shape.iter().copied()));
        let v_cache = input("v_cache", dtype, static_shape(cache_shape.iter().copied()));
        let cumulative = input("cumulative", int, static_shape([3]));
        let past = input("past", int, static_shape([2]));
        let blocks = input("blocks", int, static_shape([2, 2]));
        let slots = input("slots", int, vec![token]);
        let y = graph.create_named_value("y", dtype, vec![token, Dim::Static(2)]);
        let next_k =
            graph.create_named_value("next_k", dtype, static_shape(cache_shape.iter().copied()));
        let next_v =
            graph.create_named_value("next_v", dtype, static_shape(cache_shape.iter().copied()));
        for output in [y, next_k, next_v] {
            graph.add_output(output);
        }
        let mut node = Node::new(
            NodeId(0),
            "PagedAttention",
            vec![
                q, k, v, k_cache, v_cache, cumulative, past, blocks, None, None, slots,
            ],
            vec![y, next_k, next_v],
        );
        node.set_domain("com.microsoft");
        node.attributes
            .insert("num_heads".into(), Attribute::Int(2));
        node.attributes
            .insert("kv_num_heads".into(), Attribute::Int(1));
        graph.insert_node(node);
        let mut session = build(graph)?;
        let mut bindings = [
            session.allocate_device_binding(
                "k_cache",
                Some("next_k"),
                dtype,
                cache_shape.clone(),
                cache_shape.clone(),
            )?,
            session.allocate_device_binding(
                "v_cache",
                Some("next_v"),
                dtype,
                cache_shape.clone(),
                cache_shape.clone(),
            )?,
        ];
        let encode = |words: &[u16]| {
            words
                .iter()
                .copied()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let mut expected_keys = [0u16; 48];
        expected_keys[0] = noise;
        expected_keys[1] = 0x8000;
        let mut expected_values = expected_keys;
        expected_values[32] = four;
        expected_values[35] = eight;
        bindings[0].write_bytes(0, &encode(&expected_keys))?;
        bindings[1].write_bytes(0, &encode(&expected_values))?;
        let blocks = i32_tensor(vec![2, 2], &[2, 0, 1, 0])?;
        for (step, queries, histories, new_values, physical_slots, expected_context) in [
            (
                0,
                [0, 2, 3],
                [1, 0],
                vec![eight, twelve, two],
                vec![33, 34, 16],
                vec![six, six, eight, eight, two, two],
            ),
            (
                1,
                [0, 1, 2],
                [3, 1],
                vec![eight, six],
                vec![-1, 17],
                vec![eight, eight, four, four],
            ),
        ] {
            let n = new_values.len();
            let q = Tensor::from_raw(dtype, vec![n, 2], &vec![0; n * 4])?;
            let k = Tensor::from_raw(dtype, vec![n, 1], &vec![0; n * 2])?;
            let v = Tensor::from_raw(dtype, vec![n, 1], &encode(&new_values))?;
            let cumulative = i32_tensor(vec![3], &queries)?;
            let past = i32_tensor(vec![2], &histories)?;
            let slots = i32_tensor(vec![n], &physical_slots)?;
            let feeds = [
                ("q", &q),
                ("k", &k),
                ("v", &v),
                ("cumulative", &cumulative),
                ("past", &past),
                ("blocks", &blocks),
                ("slots", &slots),
            ];
            let outputs = session.run_with_device_bindings(&feeds, &mut bindings)?;
            let context = outputs[0]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing PagedAttention context"))?;
            anyhow::ensure!(
                context.as_bytes() == encode(&expected_context),
                "strict {dtype:?} PagedAttention step {step}: expected {expected_context:x?}, got {:x?}",
                context.as_bytes()
            );
            for (&slot, &value) in physical_slots.iter().zip(&new_values) {
                if slot >= 0 {
                    expected_values[slot as usize] = value;
                }
            }
            anyhow::ensure!(bindings[0].read_bytes()? == encode(&expected_keys));
            anyhow::ensure!(bindings[1].read_bytes()? == encode(&expected_values));
            if step == 1 {
                let invalid_slots = i32_tensor(vec![n], &[35, 99])?;
                let mut invalid = feeds;
                invalid[6].1 = &invalid_slots;
                let result = session.run_with_device_bindings(&invalid, &mut bindings);
                let message = result.unwrap_err().to_string();
                anyhow::ensure!(
                    message.contains("slot_mapping[1]"),
                    "invalid slot context vanished: {message}"
                );
                anyhow::ensure!(bindings[0].read_bytes()? == encode(&expected_keys));
                anyhow::ensure!(bindings[1].read_bytes()? == encode(&expected_values));
            }
        }
    }
    println!(
        "PASS: strict PagedAttention uses explicit paired cache bindings, grouped prefill and decode, and leaves both caches intact on invalid updates"
    );
    Ok(())
}

fn check_paged_latent_attention_binding(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    if !cfg!(target_endian = "little") {
        return Ok(());
    }
    let cache_shape = vec![3, 16, 1, 3];
    let i32_tensor = |shape: Vec<usize>, values: &[i32]| {
        Tensor::from_raw(
            DataType::Int32,
            shape,
            &values
                .iter()
                .copied()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    };
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let pack = |values: &[f32]| {
            values
                .iter()
                .flat_map(|&value| {
                    if dtype == DataType::Float16 {
                        half::f16::from_f32(value).to_bits().to_le_bytes()
                    } else {
                        half::bf16::from_f32(value).to_bits().to_le_bytes()
                    }
                })
                .collect::<Vec<_>>()
        };
        let unpack = |values: &[u8]| {
            values
                .chunks_exact(2)
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    if dtype == DataType::Float16 {
                        half::f16::from_bits(bits).to_f32()
                    } else {
                        half::bf16::from_bits(bits).to_f32()
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let token = Dim::Symbolic(graph.intern_symbol("tokens"));
        let mut input = |name, dtype, shape| {
            let id = graph.create_named_value(name, dtype, shape);
            graph.add_input(id);
            Some(id)
        };
        let q = input("q", dtype, vec![token, Dim::Static(6)]);
        let k = input("k", dtype, vec![token, Dim::Static(3)]);
        let k_cache = input("k_cache", dtype, static_shape(cache_shape.iter().copied()));
        let cumulative = input("cumulative", DataType::Int32, static_shape([3]));
        let past = input("past", DataType::Int32, static_shape([2]));
        let blocks = input("blocks", DataType::Int32, static_shape([2, 2]));
        let slots = input("slots", DataType::Int32, vec![token]);
        let y = graph.create_named_value("y", dtype, vec![token, Dim::Static(4)]);
        let next_k =
            graph.create_named_value("next_k", dtype, static_shape(cache_shape.iter().copied()));
        graph.add_output(y);
        graph.add_output(next_k);
        let mut node = Node::new(
            NodeId(0),
            "PagedAttention",
            vec![
                q, k, None, k_cache, None, cumulative, past, blocks, None, None, slots,
            ],
            vec![y, next_k],
        );
        node.set_domain("com.microsoft");
        node.attributes
            .insert("kv_cache_layout".into(), Attribute::String("LATENT".into()));
        node.attributes
            .insert("num_heads".into(), Attribute::Int(2));
        node.attributes
            .insert("kv_num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("v_head_size".into(), Attribute::Int(2));
        node.attributes
            .insert("scale".into(), Attribute::Float(0.5));
        graph.insert_node(node);
        let mut session = build(graph)?;
        let mut bindings = [session.allocate_device_binding(
            "k_cache",
            Some("next_k"),
            dtype,
            cache_shape.clone(),
            cache_shape.clone(),
        )?];

        let mut expected_cache = [[0.0f32; 3]; 48];
        expected_cache[32] = [4.0, 0.0, 1.0];
        expected_cache[35] = [8.0, 1.0, -1.0];
        let mut bytes = pack(expected_cache.as_flattened());
        // Keep an unused page's unusual raw payload intact across all writes.
        let unused = if dtype == DataType::Float16 {
            0x7c01u16
        } else {
            0x7f81
        };
        bytes[..2].copy_from_slice(&unused.to_le_bytes());
        bindings[0].write_bytes(0, &bytes)?;
        let block_table = [2, 0, 1, 0];
        let blocks = i32_tensor(vec![2, 2], &block_table)?;
        for (step, cumulative_rows, history, keys, physical) in [
            (
                "prefill",
                [0, 2, 3],
                [1, 0],
                vec![[8.0, -1.0, -2.0], [12.0, 2.0, 3.0], [2.0, -2.0, 1.0]],
                vec![33, 34, 16],
            ),
            (
                "decode",
                [0, 1, 2],
                [3, 1],
                vec![[99.0, 99.0, 99.0], [6.0, 1.0, 2.0]],
                vec![-1, 17],
            ),
        ] {
            let tokens = keys.len();
            let query = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0];
            let q = Tensor::from_raw(dtype, vec![tokens, 6], &pack(&query.repeat(tokens)))?;
            let k = Tensor::from_raw(dtype, vec![tokens, 3], &pack(keys.as_flattened()))?;
            let cumulative = i32_tensor(vec![3], &cumulative_rows)?;
            let past = i32_tensor(vec![2], &history)?;
            let slots = i32_tensor(vec![tokens], &physical)?;
            let feeds = [
                ("q", &q),
                ("k", &k),
                ("cumulative", &cumulative),
                ("past", &past),
                ("blocks", &blocks),
                ("slots", &slots),
            ];
            for (&slot, key) in physical.iter().zip(&keys) {
                if slot >= 0 {
                    expected_cache[slot as usize] = *key;
                }
            }
            let mut expected = Vec::new();
            for (sequence, range) in cumulative_rows.windows(2).enumerate() {
                let positions = history[sequence] as usize;
                for token in 0..(range[1] - range[0]) as usize {
                    for head in 0..2 {
                        let mut numerator = [0.0f32; 2];
                        let mut denominator = 0.0f32;
                        for logical in 0..=positions + token {
                            let block = block_table[sequence * 2 + logical / 16] as usize;
                            let row = expected_cache[block * 16 + logical % 16];
                            let weight = (0.5 * query[head * 3 + 2] * row[2]).exp();
                            denominator += weight;
                            for (sum, value) in numerator.iter_mut().zip(row) {
                                *sum += weight * value;
                            }
                        }
                        expected.extend(numerator.map(|sum| sum / denominator));
                    }
                }
            }
            let outputs = session.run_with_device_bindings(&feeds, &mut bindings)?;
            let context = outputs[0]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing latent context"))?;
            assert_eq!(context.shape, [tokens, 4]);
            let actual = unpack(context.as_bytes());
            let expected = unpack(&pack(&expected));
            let tolerance = if dtype == DataType::Float16 {
                0.004
            } else {
                0.032
            };
            anyhow::ensure!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, e)| (*a - *e).abs() <= tolerance),
                "{dtype:?} LATENT PagedAttention {step}: expected {expected:?}; got {actual:?}"
            );
            bytes = pack(expected_cache.as_flattened());
            bytes[..2].copy_from_slice(&unused.to_le_bytes());
            assert_eq!(bindings[0].read_bytes()?, bytes);
            if step == "decode" {
                let invalid_slots = i32_tensor(vec![tokens], &[35, 99])?;
                let mut invalid = feeds;
                invalid[5].1 = &invalid_slots;
                let error = session
                    .run_with_device_bindings(&invalid, &mut bindings)
                    .unwrap_err();
                anyhow::ensure!(error.to_string().contains("slot_mapping[1]"));
                assert_eq!(bindings[0].read_bytes()?, bytes);
            }
        }
    }
    println!(
        "PASS: strict LATENT PagedAttention uses one writable cache, scores full keys, reads value prefixes, preserves skipped writes, and validates updates atomically"
    );
    Ok(())
}

fn check_paged_attention_options(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    const DEPTH: usize = 13;
    const OFFSET: usize = 8;
    const EPSILON: f32 = 0.125;
    const SOFTCAP: f32 = 0.5;
    let int = DataType::Int32;
    for (dtype, interleaved, norm, latent) in [
        (DataType::Float16, false, false, true),
        (DataType::BFloat16, true, true, false),
    ] {
        let window = if latent { 0 } else { 1 };
        let narrow = |x: f32| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(x).to_bits()
            } else {
                half::bf16::from_f32(x).to_bits()
            }
        };
        let widen = |bits| {
            if dtype == DataType::Float16 {
                half::f16::from_bits(bits).to_f32()
            } else {
                half::bf16::from_bits(bits).to_f32()
            }
        };
        let encode = |xs: &[f32]| {
            xs.iter()
                .flat_map(|&x| narrow(x).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let floats =
            |shape: Vec<usize>, values: &[f32]| Tensor::from_raw(dtype, shape, &encode(values));
        let ints = |shape: Vec<usize>, values: &[i32]| {
            Tensor::from_raw(
                int,
                shape,
                &values
                    .iter()
                    .flat_map(|&v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };

        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let token = Dim::Symbolic(graph.intern_symbol("tokens"));
        let pages = Dim::Symbolic(graph.intern_symbol("pages"));
        let key_cache_shape = vec![pages, 16.into(), 1.into(), DEPTH.into()];
        let value_cache_shape = vec![pages, 16.into(), 1.into(), 2.into()];
        let mut input = |name, dtype, shape| {
            let id = graph.create_named_value(name, dtype, shape);
            graph.add_input(id);
            Some(id)
        };
        let q = input("q", dtype, vec![token, DEPTH.into()]);
        let k = input("k", dtype, vec![token, DEPTH.into()]);
        let cache = input("cache", dtype, key_cache_shape.clone());
        let v = (!latent)
            .then(|| input("v", dtype, vec![token, 2.into()]))
            .flatten();
        let v_cache = (!latent)
            .then(|| input("v_cache", dtype, value_cache_shape.clone()))
            .flatten();
        let cumulative = input("cumulative", int, static_shape([2]));
        let past = input("past", int, static_shape([1]));
        let blocks = input("blocks", int, static_shape([1, 1]));
        let cos = input("cos", dtype, static_shape([2, 2]));
        let sin = input("sin", dtype, static_shape([2, 2]));
        let sink = input("sink", dtype, static_shape([1]));
        let q_norm = norm
            .then(|| input("q_norm", dtype, static_shape([DEPTH])))
            .flatten();
        let k_norm = norm
            .then(|| input("k_norm", dtype, static_shape([DEPTH])))
            .flatten();
        let metadata = input("metadata", int, static_shape([2]));

        let y = graph.create_named_value("y", dtype, vec![token, 2.into()]);
        let next = graph.create_named_value("next", dtype, key_cache_shape);
        graph.add_output(y);
        graph.add_output(next);
        let mut outputs = vec![y, next];
        if !latent {
            let next_v = graph.create_named_value("next_v", dtype, value_cache_shape);
            outputs.push(next_v);
            graph.add_output(next_v);
        }
        let mut node = Node::new(
            NodeId(0),
            "PagedAttention",
            vec![
                q, k, v, cache, v_cache, cumulative, past, blocks, cos, sin, None, sink, q_norm,
                k_norm, None, None, metadata,
            ],
            outputs,
        );
        node.set_domain("com.microsoft");
        for (key, value) in [
            (
                "kv_cache_layout",
                Attribute::String(if latent { "LATENT" } else { "SEPARATE" }.into()),
            ),
            ("num_heads", Attribute::Int(1)),
            ("kv_num_heads", Attribute::Int(1)),
            ("v_head_size", Attribute::Int(2)),
            ("do_rotary", Attribute::Int(1)),
            ("rotary_offset", Attribute::Int(OFFSET as i64)),
            ("rotary_interleaved", Attribute::Int(i64::from(interleaved))),
            ("qk_norm_epsilon", Attribute::Float(EPSILON)),
            ("local_window_size", Attribute::Int(window)),
            ("softcap", Attribute::Float(SOFTCAP)),
            ("scale", Attribute::Float(0.5)),
        ] {
            node.attributes.insert(key.into(), value);
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        for page_count in [1, 2] {
            let cache_shape = vec![page_count, 16, 1, DEPTH];
            let mut bindings = vec![session.allocate_device_binding(
                "cache",
                Some("next"),
                dtype,
                cache_shape.clone(),
                cache_shape.clone(),
            )?];
            if !latent {
                let value_cache_shape = vec![page_count, 16, 1, 2];
                bindings.push(session.allocate_device_binding(
                    "v_cache",
                    Some("next_v"),
                    dtype,
                    value_cache_shape.clone(),
                    value_cache_shape,
                )?);
            }
            let physical_block = page_count - 1;
            let mut values = vec![[0.0f32; 2]; page_count * 16];
            values[physical_block * 16] = [3.0, 4.0];
            let new_value = [-3.0, 2.0];
            if !latent {
                bindings[1].write_bytes(0, &encode(values.as_flattened()))?;
            }
            let mut cache = vec![[0.0f32; DEPTH]; page_count * 16];
            let prefix = &mut cache[physical_block * 16];
            prefix[0] = 2.0;
            prefix[1] = -1.0;
            prefix[OFFSET] = -1.0;
            prefix[OFFSET + 1] = 1.0;
            let mut cache_bytes = encode(cache.as_flattened());
            bindings[0].write_bytes(0, &cache_bytes)?;
            let mut q = [0.0f32; DEPTH];
            q[OFFSET] = 1.0;
            q[OFFSET + 1] = 2.0;
            let mut k = [0.0f32; DEPTH];
            k[0] = 1.0;
            k[1] = 3.0;
            k[OFFSET] = 1.0;
            k[OFFSET + 1] = 2.0;
            k[OFFSET + 2] = -1.0;
            k[DEPTH - 1] = -0.0;
            let normalize = |mut row: [f32; DEPTH], weight: &[f32; DEPTH]| {
                if norm {
                    let rms =
                        (row.iter().map(|x| x * x).sum::<f32>() / DEPTH as f32 + EPSILON).sqrt();
                    for (x, w) in row.iter_mut().zip(weight) {
                        *x = *x / rms * w;
                    }
                }
                row
            };
            let rotate = |mut row: [f32; DEPTH]| {
                // Absolute position 1 rotates the first pair by 90° and leaves the second unchanged.
                let partner = OFFSET + if interleaved { 1 } else { 2 };
                (row[OFFSET], row[partner]) = (-row[partner], row[OFFSET]);
                row
            };
            let mut q_weights = [1.0; DEPTH];
            q_weights[OFFSET] = 2.0;
            let mut k_weights = [1.0; DEPTH];
            k_weights[1] = 0.5;
            let rotated_q = rotate(normalize(q, &q_weights));
            let rotated_k = rotate(normalize(k, &k_weights)).map(|x| widen(narrow(x)));
            let preserved_prefix = cache[physical_block * 16];
            let score = |row: [f32; DEPTH]| {
                let scaled = rotated_q.iter().zip(row).map(|(q, k)| q * k).sum::<f32>() * 0.5;
                SOFTCAP * (scaled / SOFTCAP).tanh()
            };
            let w0 = if window == 0 {
                0.0
            } else {
                score(preserved_prefix).exp()
            };
            let w1 = score(rotated_k).exp();
            let ws = 0.5f32.exp();
            let expected = [0, 1].map(|i| {
                let previous = if latent {
                    preserved_prefix[i]
                } else {
                    values[physical_block * 16][i]
                };
                let current = if latent { rotated_k[i] } else { new_value[i] };
                (w0 * previous + w1 * current) / (w0 + w1 + ws)
            });

            let q = floats(vec![1, DEPTH], &q)?;
            let k = floats(vec![1, DEPTH], &k)?;
            let v = floats(vec![1, 2], &new_value)?;
            let cumulative = ints(vec![2], &[0, 1])?;
            let past = ints(vec![1], &[1])?;
            let blocks = ints(vec![1, 1], &[physical_block as i32])?;
            let cos = floats(vec![2, 2], &[1.0, 1.0, 0.0, 1.0])?;
            let sin = floats(vec![2, 2], &[0.0, 0.0, 1.0, 0.0])?;
            let sink = floats(vec![1], &[0.5])?;
            let q_norm = floats(vec![DEPTH], &q_weights)?;
            let k_norm = floats(vec![DEPTH], &k_weights)?;
            let metadata = ints(vec![2], &[1, 2])?;
            let mut feeds = vec![
                ("q", &q),
                ("k", &k),
                ("cumulative", &cumulative),
                ("past", &past),
                ("blocks", &blocks),
                ("cos", &cos),
                ("sin", &sin),
                ("sink", &sink),
                ("metadata", &metadata),
            ];
            if norm {
                feeds.extend([("q_norm", &q_norm), ("k_norm", &k_norm)]);
            }
            if !latent {
                feeds.push(("v", &v));
            }
            let outputs = session.run_with_device_bindings(&feeds, &mut bindings)?;
            let context = outputs[0]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rotary/sink context"))?;
            assert_eq!(context.shape, [1, 2]);
            let actual = context
                .as_bytes()
                .chunks_exact(2)
                .map(|bytes| widen(u16::from_le_bytes([bytes[0], bytes[1]])))
                .collect::<Vec<_>>();
            let tolerance = if norm { 0.012 } else { 0.002 };
            anyhow::ensure!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, e)| (*a - e).abs() < tolerance),
                "{dtype:?} rotary, norm, and sink attention expected {expected:?}; got {actual:?}"
            );
            cache[physical_block * 16 + 1] = rotated_k;
            cache_bytes = encode(cache.as_flattened());
            assert_eq!(
                bindings[0].read_bytes()?,
                cache_bytes,
                "{dtype:?} rotary cache bytes"
            );

            if !latent {
                values[physical_block * 16 + 1] = new_value;
                assert_eq!(bindings[1].read_bytes()?, encode(values.as_flattened()));
            }
            // A plugin lane retires after a validation failure.
            if page_count == 2 {
                let invalid_past = ints(vec![1], &[2])?;
                feeds[3].1 = &invalid_past;
                let error = session
                    .run_with_device_bindings(&feeds, &mut bindings)
                    .unwrap_err();
                anyhow::ensure!(error.to_string().contains("requires rotary positions"));
                assert_eq!(bindings[0].read_bytes()?, cache_bytes);
                if !latent {
                    assert_eq!(bindings[1].read_bytes()?, encode(values.as_flattened()));
                }
            }
        }
    }
    println!(
        "PASS: strict PagedAttention offset rotary, head sinks, Q/K normalization, symbolic cache pages, window and softcap"
    );
    Ok(())
}

fn check_cdist_and_inverse(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for metric in [None, Some("sqeuclidean"), Some("euclidean")] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let m = Dim::Symbolic(graph.intern_symbol("left_rows"));
        let k = Dim::Symbolic(graph.intern_symbol("right_rows"));
        let n = Dim::Symbolic(graph.intern_symbol("coordinates"));
        let a = graph.create_named_value("a", DataType::Float32, vec![m, n]);
        let b = graph.create_named_value("b", DataType::Float32, vec![k, n]);
        let y = graph.create_named_value("y", DataType::Float32, vec![m, k]);
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(y);
        let mut op = Node::new(NodeId(0), "CDist", vec![Some(a), Some(b)], vec![y]);
        op.set_domain("com.microsoft");
        if let Some(metric) = metric {
            op.attributes
                .insert("metric".into(), Attribute::String(metric.into()));
        }
        graph.insert_node(op);
        let mut session = build(graph)
            .with_context(|| format!("build strict CDist session for metric {metric:?}"))?;
        let assert_case = |session: &mut InferenceSession,
                           a: Tensor,
                           b: Tensor,
                           expected: &[f32]|
         -> anyhow::Result<()> {
            let outputs = session.run(&[("a", &a), ("b", &b)])?;
            assert_eq!(outputs[0].shape, [a.shape[0], b.shape[0]]);
            let values = outputs[0].to_vec_f32();
            for (a, e) in values.into_iter().zip(expected) {
                let expected = if metric == Some("euclidean") {
                    e.sqrt()
                } else {
                    *e
                };
                if expected.is_nan() {
                    assert!(a.is_nan(), "CDist must propagate NaN");
                } else {
                    assert_eq!(
                        a.to_bits(),
                        expected.to_bits(),
                        "CDist {metric:?}: {a} != {expected}"
                    );
                }
            }
            Ok(())
        };
        assert_case(
            &mut session,
            Tensor::from_f32(&[2, 2], &[100_000., -100_000., 100_001., -100_000.])?,
            Tensor::from_f32(
                &[3, 2],
                &[100_001., -100_000., 100_003., -99_996., 100_000., -100_000.],
            )?,
            &[1., 25., 0., 0., 20., 1.],
        )?;
        assert_case(
            &mut session,
            Tensor::from_f32(&[1, 1], &[f32::INFINITY])?,
            Tensor::from_f32(&[2, 1], &[f32::INFINITY, 0.])?,
            &[f32::NAN, f32::INFINITY],
        )?;
        let tiny = f32::from_bits(57 << 23); // 2^-70, whose square is subnormal.
        let half_tie = f32::from_bits(52 << 23); // 2^-75.
        let normal_root = f32::from_bits(64 << 23); // 2^-63.
        assert_case(
            &mut session,
            Tensor::from_f32(&[1, 2], &[0., 0.])?,
            Tensor::from_f32(&[3, 2], &[tiny, tiny, normal_root, tiny, half_tie, 0.])?,
            &[f32::from_bits(1024), f32::from_bits(0x0080_0200), 0.],
        )?;
        assert_case(
            &mut session,
            Tensor::from_f32(&[2, 0], &[])?,
            Tensor::from_f32(&[3, 0], &[])?,
            &[0.; 6],
        )?;
        assert_case(
            &mut session,
            Tensor::from_f32(&[0, 3], &[])?,
            Tensor::from_f32(&[1, 3], &[1., 2., 3.])?,
            &[],
        )?;
    }
    let inverse_graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let batch = Dim::Symbolic(graph.intern_symbol("batch"));
        let order = Dim::Symbolic(graph.intern_symbol("order"));
        let x = graph.create_named_value("x", DataType::Float32, vec![batch, order, order]);
        let y = graph.create_named_value("y", DataType::Float32, vec![batch, order, order]);
        graph.add_input(x);
        graph.add_output(y);
        let mut op = Node::new(NodeId(0), "Inverse", vec![Some(x)], vec![y]);
        op.set_domain("com.microsoft");
        graph.insert_node(op);
        graph
    };
    let mut session = build(inverse_graph()).context("build strict Inverse session")?;
    for (batch, order, x) in [
        (2, 2, vec![0., 2., 1., 3., 4., 7., 2., 6.]),
        (1, 3, vec![0., 2., 1., 0., 1., 3., 2., 4., 5.]),
        (1, 1, vec![1.0e-30]),
        (2, 0, vec![]),
        (0, 50_000, vec![]),
    ] {
        let shape = [batch, order, order];
        let tensor = Tensor::from_f32(&shape, &x)?;
        let outputs = session.run(&[("x", &tensor)])?;
        assert_eq!(outputs[0].shape, shape);
        let actual = outputs[0].to_vec_f32();
        for i in 0..batch {
            for row in 0..order {
                for col in 0..order {
                    let base = i * order * order;
                    for (a, b) in [(&x, &actual), (&actual, &x)] {
                        let sum = (0..order)
                            .map(|k| a[base + row * order + k] * b[base + k * order + col])
                            .sum::<f32>();
                        let expected = if row == col { 1.0 } else { 0.0 };
                        anyhow::ensure!(
                            (sum - expected).abs() < 1.0e-5,
                            "Inverse batch {i}, residual ({row},{col}) is {sum} instead of {expected}"
                        );
                    }
                }
            }
        }
    }
    let mut cpu = InferenceSession::builder()
        .model_graph(inverse_graph(), Arc::new(Default::default()))
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build()?;
    for exponent in [100, 127] {
        let s = 2.0_f32.powi(exponent);
        let reciprocal = s.recip();
        let x = Tensor::from_f32(&[1, 2, 2], &[reciprocal, s, 0., s])?;
        let reference = cpu.run(&[("x", &x)])?;
        assert_eq!(reference[0].to_vec_f32(), [s, -s, 0., reciprocal]);
        let outputs = session.run(&[("x", &x)])?;
        assert_eq!(
            outputs[0].to_vec_f32(),
            reference[0].to_vec_f32(),
            "Inverse must not overflow on a finite representable result with s=2^{exponent}"
        );
    }
    let input = [
        [
            0x0080_0000,
            0x8000_1000,
            0x8000_1000,
            0x8000_1000,
            0x817f_fffd,
        ],
        [0, 0x0080_0000, 0, 0, 0x8000_0a00],
        [0, 0, 0x0080_0000, 0, 0x8000_0a00],
        [0, 0, 0, 0x0080_0000, 0x8000_0c00],
        [0, 0, 0, 0, 0x0080_0000],
    ];
    let expected = [
        [
            0x7e80_0000,
            0x7900_0000,
            0x7900_0000,
            0x7900_0000,
            0x7f7f_ffff,
        ],
        [0, 0x7e80_0000, 0, 0, 0x78a0_0000],
        [0, 0, 0x7e80_0000, 0, 0x78a0_0000],
        [0, 0, 0, 0x7e80_0000, 0x78c0_0000],
        [0, 0, 0, 0, 0x7e80_0000],
    ];
    let mut input = input.map(|row| row.map(f32::from_bits));
    let x = Tensor::from_f32(&[1, 5, 5], input.as_flattened())?;
    let outputs = session
        .run(&[("x", &x)])
        .context("invert the triangular matrix with an exact FP32 maximum entry")?;
    assert_eq!(
        outputs[0]
            .to_vec_f32()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        expected.as_flattened(),
    );
    // One input ULP raises the exact top-right inverse entry to 2^128.
    input[0][4] = f32::from_bits(0x817f_fffe);
    let x = Tensor::from_f32(&[1, 5, 5], input.as_flattened())?;
    let error = session.run(&[("x", &x)]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("batch matrix 0: GPU solve did not produce a finite FP32 candidate"),
        "{error}"
    );
    for (bad, reason) in [
        ([1., 2., 2., 4.], "zero pivot in GPU elimination"),
        ([f32::INFINITY, 0., 0., 1.], "nonfinite input"),
    ] {
        let mut session = build(inverse_graph())?;
        let x = Tensor::from_f32(
            &[2, 2, 2],
            &[1., 0., 0., 1., bad[0], bad[1], bad[2], bad[3]],
        )?;
        let error = session.run(&[("x", &x)]).unwrap_err();
        let expected = format!("batch matrix 1: {reason}");
        let message = error.to_string();
        anyhow::ensure!(
            message.contains("pkg.torch.aten::linalg_inv") && message.contains(&expected),
            "Lowered Inverse must report the failing matrix: {error}"
        );
    }
    println!(
        "PASS: strict FP32 CDist and batched Inverse, dynamic shapes, empty dimensions, and explicit errors"
    );
    Ok(())
}

fn check_matrix_cpu_fallback(
    strict: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    library: &std::path::Path,
    device: &str,
) -> anyhow::Result<()> {
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let fallback = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            library.to_owned(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )?,
        cpu,
    )?);
    let f64_tensor = |shape: &[usize], data: &[f64]| {
        let bytes: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float64, shape.to_vec(), &bytes)
    };
    for (op, dtype) in [
        ("CDist", DataType::Float64),
        ("Inverse", DataType::Float64),
        ("Inverse", DataType::Float32),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let mut values = Vec::new();
        let mut feeds = Vec::new();
        let (domain, lowered_op) = if op == "CDist" {
            ("com.microsoft", "CDist")
        } else {
            (nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN, "linalg_inv")
        };
        let (matrix_shape, expected) = match (op, dtype) {
            ("CDist", DataType::Float64) => {
                let shape = static_shape([1, 1]);
                let large = 2f64.powi(40);
                for (name, value) in [("a", large), ("b", large + 0.125)] {
                    let id = graph.create_named_value(name, dtype, shape.clone());
                    values.push(Some(id));
                    graph.add_input(id);
                    feeds.push((name, f64_tensor(&[1, 1], &[value])?));
                }
                (shape, f64_tensor(&[1, 1], &[0.015625])?)
            }
            ("Inverse", DataType::Float64) => {
                let shape = static_shape([1, 1]);
                let fine = 1.0 + 2f64.powi(-35);
                let id = graph.create_named_value("x", dtype, shape.clone());
                values.push(Some(id));
                graph.add_input(id);
                feeds.push(("x", f64_tensor(&[1, 1], &[fine])?));
                (shape, f64_tensor(&[1, 1], &[fine.recip()])?)
            }
            ("Inverse", DataType::Float32) => {
                let order = 257;
                let batch = Dim::Symbolic(graph.intern_symbol("batch"));
                let shape = vec![batch, order.into(), order.into()];
                let id = graph.create_named_value("x", dtype, shape.clone());
                values.push(Some(id));
                graph.add_input(id);
                let mut identity = vec![0.; order * order];
                for i in 0..order {
                    identity[i * (order + 1)] = 1.;
                }
                let identity = Tensor::from_f32(&[1, order, order], &identity)?;
                feeds.push(("x", identity.clone()));
                (shape, identity)
            }
            _ => unreachable!("fixture matrix operator and dtype"),
        };
        let y = graph.create_named_value("y", dtype, matrix_shape);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, values, vec![y]);
        node.set_domain("com.microsoft");
        graph.insert_node(node);
        // The plugin bridge requires at least one accelerator claim in a
        // mixed Session. Include an independent FP32 chain to exercise both.
        graph.set_opset_import(String::new(), 18);
        let a = graph.create_named_value("gpu_a", DataType::Float32, static_shape([2]));
        let b = graph.create_named_value("gpu_b", DataType::Float32, static_shape([2]));
        let sum = graph.create_named_value("gpu_sum", DataType::Float32, static_shape([2]));
        let gpu = graph.create_named_value("gpu_y", DataType::Float32, static_shape([2]));
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(gpu);
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(a), Some(b)],
            vec![sum],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "Mul",
            vec![Some(sum), Some(b)],
            vec![gpu],
        ));
        feeds.push(("gpu_a", Tensor::from_f32(&[2], &[1., 2.])?));
        feeds.push(("gpu_b", Tensor::from_f32(&[2], &[3., 4.])?));
        let error = strict(graph.clone()).err().with_context(|| {
            format!("strict Drift must reject {dtype:?} {domain}::{lowered_op}")
        })?;
        let message = format!("{error:#}");
        assert!(
            message.contains("CPU fallback is disabled")
                && message.contains(&format!("({lowered_op})")),
            "strict Drift must reject {dtype:?} {domain}::{lowered_op}: {message}"
        );
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(fallback.clone())
            .build()?;
        let graph = session.graph();
        assert_eq!(graph.nodes().len(), 2);
        let [matrix_output, gpu_output] = graph.outputs() else {
            anyhow::bail!("mixed {op} session must retain both graph outputs");
        };
        let matrix = graph.node(
            graph
                .value(*matrix_output)
                .producer()
                .context("find the CPU producer of matrix output y")?,
        );
        let gpu = graph.node(
            graph
                .value(*gpu_output)
                .producer()
                .context("find the Drift producer of FP32 output gpu_y")?,
        );
        assert_eq!(gpu.op_type, "NativePluginFused");
        assert_eq!(
            (
                matrix.domain(),
                matrix.op_type.as_str(),
                graph.effective_opset(matrix)
            ),
            (domain, lowered_op, Some(1)),
            "the canonical {dtype:?} matrix operator must remain outside the Drift partition"
        );
        // The plugin dispatches unfused operators to its CPU provider in this session.
        assert!(
            matrix
                .device
                .is_none_or(|device| device.device_type == nxrt_ir::DeviceType::Cpu),
            "{domain}::{lowered_op} must remain on CPU, got {:?}",
            matrix.device
        );
        let inputs: Vec<_> = feeds.iter().map(|(name, tensor)| (*name, tensor)).collect();
        let output = session.run(&inputs)?;
        assert_eq!(output[0].dtype, dtype);
        assert_eq!(output[0].shape, expected.shape);
        assert_eq!(output[0].as_bytes(), expected.as_bytes());
        assert_eq!(output[1].to_vec_f32(), [12., 24.]);
    }
    println!(
        "PASS: strict Drift rejects FP64 CDist/Inverse and oversized symbolic FP32 Inverse; mixed sessions route all three to CPU"
    );
    Ok(())
}

fn check_sum_to_shape(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let graph = |dtype, rank: usize| {
        let mut graph = Graph::new();
        graph.set_opset_import("pkg.onnax", 1);
        let prefix = Dim::Symbolic(graph.intern_symbol("prefix"));
        let output = (0..rank)
            .map(|i| Dim::Symbolic(graph.intern_symbol(&format!("output_{i}"))))
            .collect::<Vec<_>>();
        let x = graph.create_named_value(
            "gradient",
            dtype,
            vec![prefix, 3.into(), 2.into(), 2.into(), 3.into()],
        );
        let shape = graph.create_named_value("target", DataType::Int64, static_shape([rank]));
        let y = graph.create_named_value("y", dtype, output);
        graph.add_input(x);
        graph.add_input(shape);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "SumToShape", vec![Some(x), Some(shape)], vec![y]);
        node.set_domain("pkg.onnax");
        graph.insert_node(node);
        graph
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let data = |shape: Vec<usize>, values: &[f32]| {
            let bytes = if dtype == DataType::Float32 {
                values
                    .iter()
                    .flat_map(|&v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            } else {
                values
                    .iter()
                    .flat_map(|&v| {
                        let bits = if dtype == DataType::Float16 {
                            half::f16::from_f32(v).to_bits()
                        } else {
                            half::bf16::from_f32(v).to_bits()
                        };
                        bits.to_le_bytes()
                    })
                    .collect()
            };
            Tensor::from_raw(dtype, shape, &bytes)
        };
        let target = |dims: &[i64]| {
            Tensor::from_raw(
                DataType::Int64,
                vec![dims.len()],
                &dims
                    .iter()
                    .flat_map(|&dimension| dimension.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        let mut session = build(graph(dtype, 2))?;
        let values = (0..72).map(|i| (i % 6) as f32).collect::<Vec<_>>();
        let gradient = data(vec![2, 3, 2, 2, 3], &values)?;
        for (shape, expected) in [
            ([1, 3], vec![36., 60., 84.]),
            ([2, 1], vec![36., 144.]),
            ([2, 3], vec![0., 12., 24., 36., 48., 60.]),
        ] {
            let shape_input = target(&shape)?;
            let output = session.run(&[("gradient", &gradient), ("target", &shape_input)])?;
            let expected = data(shape.map(|v| v as usize).to_vec(), &expected)?;
            assert_eq!(output[0].shape, expected.shape);
            assert_eq!(
                output[0].as_bytes(),
                expected.as_bytes(),
                "{dtype:?} {shape:?}"
            );
        }
        let empty = data(vec![0, 3, 2, 2, 3], &[])?;
        let shape = target(&[1, 3])?;
        let zero = session.run(&[("gradient", &empty), ("target", &shape)])?;
        assert_eq!(zero[0].shape, [1, 3]);
        assert!(zero[0].as_bytes().iter().all(|&value| value == 0));

        let mut scalar_session = build(graph(dtype, 0))?;
        let shape = target(&[])?;
        let output = scalar_session.run(&[("gradient", &gradient), ("target", &shape)])?;
        let sum = data(vec![], &[180.])?;
        assert!(output[0].shape.is_empty());
        assert_eq!(output[0].as_bytes(), sum.as_bytes());

        let bad_shape = target(&[1, 2])?;
        let error = session
            .run(&[("gradient", &gradient), ("target", &bad_shape)])
            .unwrap_err();
        assert!(error.to_string().contains("cannot broadcast"), "{error}");
    }
    println!(
        "PASS: strict SumToShape for FP32, FP16 and BF16 with live shape values, rank-five data, scalar and empty contractions"
    );
    Ok(())
}

fn check_sum_to_shape_model_bytes(path: &std::path::Path, device: &str) -> anyhow::Result<()> {
    use nxrt_ir::{onnax, onnx};
    use nxrt_loader::{Model, encode_model};
    use nxrt_session::plugin_interop::is_plugin_fused_node;
    use prost::Message as _;

    let model = |dtype, spoofed: bool| -> anyhow::Result<Vec<u8>> {
        let mut graph = Graph::new();
        graph.set_opset_import("pkg.onnax", 1);
        graph.set_opset_import(String::new(), 18);
        let x = graph.create_named_value("x", dtype, static_shape([2, 2]));
        let shape = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
        let y =
            graph.create_named_value("y", dtype, static_shape([if spoofed { 2 } else { 1 }, 2]));
        graph.add_input(x);
        graph.add_input(shape);
        graph.add_output(y);
        let mut call = Node::new(NodeId(0), "SumToShape", vec![Some(x), Some(shape)], vec![y]);
        call.set_domain("pkg.onnax");
        graph.insert_node(call);

        let mut proto = onnx::ModelProto::decode(encode_model(&Model::new(&graph))?.as_slice())?;
        let mut function = onnax::sum_to_shape_template(18);
        if spoofed {
            function.node = vec![onnx::NodeProto {
                op_type: "Neg".into(),
                input: vec![function.input[0].clone()],
                output: function.output.clone(),
                ..Default::default()
            }];
        }
        proto.functions.push(function);
        Ok(proto.encode_to_vec())
    };
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let provider = |placement| {
        PluginExecutionProvider::new(
            nxrt_session::plugin_interop::NativePluginSpec::host(
                path.to_path_buf(),
                Some(format!("ml_drift:{device}")),
                "ml_drift",
                device,
                Default::default(),
                placement,
            )?,
            cpu.clone(),
        )
    };
    let target = Tensor::from_raw(
        DataType::Int64,
        vec![2],
        &[1i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
    )?;
    let mut strict = InferenceSession::builder()
        .model_bytes(model(DataType::Float32, false)?)
        .execution_provider(Arc::new(provider(
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?))
        .build()
        .context("build retained FP32 SumToShape ONNX model")?;
    let x = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    assert_eq!(
        strict.run(&[("x", &x), ("shape", &target)])?[0].to_vec_f32(),
        [4., 6.]
    );
    assert_eq!(
        strict
            .graph()
            .nodes()
            .values()
            .filter(|node| is_plugin_fused_node(node))
            .count(),
        1
    );
    assert_eq!(strict.graph().num_nodes(), 1);

    let mut spoofed = InferenceSession::builder()
        .model_bytes(model(DataType::Float32, true)?)
        .execution_provider(Arc::new(provider(
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?))
        .build()
        .context("build ONNX function with reserved name and different body")?;
    let x = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let spoofed_output = spoofed.run(&[("x", &x), ("shape", &target)])?;
    assert_eq!(spoofed_output[0].shape, [2, 2]);
    assert_eq!(spoofed_output[0].to_vec_f32(), [-1., -2., -3., -4.]);
    let bytes = model(DataType::Float32, true)?;
    let (mut graph, weights) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &bytes,
        std::path::Path::new("."),
        &|_, _, _, _, _| true,
        &Default::default(),
    )?;
    let function = graph.model_functions.values_mut().next().unwrap();
    // The declaration is valid, but programmatic callers can independently
    // mutate the executable body. The provider must check the body too.
    function.declaration = onnax::sum_to_shape_template(18);
    let mut reflected = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(Arc::new(provider(
            nxrt_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )?))
        .build()
        .context("build reflected function with a changed executable body")?;
    let output = reflected.run(&[("x", &x), ("shape", &target)])?;
    assert_eq!(output[0].to_vec_f32(), [-1., -2., -3., -4.]);
    assert!(
        reflected
            .graph()
            .nodes()
            .values()
            .all(|node| node.domain() != "pkg.onnax")
    );
    use nxrt_ep_api::ExecutionProvider as _;
    let mut shadowed = onnx::ModelProto::decode(model(DataType::Float32, false)?.as_slice())?;
    shadowed.functions.push(onnx::FunctionProto {
        name: "ReduceSum".into(),
        domain: String::new(),
        input: vec!["Data".into(), "Axes".into()],
        output: vec!["Shadowed".into()],
        node: vec![onnx::NodeProto {
            op_type: "Neg".into(),
            input: vec!["Data".into()],
            output: vec!["Shadowed".into()],
            ..Default::default()
        }],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        ..Default::default()
    });
    let plugin = provider(nxrt_session::plugin_interop::HostPluginPlacement::Exclusive)?;
    let guard_observed = std::cell::Cell::new(false);
    let (inlined, _) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &shadowed.encode_to_vec(),
        std::path::Path::new("."),
        &|node, opset, dtypes, function, has_local_calls| {
            if node.domain() == "pkg.onnax" && node.op_type == "SumToShape" {
                guard_observed.set(has_local_calls);
            }
            plugin.retains_model_function(node, opset, dtypes, function, has_local_calls)
        },
        &Default::default(),
    )?;
    assert!(guard_observed.get());
    assert!(
        inlined
            .nodes()
            .values()
            .all(|node| node.domain() != "pkg.onnax")
    );
    assert!(
        inlined
            .nodes()
            .values()
            .any(|node| node.is_default_domain() && node.op_type == "Neg")
    );
    println!(
        "PASS: SumToShape verifies serialized and reflected local function bodies before GPU claiming"
    );
    Ok(())
}

fn check_attention_vjp(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (rank, depth, recompute, sk, mask) in
        [(3usize, 8usize, false, 3usize, 1), (4, 32, true, 2, 0)]
    {
        let mut graph = Graph::new();
        graph.set_opset_import("pkg.onnax", 1);
        let (sqv, skv) = (
            Dim::Symbolic(graph.intern_symbol("queries")),
            Dim::Symbolic(graph.intern_symbol("keys")),
        );
        let q_shape = if rank == 3 {
            vec![1.into(), sqv, (2 * depth).into()]
        } else {
            vec![1.into(), 2.into(), sqv, depth.into()]
        };
        let k_shape = if rank == 3 {
            vec![1.into(), skv, depth.into()]
        } else {
            vec![1.into(), 1.into(), skv, depth.into()]
        };
        let mut input = |name, shape| {
            let value = graph.create_named_value(name, DataType::Float32, shape);
            graph.add_input(value);
            Some(value)
        };
        let q = input("q", q_shape.clone());
        let k = input("k", k_shape.clone());
        let v = input("v", k_shape.clone());
        let y = (!recompute).then(|| input("y", q_shape.clone())).flatten();
        let g = input("g", q_shape.clone());
        let mask_shape = if mask == 1 {
            vec![sqv, skv]
        } else {
            static_shape([1])
        };
        let m = graph.create_named_value("mask", DataType::Bool, mask_shape);
        graph.add_input(m);
        let dq = graph.create_named_value("dq", DataType::Float32, q_shape);
        let dv = graph.create_named_value("dv", DataType::Float32, k_shape);
        graph.add_output(dq);
        graph.add_output(dv);
        let mut inputs = vec![q, k, v];
        inputs.extend(y.map(Some));
        inputs.extend([g, Some(m)]);
        let prefix = if recompute {
            "AttentionVJPRecompute"
        } else {
            "AttentionVJP"
        };
        let op = format!(
            "{prefix}_r{rank}_q2_k1_d{depth}_s3f000000_c{}_o02_m{mask}_0123456789abcdef",
            i32::from(recompute)
        );
        let mut node = Node::new(NodeId(0), op, inputs, vec![dq, dv]);
        node.set_domain("pkg.onnax");
        graph.insert_node(node);
        let mut session = build(graph)?;

        let q_shape = if rank == 3 {
            vec![1, 2, 2 * depth]
        } else {
            vec![1, 2, 2, depth]
        };
        let k_shape = if rank == 3 {
            vec![1, sk, depth]
        } else {
            vec![1, 1, sk, depth]
        };
        let q = Tensor::from_f32(&q_shape, &vec![0.; 4 * depth])?;
        let mut k = vec![0.; sk * depth];
        let mut v = vec![0.; sk * depth];
        for i in 0..sk {
            k[i * depth] = (2 * i) as f32;
            v[i * depth] = (2 + 4 * i) as f32;
        }
        let k = Tensor::from_f32(&k_shape, &k)?;
        let v = Tensor::from_f32(&k_shape, &v)?;
        let mut g = vec![0.; 4 * depth];
        for row in 0..4 {
            g[row * depth] = 1.;
        }
        let g = Tensor::from_f32(&q_shape, &g)?;
        let mut y = vec![0.; 4 * depth];
        y[2 * depth] = 6.;
        y[3 * depth] = 6.;
        let y = Tensor::from_f32(&q_shape, &y)?;
        let m = if mask == 1 {
            Tensor::from_raw(DataType::Bool, vec![2, 3], &[0, 0, 0, 1, 0, 1])?
        } else {
            Tensor::from_raw(DataType::Bool, vec![1], &[0])?
        };
        let mut feeds = vec![("q", &q), ("k", &k), ("v", &v), ("g", &g), ("mask", &m)];
        if !recompute {
            feeds.push(("y", &y));
        }
        let gradients = session.run(&feeds)?;
        assert_eq!(gradients[0].shape, q_shape);
        assert_eq!(gradients[1].shape, k_shape);
        let mut expected_q = vec![0.; 4 * depth];
        let mut expected_v = vec![0.; sk * depth];
        if recompute {
            expected_q[depth] = 1.;
            expected_q[3 * depth] = 1.;
            expected_v[0] = 3.;
            expected_v[depth] = 1.;
        } else {
            expected_q[2 * depth] = 4.;
            expected_q[3 * depth] = 4.;
            expected_v[0] = 1.;
            expected_v[2 * depth] = 1.;
        }
        for (actual, expected) in gradients.iter().zip([expected_q, expected_v]) {
            assert!(
                actual
                    .to_vec_f32()
                    .iter()
                    .zip(expected)
                    .all(|(a, e)| (*a - e).abs() < 1e-6)
            );
        }
    }
    println!(
        "PASS: strict FP32 AttentionVJP selected gradients, fully masked rows, GQA, and recompute"
    );
    Ok(())
}

fn check_verified_onnax_attention_model_bytes(
    path: &std::path::Path,
    device: &str,
) -> anyhow::Result<()> {
    use nxrt_ep_api::ExecutionProvider as _;
    use nxrt_ir::onnx;
    use prost::Message as _;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path.to_path_buf(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu,
    )?);

    // Produced by FuseAttentionVJPPass at onnax 2795b70, using the ordinary
    // opset-25 exporter. The dV fixture has explicit scale 0.5, no mask or
    // causality, B=1, Hq=2, Hkv=1, Sq=2, Sk=3, and head width D=32.
    let dv = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let dqdk = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dqdk-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let mut altered = onnx::ModelProto::decode(dqdk.as_slice())?;
    let scatter = altered.functions[0]
        .node
        .iter_mut()
        .find(|node| node.op_type == "ScatterND")
        .expect("pinned exported centered pullback has ScatterND");
    scatter.attribute.push(onnx::AttributeProto {
        name: "reduction".to_owned(),
        s: Some(b"add".to_vec()),
        r#type: onnx::attribute_proto::AttributeType::String as i32,
        ..Default::default()
    });
    let altered = altered.encode_to_vec();
    let rank3 = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-rank3-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let recompute = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-recompute-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let rank3_recompute = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-rank3-recompute-op25.onnx.textproto"),
        &Default::default(),
    )?;
    for (bytes, should_retain) in [
        (dv.as_slice(), true),
        (rank3.as_slice(), true),
        (recompute.as_slice(), true),
        (rank3_recompute.as_slice(), true),
        (dqdk.as_slice(), true),
        (altered.as_slice(), false),
    ] {
        let predicate_called = std::cell::Cell::new(false);
        let (graph, _) = nxrt_loader::load_model_bytes_with_weights_filtered(
            bytes,
            std::path::Path::new("."),
            &|node, opset, dtypes, function, has_local_calls| {
                if node.domain() == "pkg.onnax"
                    && nxrt_ir::attention_vjp::AttentionVjp::parse(&node.op_type).is_some()
                {
                    predicate_called.set(true);
                }
                provider.retains_model_function(node, opset, dtypes, function, has_local_calls)
            },
            &Default::default(),
        )?;
        assert!(predicate_called.get());
        assert_eq!(
            graph
                .nodes()
                .values()
                .any(|node| node.domain() == "pkg.onnax"),
            should_retain
        );
        if !should_retain {
            // Preserve a local function even if an altered ScatterND uses
            // the same name as a supported centered pullback.
            assert!(
                graph
                    .nodes()
                    .values()
                    .any(|node| node.is_default_domain() && node.op_type == "ScatterND")
            );
        }
    }
    let mut seed = [0.0f32; 128];
    for lane in (0..128).step_by(32) {
        seed[lane] = 1.0;
    }
    for (bytes, q_shape, kv_shape) in [
        (
            dv.as_slice(),
            &[1usize, 2, 2, 32][..],
            &[1usize, 1, 3, 32][..],
        ),
        (rank3.as_slice(), &[1, 2, 64][..], &[1, 3, 32][..]),
        (rank3_recompute.as_slice(), &[1, 2, 64][..], &[1, 3, 32][..]),
        (recompute.as_slice(), &[1, 2, 2, 32][..], &[1, 1, 3, 32][..]),
    ] {
        let mut session = InferenceSession::builder()
            .model_bytes(bytes.to_vec())
            .execution_provider(provider.clone())
            .build()?;
        let q = Tensor::from_f32(q_shape, &[0.0; 128])?;
        let k = Tensor::from_f32(kv_shape, &[0.0; 96])?;
        let v = Tensor::from_f32(kv_shape, &[0.0; 96])?;
        let g = Tensor::from_f32(q_shape, &seed)?;
        let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
        assert_eq!(result[1].shape, kv_shape);
        for (i, value) in result[1].to_vec_f32().into_iter().enumerate() {
            let expected = if i % 32 == 0 { 4.0 / 3.0 } else { 0.0 };
            anyhow::ensure!(
                (value - expected).abs() < 1e-6,
                "exported onnax dV mismatch at {i} for shape {kv_shape:?}: {value}"
            );
        }
    }
    let mut session = InferenceSession::builder()
        .model_bytes(dv.to_vec())
        .execution_provider(provider)
        .build()?;
    let v = Tensor::from_f32(&[1, 1, 3, 32], &[0.0; 96])?;
    let g = Tensor::from_f32(&[1, 2, 2, 32], &seed)?;
    // The unscaled dot products for the first two keys overflow FP32.
    // The exporter's split scaling makes both finite and distinguishes
    // them, so softmax must select the larger key alone.
    let mut extreme_q = [0.0f32; 128];
    for row in extreme_q.chunks_exact_mut(32) {
        row[0] = 1.8e19;
        row[1] = 1.8e19;
    }
    let mut extreme_k = [0.0f32; 96];
    extreme_k[0..2].fill(1.8e19);
    extreme_k[32..34].fill(1.5e19);
    let q = Tensor::from_f32(&[1, 2, 2, 32], &extreme_q)?;
    let k = Tensor::from_f32(&[1, 1, 3, 32], &extreme_k)?;
    let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
    let mut expected = [0.0f32; 96];
    expected[0] = 4.0;
    assert_eq!(
        result[1].to_vec_f32(),
        expected,
        "dV must split scale before QK"
    );
    let mut nonfinite_seed = seed;
    nonfinite_seed[0] = f32::INFINITY;
    let infinite_g = Tensor::from_f32(&[1, 2, 2, 32], &nonfinite_seed)?;
    let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &infinite_g)])?;
    let dv = result[1].to_vec_f32();
    assert_eq!(dv[0], f32::INFINITY);
    assert!(
        dv[32].is_nan() && dv[64].is_nan(),
        "exported dV must include zero times infinity in its MatMul, got {dv:?}"
    );

    // Scaling both operands still overflows the first score. Exported
    // Softmax subtracts its maximum, so +Inf - +Inf propagates NaNs.
    extreme_k[0..2].fill(f32::MAX);
    let overflowing_k = Tensor::from_f32(&[1, 1, 3, 32], &extreme_k)?;
    let result = session.run(&[("q", &q), ("k", &overflowing_k), ("v", &v), ("g", &g)])?;
    assert!(
        result[1].to_vec_f32().into_iter().all(f32::is_nan),
        "exported dV must propagate invalid Softmax subtraction"
    );
    for row in extreme_k.chunks_exact_mut(32) {
        row[..2].fill(-f32::MAX);
    }
    let negative_k = Tensor::from_f32(&[1, 1, 3, 32], &extreme_k)?;
    let result = session.run(&[("q", &q), ("k", &negative_k), ("v", &v), ("g", &g)])?;
    assert_eq!(
        result[1].to_vec_f32(),
        [0.0; 96],
        "the exported function zeroes all-negative-infinity Softmax rows"
    );
    println!("PASS: genuine onnax model bytes retain approved gradients and expand altered bodies");
    Ok(())
}

fn check_verified_onnax_causal_dv(path: &std::path::Path, device: &str) -> anyhow::Result<()> {
    use nxrt_ep_api::ExecutionProvider as _;
    use nxrt_ir::onnx;
    use prost::Message as _;

    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path.to_path_buf(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);
    // Exact function bodies exported by onnax 2795b70. Only the graph name
    // and the output type information were filled in after export.
    let saved = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-causal-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let packed = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-rank3-causal-recompute-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let build = |model: Vec<u8>| {
        InferenceSession::builder()
            .model_bytes(model)
            .execution_provider(provider.clone())
            .build()
    };
    let mut seed = [0.0f32; 128];
    for lane in (0..128).step_by(32) {
        seed[lane] = 1.0;
    }
    let mut blocked_key = [0.0f32; 96];
    blocked_key[64] = f32::NAN;
    for (model, qs, ks) in [
        (
            saved.as_slice(),
            &[1usize, 2, 2, 32][..],
            &[1usize, 1, 3, 32][..],
        ),
        (packed.as_slice(), &[1, 2, 64][..], &[1, 3, 32][..]),
    ] {
        let mut session = build(model.to_vec())?;
        let q = Tensor::from_f32(qs, &[0.0; 128])?;
        let v = Tensor::from_f32(ks, &[0.0; 96])?;
        let g = Tensor::from_f32(qs, &seed)?;
        let k = Tensor::from_f32(ks, &[0.0; 96])?;
        let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
        let mut expected = [0.0f32; 96];
        expected[0] = 3.0;
        expected[32] = 1.0;
        assert_eq!(result[1].to_vec_f32(), expected);
        let k = Tensor::from_f32(ks, &blocked_key)?;
        let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
        assert!(result[1].to_vec_f32().into_iter().all(f32::is_nan));
    }

    let mut changed = onnx::ModelProto::decode(saved.as_slice())?;
    changed.functions[0]
        .node
        .iter_mut()
        .find(|node| node.op_type == "LessOrEqual")
        .expect("pinned exporter causal predicate")
        .op_type = "GreaterOrEqual".to_owned();
    let (expanded, _) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &changed.encode_to_vec(),
        std::path::Path::new("."),
        &|node, opset, dtypes, function, shadowed| {
            provider.retains_model_function(node, opset, dtypes, function, shadowed)
        },
        &Default::default(),
    )?;
    assert!(
        expanded
            .nodes()
            .values()
            .any(|node| node.op_type == "GreaterOrEqual")
    );
    assert!(
        expanded
            .nodes()
            .values()
            .all(|node| node.domain() != "pkg.onnax")
    );

    // Deleting the function exposes a standalone private call with exactly
    // the same name. Even a valid-looking ONNX model/node property cannot
    // change its existing mask behavior or acquire the trusted host tag.
    changed.functions.clear();
    let graph = changed.graph.as_mut().expect("pinned fixture graph");
    graph.node[1]
        .metadata_props
        .push(onnx::StringStringEntryProto {
            key: "nxrt.model_function".to_owned(),
            value: "2".to_owned(),
        });
    let mut standalone = build(changed.encode_to_vec())?;
    let q = Tensor::from_f32(&[1, 2, 2, 32], &[0.0; 128])?;
    let v = Tensor::from_f32(&[1, 1, 3, 32], &[0.0; 96])?;
    let k = Tensor::from_f32(&[1, 1, 3, 32], &blocked_key)?;
    let g = Tensor::from_f32(&[1, 2, 2, 32], &seed)?;
    let result = standalone.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
    let mut expected = [0.0; 96];
    expected[0] = 3.0;
    expected[32] = 1.0;
    assert_eq!(result[1].to_vec_f32(), expected);
    changed.graph.as_mut().expect("pinned fixture graph").node[1]
        .attribute
        .push(onnx::AttributeProto {
            name: "nxrt.model_function".to_owned(),
            r#type: onnx::attribute_proto::AttributeType::Int as i32,
            i: Some(2),
            ..Default::default()
        });
    assert!(build(changed.encode_to_vec()).is_err());
    println!(
        "PASS: verified causal dV preserves additive mask arithmetic and ignores spoofed tags"
    );
    Ok(())
}

fn check_verified_onnax_centered_pullback(
    path: &std::path::Path,
    device: &str,
) -> anyhow::Result<()> {
    use nxrt_ir::onnx;
    use prost::Message as _;

    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path.to_path_buf(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);
    let saved = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dqdk-explicit-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let causal = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dqdkdv-causal-packed-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let implicit = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dqdk-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let build = |model: Vec<u8>| {
        InferenceSession::builder()
            .model_bytes(model)
            .execution_provider(provider.clone())
            .build()
    };

    for (bytes, packed, scale) in [
        (saved.as_slice(), false, 0.5),
        (causal.as_slice(), true, 0.5),
        (implicit.as_slice(), false, 32.0_f64.sqrt().recip()),
    ] {
        let mut proto = onnx::ModelProto::decode(bytes)?;
        if !packed {
            // The declared exporter function does not read saved Y. An
            // arbitrary tensor on that edge must leave both gradients intact.
            proto.graph.as_mut().expect("pinned graph").node[1].input[3] = "q".to_owned();
        }
        let mut session = build(proto.encode_to_vec())?;
        let qs = if packed {
            &[1, 2, 64][..]
        } else {
            &[1, 2, 2, 32][..]
        };
        let ks = if packed {
            &[1, 3, 32][..]
        } else {
            &[1, 1, 3, 32][..]
        };
        let mut q = [0.0f32; 128];
        let mut k = [0.0f32; 96];
        let mut v = [0.0f32; 96];
        let mut g = [0.0f32; 128];
        let mut dq = [0.0f64; 128];
        let mut dk = [0.0f64; 96];
        let mut dv = [0.0f64; 96];
        let keys = [-1.0, 0.5, 2.0];
        let values = [1.0, -2.0, 5.0];
        for j in 0..3 {
            k[j * 32] = keys[j] as f32;
            k[j * 32 + 1] = 0.5;
            v[j * 32] = values[j] as f32;
        }
        for row in 0..4 {
            let x = (row + 1) as f64 * 0.25;
            q[row * 32] = x as f32;
            g[row * 32] = 1.0;
            let count = if packed { row / 2 + 1 } else { 3 };
            let weights: Vec<_> = keys[..count]
                .iter()
                .map(|&key| (scale * x * key).exp())
                .collect();
            let total = weights.iter().sum::<f64>();
            let mean = weights.iter().zip(values).map(|(w, v)| w * v).sum::<f64>() / total;
            for j in 0..count {
                let probability = weights[j] / total;
                let ds = probability * (values[j] - mean);
                dq[row * 32] += scale * ds * keys[j];
                dk[j * 32] += scale * ds * x;
                dv[j * 32] += probability;
            }
        }
        let q = Tensor::from_f32(qs, &q)?;
        let k = Tensor::from_f32(ks, &k)?;
        let g = Tensor::from_f32(qs, &g)?;
        let v = Tensor::from_f32(ks, &v)?;
        let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
        let expected = [&dq[..], &dk[..], &dv[..]];
        // The exporter preserves output creation order in the model.
        let slots: &[usize] = if packed { &[2, 0, 1] } else { &[0, 1] };
        assert_eq!(result.len() - 1, slots.len());
        for (&slot, tensor) in slots.iter().zip(&result[1..]) {
            assert_eq!(tensor.shape, if slot == 0 { qs } else { ks });
            for (i, (actual, &expected)) in tensor
                .to_vec_f32()
                .into_iter()
                .zip(expected[slot])
                .enumerate()
            {
                anyhow::ensure!(
                    (actual as f64 - expected).abs() < 2e-6,
                    "exported VJP gradient {slot}, index {i}, packed={packed}: {actual} != {expected}"
                );
            }
        }
        // A huge common upstream value cancels before weighting. This is
        // exact even though the QK logits and the probability row are nonuniform.
        let mut constant = [0.0f32; 96];
        for value in constant.iter_mut().step_by(32) {
            *value = 1e20;
        }
        let v = Tensor::from_f32(ks, &constant)?;
        let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
        for (&slot, tensor) in slots.iter().zip(&result[1..]) {
            if slot < 2 {
                assert!(tensor.to_vec_f32().into_iter().all(|x| x == 0.0));
            }
        }
    }
    println!("PASS: exporter-centered dQ/dK ignores saved Y and conserves rows with large shifts");
    Ok(())
}

fn check_verified_onnax_masked_implicit(
    path: &std::path::Path,
    device: &str,
) -> anyhow::Result<()> {
    use nxrt_ir::onnx;
    use prost::Message as _;

    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path.to_path_buf(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);
    let build = |model: &[u8]| {
        InferenceSession::builder()
            .model_bytes(model.to_vec())
            .execution_provider(provider.clone())
            .build()
    };
    // onnax 2795b70, opset 25. The mask fixtures expose the pullback
    // with symbolic mask width, so each width reaches the same EP.
    let boolean = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-bool-dynamic-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let additive = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-bias-causal-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let implicit = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-dv-implicit96-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let qs = [1, 2, 2, 32];
    let ks = [1, 1, 3, 32];
    let q = Tensor::from_f32(&qs, &[0.0; 128])?;
    let k = Tensor::from_f32(&ks, &[0.0; 96])?;
    let v = Tensor::from_f32(&ks, &[0.0; 96])?;
    let mut seed = [0.0f32; 128];
    for lane in (0..128).step_by(32) {
        seed[lane] = 1.0;
    }
    let g = Tensor::from_f32(&qs, &seed)?;
    let checked = |actual: &Tensor, key_weights: [f32; 3]| -> anyhow::Result<()> {
        assert_eq!(actual.shape, ks);
        for (i, value) in actual.to_vec_f32().into_iter().enumerate() {
            let expected = if i % 32 == 0 {
                key_weights[i / 32]
            } else {
                0.0
            };
            anyhow::ensure!(
                (value - expected).abs() < 1e-6,
                "dV at {i}, got {value}, expected {expected}"
            );
        }
        Ok(())
    };
    let mut session = build(&boolean)?;
    for (mask_bits, expected) in [
        (&[][..], [0.0, 0.0, 0.0]),
        (&[1, 0][..], [2.0 / 3.0; 3]),
        (&[1, 0, 0, 1][..], [2.0, 2.0, 0.0]),
        (&[1, 0, 0, 1, 0, 0, 1, 1][..], [2.0, 0.0, 2.0]),
    ] {
        let mask = Tensor::from_raw(DataType::Bool, vec![2, mask_bits.len() / 2], mask_bits)?;
        let result = session.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("g", &g),
            ("y", &q),
            ("mask", &mask),
        ])?;
        checked(&result[0], expected)?;
    }
    let empty = Tensor::from_raw(DataType::Bool, vec![2, 0], &[])?;
    let mut infinite_seed = seed;
    infinite_seed[0] = f32::INFINITY;
    let infinite_g = Tensor::from_f32(&qs, &infinite_seed)?;
    let result = session.run(&[
        ("q", &q),
        ("k", &k),
        ("v", &v),
        ("g", &infinite_g),
        ("y", &q),
        ("mask", &empty),
    ])?;
    assert!(
        result[0]
            .to_vec_f32()
            .into_iter()
            .step_by(32)
            .all(f32::is_nan)
    );

    let mut poisoned = [0.0; 96];
    poisoned[64] = f32::NAN;
    let poisoned = Tensor::from_f32(&ks, &poisoned)?;
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 2], &[1, 0, 0, 1])?;
    let result = session.run(&[
        ("q", &q),
        ("k", &poisoned),
        ("v", &v),
        ("g", &g),
        ("y", &q),
        ("mask", &mask),
    ])?;
    assert!(result[0].to_vec_f32().into_iter().all(f32::is_nan));

    let mut session = build(&additive)?;
    let bias = Tensor::from_f32(&[2, 3], &[0.0, 0.0, 0.0, 0.0, 3.0_f32.ln(), 0.0])?;
    let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g), ("mask", &bias)])?;
    checked(&result[0], [2.5, 1.5, 0.0])?;
    let bias = Tensor::from_f32(&[2, 3], &[0.0, 0.0, f32::INFINITY, 0.0, 0.0, f32::INFINITY])?;
    let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g), ("mask", &bias)])?;
    assert!(result[0].to_vec_f32().into_iter().all(f32::is_nan));

    // A recompute body also contains forward Attention, whose external
    // mask does not admit widths greater than the key sequence.
    let wide = Tensor::from_f32(&[2, 4], &[0.0; 8])?;
    assert!(
        session
            .run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g), ("mask", &wide)])
            .is_err()
    );

    // The Pad body fixes the mask rank, even when one or more dimensions
    // are symbolic. A differently ranked mask must decline this specialization.
    let mut edited = onnx::ModelProto::decode(boolean.as_slice())?;
    let graph = edited.graph.as_mut().expect("pinned fixture graph");
    let input = graph
        .input
        .iter_mut()
        .find(|v| v.name == "mask")
        .expect("pinned mask input");
    input.r#type = Some(onnx::TypeProto {
        value: Some(onnx::type_proto::Value::TensorType(
            onnx::type_proto::Tensor {
                elem_type: DataType::Bool.to_onnx(),
                shape: Some(onnx::TensorShapeProto {
                    dim: vec![onnx::tensor_shape_proto::Dimension::default(); 3],
                }),
            },
        )),
        ..Default::default()
    });
    assert!(build(&edited.encode_to_vec()).is_err());

    // For D=96 the nominal name scale differs from the exported FP32
    // Reciprocal(Sqrt(Cast(width))) by one ULP. Both leading scores
    // overflow at the nominal scale, while the exported scale keeps them
    // finite and ranks the first key strictly ahead of the second.
    let mut session = build(&implicit)?;
    let qs = [1, 2, 2, 96];
    let ks = [1, 1, 3, 96];
    let mut q = [0.0; 384];
    let mut g = [0.0; 384];
    let mut k = [0.0; 288];
    for lane in (0..384).step_by(96) {
        q[lane] = 5.7741425e19_f32;
        g[lane] = 1.0;
    }
    k[0] = q[0].next_up();
    k[96] = q[0];
    let q = Tensor::from_f32(&qs, &q)?;
    let k = Tensor::from_f32(&ks, &k)?;
    let v = Tensor::from_f32(&ks, &[0.0; 288])?;
    let g = Tensor::from_f32(&qs, &g)?;
    let result = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
    let mut expected = [0.0; 288];
    expected[0] = 4.0;
    assert_eq!(result[1].to_vec_f32(), expected);
    println!("PASS: exported attention verifies mask padding and implicit FP32 split scale");
    Ok(())
}

fn check_verified_onnax_opset_range(path: &std::path::Path, device: &str) -> anyhow::Result<()> {
    use nxrt_ep_api::ExecutionProvider as _;
    use nxrt_ir::{onnax::classify_verified_serialized_function, onnx};
    use prost::Message as _;

    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path.to_path_buf(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);
    // Keep the exported body and reconstruct the legacy opset-23 import in
    // memory. The last fixture exercises all gradients and masked causal
    // recompute over packed heads, near the verifier's byte limit.
    let first = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-export-op24.onnx.textproto"),
        &Default::default(),
    )?;
    let mut legacy = onnx::ModelProto::decode(first.as_slice())?;
    for opset in legacy
        .opset_import
        .iter_mut()
        .chain(legacy.functions[0].opset_import.iter_mut())
        .filter(|opset| opset.domain.is_empty())
    {
        opset.version = 23;
    }
    let legacy = legacy.encode_to_vec();
    let last = nxrt_loader::proto::textproto_to_binary(
        include_str!("fixtures/onnax-attention-export-op28.onnx.textproto"),
        &Default::default(),
    )?;
    for (bytes, packed, width) in [
        (legacy.as_slice(), false, 8usize),
        (first.as_slice(), false, 8),
        (last.as_slice(), true, 32),
    ] {
        let (loaded, _) = nxrt_loader::load_model_bytes_with_weights_filtered(
            bytes,
            std::path::Path::new("."),
            &|node, opset, dtypes, function, local_calls| {
                provider.retains_model_function(node, opset, dtypes, function, local_calls)
            },
            &Default::default(),
        )?;
        assert!(
            loaded
                .nodes()
                .values()
                .any(|node| node.domain() == "pkg.onnax")
        );
        let mut session = InferenceSession::builder()
            .model_bytes(bytes.to_vec())
            .execution_provider(provider.clone())
            .build()?;
        let q_shape = if packed {
            vec![1, 2, 2 * width]
        } else {
            vec![1, 2, 2, width]
        };
        let kv_shape = if packed {
            vec![1, 3, width]
        } else {
            vec![1, 1, 3, width]
        };
        let q = Tensor::from_f32(&q_shape, &vec![0.0; 4 * width])?;
        let k = Tensor::from_f32(&kv_shape, &vec![0.0; 3 * width])?;
        let mut seeds = vec![0.0; 4 * width];
        for seed in seeds.iter_mut().step_by(width) {
            *seed = 1.0;
        }
        let g = Tensor::from_f32(&q_shape, &seeds)?;
        let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 3], &[1; 6])?;
        let mut inputs = vec![("q", &q), ("k", &k), ("v", &k), ("g", &g)];
        if packed {
            inputs.push(("mask", &mask));
        }
        let result = session.run(&inputs)?;
        assert_eq!(result.len(), if packed { 4 } else { 2 });
        assert_eq!(result[1].shape, kv_shape);
        let expected = if packed {
            [3.0, 1.0, 0.0]
        } else {
            [4.0 / 3.0; 3]
        };
        for (i, value) in result[1].to_vec_f32().into_iter().enumerate() {
            let want = if i % width == 0 {
                expected[i / width]
            } else {
                0.0
            };
            anyhow::ensure!(
                (value - want).abs() < 1e-6,
                "onnax dV lane {i}: {value} != {want}"
            );
        }
        for gradient in &result[2..] {
            assert!(gradient.to_vec_f32().into_iter().all(|value| value == 0.0));
        }
    }

    let mut proto = onnx::ModelProto::decode(last.as_slice())?;
    let function = &mut proto.functions[0];
    for version in [22, 29] {
        function.opset_import[0].version = version;
        assert_eq!(
            classify_verified_serialized_function(&function.encode_to_vec()),
            0
        );
    }
    println!(
        "PASS: verified opset 23, 24, and 28 exporter attention bodies reach strict GPU Sessions"
    );
    Ok(())
}

fn check_block_fp4_matmul(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    if !cfg!(target_endian = "little") {
        return Ok(());
    }
    let encode = |words: &[u16]| {
        words
            .iter()
            .copied()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    };
    for (dtype, one, epsilon, three, bias, expected) in [
        (
            DataType::Float16,
            0x3c00u16,
            0x1000u16,
            0x4200u16,
            [0x3800u16, 0xb800, 0x3c00],
            [0x4980u16, 0xbe00, 0x4100, 0xc000, 0xc100, 0x3c00],
        ),
        (
            DataType::BFloat16,
            0x3f80u16,
            0x3b80u16,
            0x4040u16,
            [0x3f00u16, 0xbf00, 0x3f80],
            [0x4130u16, 0xbfc0, 0x4020, 0xc000, 0xc020, 0x3f80],
        ),
    ] {
        for with_input_scale in [false, true] {
            let mut graph = Graph::new();
            graph.set_opset_import("com.microsoft", 1);
            let rows = Dim::Symbolic(graph.intern_symbol("rows"));
            let mut input = |name, dtype, shape| {
                let id = graph.create_named_value(name, dtype, shape);
                graph.add_input(id);
                Some(id)
            };
            let a = input("a", dtype, vec![Dim::Static(1), rows, Dim::Static(6)]);
            let b = input("b", DataType::Uint8, static_shape([3, 3]));
            let scales = input("scales", DataType::Uint8, static_shape([3, 2]));
            let global = input("global", DataType::Float32, static_shape([]));
            let scale = with_input_scale
                .then(|| input("input_scale", DataType::Float32, static_shape([1])))
                .flatten();
            let bias_port = input("bias", dtype, static_shape([3]));
            let y =
                graph.create_named_value("y", dtype, vec![Dim::Static(1), rows, Dim::Static(3)]);
            graph.add_output(y);
            let mut node = Node::new(
                NodeId(0),
                "MatMulBlockQuantizedFp4Weight",
                vec![a, b, scales, global, scale, bias_port],
                vec![y],
            );
            node.set_domain("com.microsoft");
            node.attributes
                .insert("block_size".into(), Attribute::Int(3));
            graph.insert_node(node);

            let mut session = build(graph)?;
            let input_scale = Tensor::from_f32(&[1], &[9.0])?;
            let negative_one = one | 0x8000;
            let run = |session: &mut InferenceSession,
                       rows,
                       activation: &[u16],
                       weights: &[u8],
                       scales: &[u8],
                       global,
                       bias: &[u16],
                       expected: &[u16]|
             -> anyhow::Result<()> {
                let a = Tensor::from_raw(dtype, vec![1, rows, 6], &encode(activation))?;
                let b = Tensor::from_raw(DataType::Uint8, vec![3, 3], weights)?;
                let scales = Tensor::from_raw(DataType::Uint8, vec![3, 2], scales)?;
                let global = Tensor::from_f32(&[], &[global])?;
                let bias = Tensor::from_raw(dtype, vec![3], &encode(bias))?;
                let mut feeds = vec![
                    ("a", &a),
                    ("b", &b),
                    ("scales", &scales),
                    ("global", &global),
                    ("bias", &bias),
                ];
                if with_input_scale {
                    feeds.push(("input_scale", &input_scale));
                }
                let result = session.run(&feeds)?;
                anyhow::ensure!(
                    result[0].as_bytes() == encode(expected),
                    "strict {dtype:?} FP4 input_scale={with_input_scale} expected {expected:x?}, got {:x?}",
                    result[0].as_bytes(),
                );
                Ok(())
            };
            run(
                &mut session,
                2,
                &[
                    one,
                    one,
                    one,
                    one,
                    one,
                    one,
                    one,
                    negative_one,
                    one,
                    negative_one,
                    one,
                    negative_one,
                ],
                &[0x21, 0x43, 0x65, 0xef, 0xcd, 0xab, 0x44, 0x44, 0x44],
                &[0x38, 0x40, 0x30, 0xb8, 0x28, 0x28],
                0.5,
                &bias,
                &expected,
            )?;
            let tie = if dtype == DataType::Float16 {
                1.0 / 2048.0
            } else {
                1.0 / 256.0
            };
            run(
                &mut session,
                1,
                &[three, 0, 0, 0, 0, 0],
                &[0x22; 9],
                &[0x38; 6],
                1.0 + tie,
                &[0; 3],
                &[three; 3],
            )?;
            run(
                &mut session,
                1,
                &[one, epsilon, 0, 0, 0, 0],
                &[0x22; 9],
                &[0x38; 6],
                1.0,
                &[negative_one; 3],
                &[0; 3],
            )?;
        }
    }

    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let dtype = DataType::Float16;
    let a = graph.create_named_value("a", dtype, static_shape([2, 0]));
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([3, 0]));
    let scales = graph.create_named_value("scales", DataType::Uint8, static_shape([3, 0]));
    let global = graph.create_named_value("global", DataType::Float32, static_shape([]));
    let bias = graph.create_named_value("bias", dtype, static_shape([3]));
    let y = graph.create_named_value("y", dtype, static_shape([2, 3]));
    for id in [a, b, scales, global, bias] {
        graph.add_input(id);
    }
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "MatMulBlockQuantizedFp4Weight",
        vec![
            Some(a),
            Some(b),
            Some(scales),
            Some(global),
            None,
            Some(bias),
        ],
        vec![y],
    );
    node.set_domain("com.microsoft");
    graph.insert_node(node);
    let a = Tensor::from_raw(dtype, vec![2, 0], &[])?;
    let b = Tensor::from_raw(DataType::Uint8, vec![3, 0], &[])?;
    let scales = Tensor::from_raw(DataType::Uint8, vec![3, 0], &[])?;
    let global = Tensor::from_f32(&[], &[f32::NAN])?;
    let bias = Tensor::from_raw(dtype, vec![3], &encode(&[0x3c00, 0x4000, 0xc200]))?;
    let result = build(graph)?.run(&[
        ("a", &a),
        ("b", &b),
        ("scales", &scales),
        ("global", &global),
        ("bias", &bias),
    ])?;
    anyhow::ensure!(
        result[0].as_bytes() == encode(&[0x3c00, 0x4000, 0xc200, 0x3c00, 0x4000, 0xc200])
    );
    println!(
        "PASS: strict FP4 weight-only MatMul with FP16/BF16 rounding, per-block E4M3 scales, bias, no-op input scale and empty contraction"
    );
    Ok(())
}

fn check_packed_attention(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let token = Dim::Symbolic(graph.intern_symbol("tokens"));
    let input = |graph: &mut Graph, name, dtype, shape| {
        let value = graph.create_named_value(name, dtype, shape);
        graph.add_input(value);
        Some(value)
    };
    let float = DataType::Float32;
    let int = DataType::Int32;
    let q = input(&mut graph, "q", float, vec![token, Dim::Static(2)]);
    let k = input(&mut graph, "k", float, vec![token, Dim::Static(2)]);
    let v = input(&mut graph, "v", float, vec![token, Dim::Static(4)]);
    let projection = input(&mut graph, "projection", float, static_shape([8]));
    let offsets = input(&mut graph, "offsets", int, static_shape([3, 3]));
    let cumulative = input(&mut graph, "cumulative", int, static_shape([4]));
    let mask = input(&mut graph, "mask", float, static_shape([3, 1, 3, 3]));
    let y = graph.create_named_value("y", float, vec![token, Dim::Static(4)]);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "PackedMultiHeadAttention",
        vec![q, k, v, projection, offsets, cumulative, mask],
        vec![y],
    );
    node.set_domain("com.microsoft");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(2));
    graph.insert_node(node);
    let mut session = build(graph)?;
    let i32_tensor = |shape: Vec<usize>, values: &[i32]| {
        let bytes = values
            .iter()
            .copied()
            .flat_map(i32::to_ne_bytes)
            .collect::<Vec<_>>();
        Tensor::from_raw(int, shape, &bytes)
    };
    let q = Tensor::from_f32(&[3, 2], &[0.; 6])?;
    let k = Tensor::from_f32(&[3, 2], &[0.; 6])?;
    let v = Tensor::from_f32(
        &[3, 4],
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
    )?;
    let projection = Tensor::from_f32(&[8], &[1., 1., 0., 0., 1., 2., 3., 4.])?;
    let mut bits = [0.; 27];
    // Batch 0 row 0 assigns 3/4 to token 1, row 1 fully masks all active keys.
    bits[1] = 3_f32.ln();
    bits[3] = f32::NEG_INFINITY;
    bits[4] = f32::NEG_INFINITY;
    // Padding columns receive distracting logits. They must not appear in softmax.
    bits[2] = 1e4;
    bits[5] = 1e4;
    let mask = Tensor::from_f32(&[3, 1, 3, 3], &bits)?;
    for (ranges, map, expected) in [
        (
            [0, 2, 2, 3],
            [0, 1, 6],
            [5., 7., 9., 11., 0., 0., 0., 0., 10., 12., 14., 16.],
        ),
        (
            [0, 1, 3, 3],
            [0, 3, 4],
            [2., 4., 6., 8., 8., 10., 12., 14., 8., 10., 12., 14.],
        ),
    ] {
        let mut offsets_words = [0; 9];
        offsets_words[..3].copy_from_slice(&map);
        let offsets = i32_tensor(vec![3, 3], &offsets_words)?;
        let cumulative = i32_tensor(vec![4], &ranges)?;
        let inputs = [
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("projection", &projection),
            ("offsets", &offsets),
            ("cumulative", &cumulative),
            ("mask", &mask),
        ];
        let actual = session.run(&inputs)?[0].to_vec_f32();
        anyhow::ensure!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-6),
            "strict PackedMultiHeadAttention ranges {ranges:?}: got {actual:?}, expected {expected:?}"
        );
    }
    let offsets = i32_tensor(vec![3, 3], &[1; 9])?;
    let cumulative = i32_tensor(vec![4], &[0, 1, 3, 3])?;
    let error = session
        .run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("projection", &projection),
            ("offsets", &offsets),
            ("cumulative", &cumulative),
            ("mask", &mask),
        ])
        .unwrap_err()
        .to_string();
    anyhow::ensure!(
        error.contains("token_offset[0]"),
        "missing invalid packed offset context: {error}"
    );

    for (narrow, normal) in [
        (DataType::Float16, [0x4000u16, 0x4600, 0x4880, 0x4400]),
        (DataType::BFloat16, [0x4000u16, 0x40c0, 0x4110, 0x4080]),
    ]
    .into_iter()
    .filter(|_| cfg!(target_endian = "little"))
    {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let qkv = input(&mut graph, "qkv", narrow, static_shape([3, 1, 3, 1]));
        let offsets = input(&mut graph, "offsets", int, static_shape([2, 2]));
        let cumulative = input(&mut graph, "cumulative", int, static_shape([3]));
        let y = graph.create_named_value("y", narrow, static_shape([3, 1]));
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "PackedMultiHeadAttention",
            vec![qkv, None, None, None, offsets, cumulative],
            vec![y],
        );
        node.set_domain("com.microsoft");
        node.attributes
            .insert("num_heads".into(), Attribute::Int(1));
        graph.insert_node(node);
        let encode = |words: &[u16]| {
            words
                .iter()
                .copied()
                .flat_map(u16::to_ne_bytes)
                .collect::<Vec<_>>()
        };
        let offsets = i32_tensor(vec![2, 2], &[0, 1, 2, 3])?;
        let cumulative = i32_tensor(vec![3], &[0, 2, 3])?;
        let mut session = build(graph)?;
        for (values, expected) in [
            (
                [normal[0], normal[1], normal[2]],
                [normal[3], normal[3], normal[2]],
            ),
            ([1, 2, 0x8003], [2, 2, 0x8003]),
        ] {
            let qkv = Tensor::from_raw(
                narrow,
                vec![3, 1, 3, 1],
                &encode(&[0, 0, values[0], 0, 0, values[1], 0, 0, values[2]]),
            )?;
            let actual = session.run(&[
                ("qkv", &qkv),
                ("offsets", &offsets),
                ("cumulative", &cumulative),
            ])?;
            anyhow::ensure!(
                actual[0].as_bytes() == encode(&expected),
                "strict packed {narrow:?} QKV expected {expected:x?}, got bytes {:x?}",
                actual[0].as_bytes()
            );
        }

        if narrow == DataType::BFloat16 {
            // The smallest BF16 Q times the large K contributes 1/64 to its logit.
            let qkv = Tensor::from_raw(
                narrow,
                vec![3, 1, 3, 1],
                &encode(&[1, 0x7f00, 0x3f80, 0, 0, 0x4040, 0, 0, 0x4110]),
            )?;
            let output = session.run(&[
                ("qkv", &qkv),
                ("offsets", &offsets),
                ("cumulative", &cumulative),
            ])?;
            anyhow::ensure!(
                output[0].as_bytes() == encode(&[0x3fff, 0x4000, 0x4110]),
                "strict BF16 score retains subnormal Q times large K: {:?}",
                output[0].as_bytes()
            );
        }
    }
    println!(
        "PASS: strict PackedMultiHeadAttention isolated variable-length segments, bias, fully masked rows and packed FP16/BF16 QKV including subnormal ties"
    );
    Ok(())
}

fn check_multi_head_attention(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for mode in 0..=4 {
        let pretransposed = mode % 2 == 0;
        let has_past = mode != 0;
        let total = if has_past { 4 } else { 3 };
        let (key_shape, value_shape) = if pretransposed {
            (vec![1, 2, 3, 1], vec![1, 2, 3, 2])
        } else {
            (vec![1, 3, 2], vec![1, 3, 4])
        };
        let mask_shape = match mode {
            1 => vec![1],
            2 => vec![5],
            3 => vec![1, total],
            4 => vec![1, 2, total],
            _ => vec![],
        };
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let dtype = DataType::Float32;
        let mut input = |name, dtype, dims: &[usize]| {
            let id = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
            graph.add_input(id);
            Some(id)
        };
        let mask_dtype = if mode == 3 {
            DataType::Int32
        } else {
            DataType::Int64
        };
        let inputs = vec![
            input("q", dtype, &[1, 2, 2]),
            input("k", dtype, &key_shape),
            input("v", dtype, &value_shape),
            input("bias", dtype, &[8]),
            (mode != 0)
                .then(|| input("padding", mask_dtype, &mask_shape))
                .flatten(),
            input("attention_bias", dtype, &[1, 1, 2, total]),
            has_past
                .then(|| input("past_key", dtype, &[1, 2, 1, 1]))
                .flatten(),
            has_past
                .then(|| input("past_value", dtype, &[1, 2, 1, 2]))
                .flatten(),
        ];
        let mut output = |name, dims: &[usize]| {
            let id = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
            graph.add_output(id);
            id
        };
        let y = output("y", &[1, 2, 4]);
        let pk = output("present_key", &[1, 2, total, 1]);
        let pv = output("present_value", &[1, 2, total, 2]);
        let qk = output("qk", &[1, 2, 2, total]);
        let mut node = Node::new(NodeId(0), "MultiHeadAttention", inputs, vec![y, pk, pv, qk]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("num_heads".into(), Attribute::Int(2));
        node.attributes
            .insert("unidirectional".into(), Attribute::Int(1));
        node.attributes
            .insert("mask_filter_value".into(), Attribute::Float(-2.0));
        graph.insert_node(node);

        let q = Tensor::from_f32(&[1, 2, 2], &[0.; 4])?;
        let k_data = if pretransposed {
            [1., 2., 3., 4., 5., 6.]
        } else {
            [1., 4., 2., 5., 3., 6.]
        };
        let v_data = if pretransposed {
            [1., 2., 2., 3., 3., 4., 4., 5., 5., 6., 6., 7.]
        } else {
            [1., 2., 4., 5., 2., 3., 5., 6., 3., 4., 6., 7.]
        };
        let k = Tensor::from_f32(&key_shape, &k_data)?;
        let v = Tensor::from_f32(&value_shape, &v_data)?;
        let b = Tensor::from_f32(&[8], &[1., 1., 1., 1., 1., 2., 3., 4.])?;
        let attention_bias: Vec<_> = (0..2 * total).map(|i| (i % total) as f32 * 0.25).collect();
        let a = Tensor::from_f32(&[1, 1, 2, total], &attention_bias)?;
        let past_k = Tensor::from_f32(&[1, 2, 1, 1], &[0., 3.])?;
        let past_v = Tensor::from_f32(&[1, 2, 1, 2], &[7., 8., 9., 10.])?;
        let mask = match mode {
            1 => Some(Tensor::from_i64(&mask_shape, &[i64::MAX])?),
            2 => Some(Tensor::from_i64(&mask_shape, &[3, 1, 0, 0, 0])?),
            3 => Some(Tensor::from_raw(
                mask_dtype,
                mask_shape.clone(),
                &[0i32, 1, -1, 0]
                    .into_iter()
                    .flat_map(i32::to_ne_bytes)
                    .collect::<Vec<_>>(),
            )?),
            4 => Some(Tensor::from_i64(
                &mask_shape,
                &[i64::MIN, 1 << 32, 1, 1, 1, 0, 1, 0],
            )?),
            _ => None,
        };
        let mut feeds = vec![
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("bias", &b),
            ("attention_bias", &a),
        ];
        if let Some(mask) = &mask {
            feeds.push(("padding", mask));
        }
        if has_past {
            feeds.extend([("past_key", &past_k), ("past_value", &past_v)]);
        }
        let actual = build(graph)?.run(&feeds)?;

        let mut want_key = Vec::new();
        let mut want_value = Vec::new();
        let mut want_logits = Vec::new();
        let mut want_y = vec![0.0; 8];
        for head in 0..2 {
            let mut key = Vec::new();
            let mut value = Vec::new();
            if has_past {
                key.push((3 * head) as f32);
                value.push([7. + (2 * head) as f32, 8. + (2 * head) as f32]);
            }
            for i in 0..3 {
                let x = (1 + 3 * head + i) as f32;
                key.push(x + if pretransposed { 0. } else { 1. });
                let offset = if pretransposed {
                    0.
                } else {
                    (1 + 2 * head) as f32
                };
                value.push([
                    x + offset,
                    x + 1. + offset + if pretransposed { 0. } else { 1. },
                ]);
            }
            want_key.extend(&key);
            want_value.extend(value.iter().flatten().copied());
            for q in 0..2 {
                let scores: Vec<_> = key
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        let keep = match mode {
                            2 => k == 1 || k == 2,
                            3 => k == 1,
                            4 => {
                                if q == 0 {
                                    k != 0
                                } else {
                                    k.is_multiple_of(2)
                                }
                            }
                            _ => true,
                        };
                        if k > q + usize::from(has_past) {
                            f32::MIN
                        } else {
                            x + attention_bias[q * total + k] + if keep { 0. } else { -2. }
                        }
                    })
                    .collect();
                let exps: Vec<_> = scores.iter().map(|x| x.exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (v, exp) in value.iter().zip(exps) {
                    for i in 0..2 {
                        want_y[q * 4 + head * 2 + i] += v[i] * exp / sum;
                    }
                }
                want_logits.extend(scores);
            }
        }
        for (slot, wanted) in [want_y, want_key, want_value, want_logits]
            .into_iter()
            .enumerate()
        {
            let actual = actual[slot].to_vec_f32();
            anyhow::ensure!(
                actual.len() == wanted.len()
                    && actual
                        .iter()
                        .zip(&wanted)
                        .all(|(a, b)| (a - b).abs() < 2e-5),
                "strict MultiHeadAttention padding mode {mode}, output {slot}: got {actual:?}, expected {wanted:?}"
            );
        }
    }

    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let length = Dim::Symbolic(graph.intern_symbol("kv_length"));
    let kv_shape = vec![Dim::Static(1), Dim::Static(1), length, Dim::Static(1)];
    let q = graph.create_named_value("q", DataType::Float32, static_shape([1, 1, 1]));
    let k = graph.create_named_value("k", DataType::Float32, kv_shape.clone());
    let v = graph.create_named_value("v", DataType::Float32, kv_shape);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 1]));
    let qk = graph.create_named_value(
        "qk",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Static(1), Dim::Static(1), length],
    );
    for input in [q, k, v] {
        graph.add_input(input);
    }
    for output in [y, qk] {
        graph.add_output(output);
    }
    let mut node = Node::new(
        NodeId(0),
        "MultiHeadAttention",
        vec![Some(q), Some(k), Some(v)],
        vec![y, qk],
    );
    node.set_outputs(vec![Some(y), None, None, Some(qk)]);
    node.set_domain("com.microsoft");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(1));
    node.attributes
        .insert("unidirectional".into(), Attribute::Int(1));
    graph.insert_node(node);

    // A single decode query attends every supplied token even in causal mode.
    let q = Tensor::from_f32(&[1, 1, 1], &[0.0])?;
    let mut session = build(graph)?;
    for count in [2, 3, 2] {
        let k = Tensor::from_f32(&[1, 1, count, 1], &[1.0, 2.0, 3.0][..count])?;
        let v = Tensor::from_f32(&[1, 1, count, 1], &[4.0, 8.0, 9.0][..count])?;
        let actual = session.run(&[("q", &q), ("k", &k), ("v", &v)])?;
        let expected = if count == 2 { 6.0 } else { 7.0 };
        anyhow::ensure!(
            (actual[0].to_vec_f32()[0] - expected).abs() < 1e-6
                && actual[1].to_vec_f32() == vec![0.0; count],
            "strict MultiHeadAttention decode with symbolic KV length {count} and absent cache outputs"
        );
    }
    println!(
        "PASS: strict MultiHeadAttention projection and additive bias, four padding layouts, causal cache and logits"
    );
    Ok(())
}

fn check_external_attention(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for causal in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let qshape = if causal {
            vec![3, 2, 2]
        } else {
            vec![3, 1, 2, 1]
        };
        let kvshape = if causal {
            vec![3, 4, 1]
        } else {
            vec![3, 1, 4, 1]
        };
        let q = graph.create_named_value("q", DataType::Float32, static_shape(qshape.clone()));
        let k = graph.create_named_value("k", DataType::Float32, static_shape(kvshape.clone()));
        let v = graph.create_named_value("v", DataType::Float32, static_shape(kvshape.clone()));
        let lengths = graph.create_named_value("lengths", DataType::Int64, static_shape([3]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(qshape.clone()));
        for id in [q, k, v, lengths] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mask = if causal {
            None
        } else {
            let id = graph.create_named_value("mask", DataType::Float32, static_shape([1, 3]));
            graph.add_input(id);
            Some(id)
        };
        let mut node = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), mask, None, None, Some(lengths)],
            vec![y],
        );
        node.attributes
            .insert("is_causal".into(), Attribute::Int(i64::from(causal)));
        if causal {
            node.attributes
                .insert("q_num_heads".into(), Attribute::Int(2));
            node.attributes
                .insert("kv_num_heads".into(), Attribute::Int(1));
        }
        graph.insert_node(node);

        let q = Tensor::from_f32(&qshape, &vec![0.; qshape.iter().product()])?;
        let k = Tensor::from_f32(&kvshape, &[0.; 12])?;
        let v = Tensor::from_f32(&kvshape, &[2., 4., 8., 16.].repeat(3))?;
        let mask = Tensor::from_f32(&[1, 3], &[0.; 3])?;
        let mut session = build(graph)?;
        let cases = if causal {
            [
                ([0_i64, 2, 4], [0., 0., 2., 3., 14. / 3., 7.5]),
                ([1, 0, 3], [0., 2., 0., 0., 3., 14. / 3.]),
            ]
        } else {
            [
                ([0_i64, 2, 4], [0., 0., 3., 3., 14. / 3., 14. / 3.]),
                ([1, 0, 3], [2., 2., 0., 0., 14. / 3., 14. / 3.]),
            ]
        };
        for (ids, expected) in cases {
            let bytes = ids
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>();
            let lengths = Tensor::from_raw(DataType::Int64, vec![3], &bytes)?;
            let mut feeds = vec![("q", &q), ("k", &k), ("v", &v), ("lengths", &lengths)];
            if !causal {
                feeds.push(("mask", &mask));
            }
            let actual = session.run(&feeds)?[0].to_vec_f32();
            let expected = if causal {
                expected
                    .into_iter()
                    .flat_map(|value| [value, value])
                    .collect::<Vec<_>>()
            } else {
                expected.to_vec()
            };
            anyhow::ensure!(
                actual.len() == expected.len()
                    && actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (a - b).abs() < 1e-5),
                "strict external Attention causal={causal}, lengths={ids:?}: got {actual:?}, expected {expected:?}"
            );
        }
        let bytes = [0_i64, 5, 4]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>();
        let invalid = Tensor::from_raw(DataType::Int64, vec![3], &bytes)?;
        let mut feeds = vec![("q", &q), ("k", &k), ("v", &v), ("lengths", &invalid)];
        if !causal {
            feeds.push(("mask", &mask));
        }
        let error = session
            .run(&feeds)
            .err()
            .ok_or_else(|| anyhow::anyhow!("external Attention accepted an out-of-range length"))?;
        anyhow::ensure!(
            error.to_string().contains("nonpad_kv_seqlen[1]=5"),
            "unexpected bounds error: {error}"
        );
        println!(
            "PASS: strict external Attention causal={causal} with changing per-batch KV lengths"
        );
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let q = graph.create_named_value("q", DataType::Float32, static_shape([1, 1, 1, 1]));
    let mut cache_shape = static_shape([1, 1, 1, 1]);
    let sequence = nxrt_ir::Dim::Symbolic(graph.intern_symbol("sequence"));
    cache_shape[2] = sequence;
    let k = graph.create_named_value("k", DataType::Float32, cache_shape.clone());
    let v = graph.create_named_value("v", DataType::Float32, cache_shape);
    let mask = graph.create_named_value("mask", DataType::Bool, vec![sequence]);
    let output = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 1, 1]));
    for input in [q, k, v, mask] {
        graph.add_input(input);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![output],
    ));
    let mut session = build(graph)?;
    anyhow::ensure!(
        session
            .graph()
            .nodes()
            .values()
            .all(|node| node.op_type == "NativePluginFused"),
        "dynamic masked Attention must execute in Drift"
    );
    let q = Tensor::from_f32(&[1, 1, 1, 1], &[0.])?;
    for (sequence, expected) in [(2, 2.), (3, 4.), (2, 2.)] {
        let k = Tensor::from_f32(&[1, 1, sequence, 1], &[0.; 3][..sequence])?;
        let v = Tensor::from_f32(&[1, 1, sequence, 1], &[2., 11., 6.][..sequence])?;
        let mask = Tensor::from_raw(DataType::Bool, vec![sequence], &[1, 0, 1][..sequence])?;
        let output = session.run(&[("q", &q), ("k", &k), ("v", &v), ("mask", &mask)])?;
        anyhow::ensure!(
            (output[0].to_vec_f32()[0] - expected).abs() < 1e-6,
            "dynamic masked Attention gave wrong values for KV length {sequence}"
        );
    }
    println!("PASS: Drift masked Attention specializes changing KV lengths");
    Ok(())
}

fn check_gated_operations(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let shape = [2, 2, 6];
    let values: Vec<_> = (0..24).map(|i| (i as f32 - 11.0) * 0.25).collect();
    let x = Tensor::from_f32(&shape, &values)?;
    let updates: Vec<_> = values.iter().rev().copied().collect();
    let y = Tensor::from_f32(&shape, &updates)?;
    let gates = [-1.0, 0.0, 0.25, 2.0];
    let gate = Tensor::from_f32(&[2, 2, 1], &gates)?;
    let epsilon = 0.03125;
    let scales = [0.5, 2.0, -0.25];
    let scale = Tensor::from_f32(&[3], &scales)?;
    for (op, activation) in [
        ("GatedAdd", None),
        ("GatedRMSNorm", None),
        ("GatedRMSNorm", Some("swish")),
        ("GatedRMSNorm", Some("sigmoid")),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("com.microsoft", 1);
        let inputs = [
            ("x", &x),
            ("value", if op == "GatedAdd" { &y } else { &scale }),
            ("gate", if op == "GatedAdd" { &gate } else { &y }),
        ];
        let ports = inputs
            .iter()
            .map(|(name, tensor)| {
                let port = graph.create_named_value(
                    *name,
                    DataType::Float32,
                    static_shape(tensor.shape.iter().copied()),
                );
                graph.add_input(port);
                Some(port)
            })
            .collect();
        let output = graph.create_named_value("output", DataType::Float32, static_shape(shape));
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op, ports, vec![output]);
        node.set_domain("com.microsoft");
        if op == "GatedRMSNorm" {
            node.attributes
                .insert("epsilon".into(), Attribute::Float(epsilon));
        }
        if let Some(activation) = activation {
            node.attributes
                .insert("activation".into(), Attribute::String(activation.into()));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        let result = session.run(&inputs)?;
        let actual = result[0].to_vec_f32();
        assert_eq!(result[0].shape, shape);
        for (i, &v) in values.iter().enumerate() {
            let expected = if op == "GatedAdd" {
                v + gates[i / 6] * updates[i]
            } else {
                let start = i / 3 * 3;
                let sum: f32 = values[start..start + 3].iter().map(|v| v * v).sum();
                let sigmoid = 1.0 / (1.0 + (-updates[i]).exp());
                let gated = if activation == Some("sigmoid") {
                    sigmoid
                } else {
                    updates[i] * sigmoid
                };
                v / (sum / 3.0 + epsilon).sqrt() * scales[i % 3] * gated
            };
            assert!(
                (actual[i] - expected).abs() < 2e-5,
                "{op} at {i}: {} != {expected}",
                actual[i]
            );
        }
    }
    println!("PASS: strict FP32 GatedAdd and grouped GatedRMSNorm (SiLU, Swish, and Sigmoid)");
    Ok(())
}

fn check_linear_attention_gate(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let shape = [1, 2, 2];
    let activations = [-100.0f32, 100.0, -1.0, 0.5];
    let beta_input = [-4.0f32, -0.5, 0.0, 3.0];
    let bias = [0.5f32, -1.0];
    let scales = [-2.0f32, -0.25];
    let a = Tensor::from_f32(&shape, &activations)?;
    let b = Tensor::from_f32(&shape, &beta_input)?;
    let bias_tensor = Tensor::from_f32(&[2], &bias)?;
    let scale_tensor = Tensor::from_f32(&[2], &scales)?;
    for (provide_b, beta, keep_output_slot) in [
        (false, false, false),
        (false, false, true),
        (true, false, true),
        (true, true, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("com.microsoft", 1);
        let mut feeds = vec![("a", &a), ("bias", &bias_tensor), ("scale", &scale_tensor)];
        if provide_b {
            feeds.push(("b", &b));
        }
        let mut ports: Vec<_> = feeds
            .iter()
            .map(|(name, tensor)| {
                let port = graph.create_named_value(
                    *name,
                    DataType::Float32,
                    static_shape(tensor.shape.iter().copied()),
                );
                graph.add_input(port);
                Some(port)
            })
            .collect();
        if keep_output_slot && !provide_b {
            ports.push(None);
        }
        let decay = graph.create_named_value("decay", DataType::Float32, static_shape(shape));
        graph.add_output(decay);
        let mut outputs = vec![Some(decay)];
        if keep_output_slot {
            outputs.push(beta.then(|| {
                let port = graph.create_named_value("beta", DataType::Float32, static_shape(shape));
                graph.add_output(port);
                port
            }));
        }
        let mut node =
            Node::new_with_output_slots(NodeId(0), "LinearAttentionGate", ports, outputs);
        node.set_domain("com.microsoft");
        graph.insert_node(node);
        let mut session = build(graph)?;
        let result = session.run(&feeds)?;
        assert_eq!(result.len(), if beta { 2 } else { 1 });
        assert_eq!(result[0].shape, shape);
        for (i, actual) in result[0].to_vec_f32().into_iter().enumerate() {
            let z = activations[i] + bias[i % 2];
            let expected = (z.max(0.0) + (-z.abs()).exp().ln_1p()) * scales[i % 2];
            assert!(
                (actual - expected).abs() < 2e-5,
                "gate decay [{i}]: {actual} != {expected}"
            );
        }
        if beta {
            for (input, actual) in beta_input.into_iter().zip(result[1].to_vec_f32()) {
                let expected = 1.0 / (1.0 + (-input).exp());
                assert!(
                    (actual - expected).abs() < 2e-6,
                    "gate beta: {actual} != {expected}"
                );
            }
        }
    }
    println!("PASS: strict FP32 LinearAttentionGate stabilizes Softplus and handles optional beta");
    Ok(())
}

fn check_group_query_attention(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for packed in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let qshape = vec![2, 1, if packed { 8 } else { 4 }];
        let past_capacity = if packed { 3 } else { 4 };
        let past_shape = [2, 1, past_capacity, 2];
        let mut present_shape = static_shape([2, 1, 4, 2]);
        if packed {
            present_shape[2] = nxrt_ir::Dim::Symbolic(graph.intern_symbol("present_sequence"));
        }
        let q = graph.create_named_value("q", DataType::Float32, static_shape(qshape.clone()));
        let pk = graph.create_named_value("pk", DataType::Float32, static_shape(past_shape));
        let pv = graph.create_named_value("pv", DataType::Float32, static_shape(past_shape));
        let lengths = graph.create_named_value("lengths", DataType::Int32, static_shape([2]));
        let total = graph.create_named_value("total", DataType::Int32, static_shape([]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 1, 4]));
        let present_k =
            graph.create_named_value("present_k", DataType::Float32, present_shape.clone());
        let present_v = graph.create_named_value("present_v", DataType::Float32, present_shape);
        let mut slots = vec![
            Some(q),
            None,
            None,
            Some(pk),
            Some(pv),
            Some(lengths),
            Some(total),
        ];
        for id in [q, pk, pv, lengths, total] {
            graph.add_input(id);
        }
        if !packed {
            for (slot, name) in [(1, "k"), (2, "v")] {
                let id = graph.create_named_value(name, DataType::Float32, static_shape([2, 1, 2]));
                graph.add_input(id);
                slots[slot] = Some(id);
            }
        }
        for output in [y, present_k, present_v] {
            graph.add_output(output);
        }
        let mut node = Node::new(
            NodeId(0),
            "GroupQueryAttention",
            slots,
            vec![y, present_k, present_v],
        );
        node.set_domain("com.microsoft");
        for (name, value) in [
            ("num_heads", 2),
            ("kv_num_heads", 1),
            ("local_window_size", 2),
        ] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        let q = if packed {
            Tensor::from_f32(&qshape, &[0., 0., 0., 0., 9., 10., 12., 14.].repeat(2))?
        } else {
            Tensor::from_f32(&qshape, &[0.; 8])?
        };
        let k = Tensor::from_f32(&[2, 1, 2], &[9., 10.].repeat(2))?;
        let v = Tensor::from_f32(&[2, 1, 2], &[12., 14.].repeat(2))?;
        let pk = Tensor::from_f32(
            &past_shape,
            &[1., 2., 3., 4., 5., 6., 7., 8.][..2 * past_capacity].repeat(2),
        )?;
        let pv = Tensor::from_f32(
            &past_shape,
            &[2., 4., 6., 8., 14., 16., 18., 20.][..2 * past_capacity].repeat(2),
        )?;
        for (last, count, expected, key, value) in [
            (
                [0_i32, 2],
                3_i32,
                [12., 14., 12., 14., 9., 11., 9., 11.],
                [
                    9., 10., 0., 0., 0., 0., 0., 0., 1., 2., 3., 4., 9., 10., 0., 0.,
                ],
                [
                    12., 14., 0., 0., 0., 0., 0., 0., 2., 4., 6., 8., 12., 14., 0., 0.,
                ],
            ),
            (
                [3, 1],
                4,
                [13., 15., 13., 15., 7., 9., 7., 9.],
                [
                    1., 2., 3., 4., 5., 6., 9., 10., 1., 2., 9., 10., 0., 0., 0., 0.,
                ],
                [
                    2., 4., 6., 8., 14., 16., 12., 14., 2., 4., 12., 14., 0., 0., 0., 0.,
                ],
            ),
        ] {
            let bytes = last
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            let lengths = Tensor::from_raw(DataType::Int32, vec![2], &bytes)?;
            let total = Tensor::from_raw(DataType::Int32, vec![], &count.to_le_bytes())?;
            let mut feeds = vec![
                ("q", &q),
                ("pk", &pk),
                ("pv", &pv),
                ("lengths", &lengths),
                ("total", &total),
            ];
            if !packed {
                feeds.extend([("k", &k), ("v", &v)]);
            }
            let actual = session.run(&feeds)?;
            let output = actual[0].to_vec_f32();
            let capacity = past_capacity.max(count as usize);
            let expected_cache = |padded: &[f32]| {
                padded
                    .chunks_exact(8)
                    .flat_map(|row| row[..2 * capacity].iter().copied())
                    .collect::<Vec<_>>()
            };
            let key = expected_cache(&key);
            let value = expected_cache(&value);
            anyhow::ensure!(
                output == expected
                    && actual[1].to_vec_f32() == key
                    && actual[2].to_vec_f32() == value,
                "strict packed={packed} GroupQueryAttention lengths={last:?}: got {output:?}, {:?}, {:?}",
                actual[1].to_vec_f32(),
                actual[2].to_vec_f32()
            );
        }
        println!(
            "PASS: strict GroupQueryAttention packed={packed}, ragged cache, zeroed tail and local window"
        );
    }
    Ok(())
}

fn check_lrn(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (shape, size, explicit) in [
        (vec![2, 5], 4_usize, true),
        (vec![2, 5, 3], 3, false),
        (vec![2, 5, 2, 3], 8, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let input = graph.create_named_value("x", DataType::Float32, static_shape(shape.clone()));
        let output = graph.create_named_value("y", DataType::Float32, static_shape(shape.clone()));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "LRN", vec![Some(input)], vec![output]);
        node.attributes
            .insert("size".into(), Attribute::Int(size as i64));
        let (alpha, beta, bias) = if explicit {
            for (name, value) in [("alpha", 0.1), ("beta", 0.5), ("bias", 2.0)] {
                node.attributes.insert(name.into(), Attribute::Float(value));
            }
            (0.1_f32, 0.5_f32, 2.0_f32)
        } else {
            (0.0001, 0.75, 1.0)
        };
        graph.insert_node(node);
        let count = shape.iter().product();
        let data = (0..count).map(|i| (i % 17) as f32 - 8.).collect::<Vec<_>>();
        let spatial = shape[2..].iter().product::<usize>();
        let channels = shape[1];
        let expected = data
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                let channel = index / spatial % channels;
                let batch_base = index / (channels * spatial) * channels * spatial;
                let offset = index % spatial;
                let first = channel.saturating_sub((size - 1) / 2);
                let last = (channel + size / 2).min(channels - 1);
                let sum = (first..=last)
                    .map(|c| data[batch_base + c * spatial + offset].powi(2))
                    .sum::<f32>();
                value / (bias + alpha / size as f32 * sum).powf(beta)
            })
            .collect::<Vec<_>>();
        let x = Tensor::from_f32(&shape, &data)?;
        let actual = build(graph)?.run(&[("x", &x)])?[0].to_vec_f32();
        anyhow::ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 1e-5),
            "strict LRN shape={shape:?} size={size}: got {actual:?}, expected {expected:?}"
        );
    }
    println!("PASS: strict FP32 LRN with odd and even channel windows at ranks two through four");
    Ok(())
}

fn check_channel_normalization(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let shape = [1, 2, 2, 2];
    let values = [1., 2., 3., 4., 5., 6., 7., 8.];
    let data = Tensor::from_f32(&shape, &values)?;
    let scale = Tensor::from_f32(&[2], &[2., 3.])?;
    let bias = Tensor::from_f32(&[2], &[1., -1.])?;
    let mean = Tensor::from_f32(&[2], &[2.5, 6.5])?;
    let variance = Tensor::from_f32(&[2], &[1.25, 1.25])?;
    let expected = values
        .iter()
        .enumerate()
        .map(|(i, input)| {
            let channel = i / 4;
            (input - [2.5, 6.5][channel]) / (1.25_f32 + 1e-5).sqrt() * [2., 3.][channel]
                + [1., -1.][channel]
        })
        .collect::<Vec<_>>();
    for (op, batch) in [
        ("BatchNormalization", true),
        ("InstanceNormalization", false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let input = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let output = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        graph.add_input(input);
        graph.add_output(output);
        let mut inputs = vec![Some(input)];
        let mut feeds = vec![("x", &data)];
        for (name, tensor) in [
            ("scale", &scale),
            ("bias", &bias),
            ("mean", &mean),
            ("variance", &variance),
        ]
        .into_iter()
        .take(if batch { 4 } else { 2 })
        {
            let id = graph.create_named_value(name, DataType::Float32, static_shape([2]));
            graph.add_input(id);
            inputs.push(Some(id));
            feeds.push((name, tensor));
        }
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
        let actual = build(graph)?.run(&feeds)?;
        let values = actual[0].to_vec_f32();
        anyhow::ensure!(
            values
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-5),
            "strict {op}: expected {expected:?}, got {values:?}"
        );
        println!("PASS: strict FP32 {op} across channels");
    }
    Ok(())
}

fn check_clip(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let x = Tensor::from_f32(&[5], &[-2., -1., 0., 1., 2.])?;
    let bounds = [
        Tensor::from_f32(&[], &[-1.])?,
        Tensor::from_f32(&[], &[1.])?,
    ];
    for (opset, include_min, expected) in [
        (10, true, [-1., -1., 0., 1., 1.]),
        (18, true, [-1., -1., 0., 1., 1.]),
        (18, false, [-2., -1., 0., 1., 1.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let width = Dim::Symbolic(graph.intern_symbol("width"));
        let input = graph.create_named_value("x", DataType::Float32, vec![width]);
        let output = graph.create_named_value("y", DataType::Float32, vec![width]);
        graph.add_input(input);
        graph.add_output(output);
        let mut inputs = vec![Some(input)];
        let mut feeds = vec![("x", &x)];
        if opset >= 11 {
            for (index, name) in ["min", "max"].into_iter().enumerate() {
                if index == 0 && !include_min {
                    inputs.push(None);
                } else {
                    let id = graph.create_named_value(name, DataType::Float32, static_shape([]));
                    graph.add_input(id);
                    inputs.push(Some(id));
                    feeds.push((name, &bounds[index]));
                }
            }
        }
        let mut node = Node::new(NodeId(0), "Clip", inputs, vec![output]);
        if opset < 11 {
            node.attributes.insert("min".into(), Attribute::Float(-1.0));
            node.attributes.insert("max".into(), Attribute::Float(1.0));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        let actual = session.run(&feeds)?;
        anyhow::ensure!(
            actual[0].to_vec_f32() == expected,
            "strict Clip opset {opset}, min present={include_min} differs"
        );
        let resized = Tensor::from_f32(&[2], &[-2., 2.])?;
        feeds[0] = ("x", &resized);
        let actual = session.run(&feeds)?;
        anyhow::ensure!(
            actual[0].to_vec_f32() == [expected[0], expected[4]],
            "strict Clip with a changed extent differs"
        );
    }
    println!("PASS: strict FP32 Clip with legacy attributes and optional scalar inputs");
    Ok(())
}

fn check_cumsum(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let data = Tensor::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.])?;
    let axis = Tensor::from_raw(DataType::Int32, vec![], &(-1_i32).to_le_bytes())?;
    for (exclusive, reverse, expected) in [
        (false, false, [1., 3., 6., 4., 9., 15.]),
        (true, false, [0., 1., 3., 0., 4., 9.]),
        (false, true, [6., 5., 3., 15., 11., 6.]),
        (true, true, [5., 3., 0., 11., 6., 0.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
        let dim = graph.create_named_value("axis", DataType::Int32, static_shape([]));
        let output = graph.create_named_value("y", DataType::Float32, static_shape([2, 3]));
        graph.add_input(input);
        graph.add_input(dim);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "CumSum",
            vec![Some(input), Some(dim)],
            vec![output],
        );
        node.attributes
            .insert("exclusive".into(), Attribute::Int(i64::from(exclusive)));
        node.attributes
            .insert("reverse".into(), Attribute::Int(i64::from(reverse)));
        graph.insert_node(node);
        let actual = build(graph)?.run(&[("x", &data), ("axis", &axis)])?;
        anyhow::ensure!(
            actual[0].to_vec_f32() == expected,
            "strict CumSum exclusive={exclusive} reverse={reverse}: expected {expected:?}, got {:?}",
            actual[0].to_vec_f32()
        );
    }
    println!("PASS: strict FP32 CumSum with all reverse and exclusive flags");
    for (exclusive, reverse) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let width = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0));
        let shape = vec![nxrt_ir::Dim::Static(2), width];
        let data = graph.create_named_value("x", DataType::Int64, shape.clone());
        let axis = graph.create_named_value("axis", DataType::Int64, static_shape([]));
        let output = graph.create_named_value("y", DataType::Int64, shape);
        graph.add_input(data);
        graph.add_input(axis);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "CumSum",
            vec![Some(data), Some(axis)],
            vec![output],
        );
        node.attributes
            .insert("exclusive".into(), Attribute::Int(i64::from(exclusive)));
        node.attributes
            .insert("reverse".into(), Attribute::Int(i64::from(reverse)));
        graph.insert_node(node);
        let mut session = build(graph)?;
        for (width, scan_axis) in [(3, -1_i64), (3, 0), (1, 1), (0, -1), (3, -1)] {
            let values = [i64::MAX, 2, -3, (1_i64 << 32) - 1, 4, -9];
            let data = Tensor::from_i64(&[2, width], &values[..2 * width])?;
            let axis = Tensor::from_i64(&[], &[scan_axis])?;
            let output = session.run(&[("x", &data), ("axis", &axis)])?;
            let mut expected = vec![0i64; 2 * width];
            let (lines, size, stride) = if scan_axis == 0 {
                (width, 2, width)
            } else {
                (2, width, 1)
            };
            for line in 0..lines {
                let base = if scan_axis == 0 { line } else { line * width };
                let mut sum = 0i64;
                for step in 0..size {
                    let position = if reverse { size - 1 - step } else { step };
                    let index = base + position * stride;
                    let next = sum.wrapping_add(values[index]);
                    expected[index] = if exclusive { sum } else { next };
                    sum = next;
                }
            }
            let expected: Vec<_> = expected.into_iter().flat_map(i64::to_le_bytes).collect();
            anyhow::ensure!(
                output[0].shape == [2, width] && output[0].as_bytes() == expected,
                "strict INT64 CumSum differs at width={width}, axis={scan_axis}, exclusive={exclusive}, reverse={reverse}"
            );
        }
    }
    println!("PASS: strict INT64 CumSum with dynamic shape, axes, carry and overflow");
    Ok(())
}

fn check_cumprod(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let input = Tensor::from_f32(&[2, 5], &[2., -3., 0., 4., -2., 3., 1., 2., -1., 5.])?;
    for (exclusive, reverse, along_channels, expected) in [
        (
            false,
            false,
            true,
            [2., -6., -0., -0., 0., 3., 3., 6., -6., -30.],
        ),
        (
            true,
            false,
            true,
            [1., 2., -6., -0., -0., 1., 3., 3., 6., -6.],
        ),
        (
            false,
            true,
            true,
            [0., 0., -0., -8., -2., -30., -10., -10., -5., 5.],
        ),
        (
            true,
            true,
            true,
            [0., -0., -8., -2., 1., -10., -10., -5., 5., 1.],
        ),
        (true, true, false, [3., 1., 2., -1., 5., 1., 1., 1., 1., 1.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 26);
        let data = graph.create_named_value("x", DataType::Float32, static_shape([2, 5]));
        let axis = graph.create_named_value("axis", DataType::Int64, static_shape([]));
        let output = graph.create_named_value("y", DataType::Float32, static_shape([2, 5]));
        graph.add_input(data);
        graph.add_input(axis);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "CumProd",
            vec![Some(data), Some(axis)],
            vec![output],
        );
        node.attributes
            .insert("exclusive".into(), Attribute::Int(i64::from(exclusive)));
        node.attributes
            .insert("reverse".into(), Attribute::Int(i64::from(reverse)));
        graph.insert_node(node);
        let axis = Tensor::from_raw(
            DataType::Int64,
            vec![],
            &(-i64::from(along_channels)).to_le_bytes(),
        )?;
        let actual = build(graph)?.run(&[("x", &input), ("axis", &axis)])?[0].to_vec_f32();
        anyhow::ensure!(
            actual == expected,
            "strict CumProd channels={along_channels} exclusive={exclusive} reverse={reverse}: got {actual:?}, expected {expected:?}"
        );
    }
    println!("PASS: strict FP32 CumProd across channel packs and a non-channel axis");
    Ok(())
}

fn check_attr_activations(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for sigmoid_slot in [0, 1] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let rows = Dim::Symbolic(graph.intern_symbol("rows"));
        let x = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(1)]);
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 3]));
        let gate = graph.create_named_value("gate", DataType::Float32, vec![rows, Dim::Static(1)]);
        let output =
            graph.create_named_value("output", DataType::Float32, vec![rows, Dim::Static(3)]);
        graph.add_input(x);
        graph.add_input(y);
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(x)], vec![gate]));
        let mut args = vec![Some(y); 2];
        args[sigmoid_slot] = Some(gate);
        graph.insert_node(Node::new(NodeId(1), "Mul", args, vec![output]));
        let mut session = build(graph)?;
        let weights = [-4., 3., 7.];
        let y = Tensor::from_f32(&[1, 3], &weights)?;
        for values in [&[-2., 0., 2.][..], &[0.5_f32][..], &[][..]] {
            let x = Tensor::from_f32(&[values.len(), 1], values)?;
            let output = session.run(&[("x", &x), ("y", &y)])?;
            let expected: Vec<_> = values
                .iter()
                .flat_map(|x| weights.map(|weight| weight / (1. + (-x).exp())))
                .collect();
            anyhow::ensure!(
                output[0].shape == [values.len(), 3]
                    && output[0]
                        .to_vec_f32()
                        .iter()
                        .zip(expected)
                        .all(|(out, expected)| (out - expected).abs() < 1e-5),
                "strict dynamic Sigmoid followed by Mul differs for slot {sigmoid_slot}"
            );
        }
    }
    let values: [f32; 5] = [-3., -1., 0., 1., 3.];
    let data = Tensor::from_f32(&[5], &values)?;
    let factors = [1., 2., 3., 4., 5.];
    let factor = Tensor::from_f32(&[5], &factors)?;
    for (op, opset) in [
        ("HardSigmoid", 18),
        ("Swish", 24),
        ("SwiGLU", 28),
        ("LeakyRelu", 18),
        ("Elu", 18),
        ("Celu", 18),
        ("ThresholdedRelu", 18),
        ("Selu", 18),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let shape = if op == "Swish" {
            vec![Dim::Symbolic(graph.intern_symbol("length"))]
        } else {
            static_shape([5])
        };
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let y = graph.create_named_value("y", DataType::Float32, shape);
        graph.add_input(x);
        graph.add_output(y);
        let mut feeds = vec![("x", &data)];
        let mut inputs = vec![Some(x)];
        if op == "SwiGLU" {
            let b = graph.create_named_value("b", DataType::Float32, static_shape([5]));
            graph.add_input(b);
            inputs.push(Some(b));
            feeds.push(("b", &factor));
        }
        let mut node = Node::new(NodeId(0), op, inputs, vec![y]);
        node.attributes
            .insert("alpha".into(), Attribute::Float(0.5));
        if op == "HardSigmoid" {
            node.attributes.insert("beta".into(), Attribute::Float(0.2));
        }
        if op == "Selu" {
            node.attributes
                .insert("gamma".into(), Attribute::Float(0.8));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        let actual = session.run(&feeds)?;
        if op == "Swish" {
            let empty = Tensor::from_f32(&[0], &[])?;
            anyhow::ensure!(
                session.run(&[("x", &empty)])?[0].shape == [0],
                "dynamic Swish changed an empty output shape"
            );
        }
        for (index, (&value, produced)) in values.iter().zip(actual[0].to_vec_f32()).enumerate() {
            let expected = match op {
                "HardSigmoid" => (0.5 * value + 0.2).clamp(0., 1.),
                "LeakyRelu" if value < 0. => 0.5 * value,
                "Elu" if value < 0. => 0.5 * value.exp_m1(),
                "Celu" if value < 0. => 0.5 * (value / 0.5).exp_m1(),
                "Selu" if value < 0. => 0.8 * 0.5 * value.exp_m1(),
                "Selu" => 0.8 * value,
                "ThresholdedRelu" if value <= 0.5 => 0.,
                "Swish" => value / (1. + (-0.5 * value).exp()),
                "SwiGLU" => value / (1. + (-0.5 * value).exp()) * factors[index],
                _ => value,
            };
            anyhow::ensure!(
                (produced - expected).abs() < 1e-5,
                "strict {op} value {value} expected {expected}, got {produced}"
            );
        }
        println!("PASS: strict FP32 {op} with runtime tensors and explicit attributes");
    }
    Ok(())
}

fn check_shrink_and_bias_gelu(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for custom in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([7]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([7]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([7]));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Shrink", vec![Some(x)], vec![y]);
        if custom {
            node.attributes.insert("lambd".into(), Attribute::Float(1.));
            node.attributes
                .insert("bias".into(), Attribute::Float(0.25));
        }
        graph.insert_node(node);
        if custom {
            graph.add_output(z);
            graph.insert_node(Node::new(NodeId(1), "Neg", vec![Some(y)], vec![z]));
        }
        let input = Tensor::from_f32(&[7], &[-2., -1., -0.5, f32::NAN, 0.5, 1., 2.])?;
        let result = build(graph)?.run(&[("x", &input)])?;
        let expected = if custom {
            [-1.75, 0., 0., 0., 0., 0., 1.75]
        } else {
            [-2., -1., 0., 0., 0., 1., 2.]
        };
        anyhow::ensure!(
            result[0].to_vec_f32() == expected,
            "strict Shrink failed (custom={custom})"
        );
        if custom {
            anyhow::ensure!(
                result[1].to_vec_f32() == expected.map(|x| -x),
                "strict Shrink followed by Neg failed"
            );
        }
    }
    println!("PASS: strict FP32 Shrink with default and explicit thresholds");

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    graph.set_opset_import("com.microsoft", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3]));
    graph.add_input(x);
    graph.add_input(bias);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "BiasGelu", vec![Some(x), Some(bias)], vec![y]);
    node.set_domain("com.microsoft");
    graph.insert_node(node);
    let x = Tensor::from_f32(&[2, 3], &[0., 0., 0., 1., 1., 1.])?;
    let bias = Tensor::from_f32(&[3], &[-1., 0., 1.])?;
    let actual = build(graph)?.run(&[("x", &x), ("bias", &bias)])?[0].to_vec_f32();
    let expected = [-0.15865526, 0., 0.8413447, 0., 0.8413447, 1.9544997];
    anyhow::ensure!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-6),
        "strict BiasGelu expected {expected:?}, got {actual:?}"
    );
    println!("PASS: strict FP32 BiasGelu with runtime bias broadcast across rows");
    Ok(())
}

fn check_conv2d(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let input_shape = [1, 2, 3, 3];
    let data = Tensor::from_f32(
        &input_shape,
        &[
            1., 2., 3., 4., 5., 6., 7., 8., 9., 11., 12., 13., 14., 15., 16., 17., 18., 19.,
        ],
    )?;
    let bias = Tensor::from_f32(&[2], &[1., -2.])?;
    for (group, values) in [
        (
            1,
            vec![
                1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 0.,
            ],
        ),
        (2, vec![1., 0., 0., 1., 0., 1., 1., 0.]),
    ] {
        let weight_shape = [2, 2 / group, 2, 2];
        let weight = Tensor::from_f32(&weight_shape, &values)?;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(input_shape));
        let w = graph.create_named_value("weight", DataType::Float32, static_shape(weight_shape));
        let b = graph.create_named_value("bias", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 2, 2]));
        for id in [x, w, b] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w), Some(b)], vec![y]);
        node.attributes
            .insert("group".into(), Attribute::Int(group as i64));
        graph.insert_node(node);
        let actual = build(graph)?.run(&[("x", &data), ("weight", &weight), ("bias", &bias)])?;
        let values = actual[0].to_vec_f32();
        anyhow::ensure!(
            values == [7., 9., 13., 15., 24., 26., 30., 32.],
            "strict Conv group={group} differs: {values:?}"
        );
        println!("PASS: strict FP32 Conv2d group={group} with runtime weights and bias");
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, 3, 4]));
    let w = graph.create_named_value("weight", DataType::Float32, static_shape([1, 1, 2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 2, 2]));
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w)], vec![y]);
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![1, 2]));
    node.attributes
        .insert("dilations".into(), Attribute::Ints(vec![2, 1]));
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 0, 0, 1]));
    graph.insert_node(node);
    let data = Tensor::from_f32(
        &[1, 1, 3, 4],
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
    )?;
    let kernel = Tensor::from_f32(&[1, 1, 2, 2], &[1.; 4])?;
    let actual = build(graph)?.run(&[("x", &data), ("weight", &kernel)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == [11., 15., 22., 30.],
        "strict Conv with dilation, strides, and asymmetric padding differs"
    );
    println!("PASS: strict FP32 Conv2d with dilation, strides, and asymmetric padding");

    Ok(())
}

fn check_top_k_payloads(path: &std::path::Path, device: &str) -> anyhow::Result<()> {
    use anyhow::Context as _;
    use nxrt_loader::{Model, encode_model};

    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path.to_path_buf(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);

    let build = |dtype, opset, axis, largest, wrong_attribute| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", dtype, static_shape([3, 7]));
        let mut shape = static_shape([3, 7]);
        let axis_index = if axis < 0 { 1 } else { 0 };
        shape[axis_index] = if opset < 10 {
            Dim::Static(3)
        } else {
            Dim::Symbolic(graph.intern_symbol("top_count"))
        };
        let values = graph.create_named_value("values", dtype, shape.clone());
        let indices = graph.create_named_value("indices", DataType::Int64, shape);
        graph.add_input(x);
        graph.add_output(values);
        graph.add_output(indices);
        let mut inputs = vec![Some(x)];
        if opset >= 10 {
            let k = graph.create_named_value("k", DataType::Int64, static_shape([1]));
            graph.add_input(k);
            inputs.push(Some(k));
        }
        let mut node = Node::new(NodeId(0), "TopK", inputs, vec![values, indices]);
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        if opset < 10 {
            node.attributes.insert("k".into(), Attribute::Int(3));
        }
        if opset >= 11 || wrong_attribute {
            node.attributes
                .insert("largest".into(), Attribute::Int(i64::from(largest)));
        }
        graph.insert_node(node);
        Ok::<_, anyhow::Error>(
            InferenceSession::builder()
                .model_bytes(encode_model(&Model::new(&graph))?)
                .execution_provider(provider.clone())
                // Keep TopK's authored dtype and attribute admission boundaries.
                .option("opset_conversion", "none")
                .build()?,
        )
    };

    for (dtype, exponent, quiet, one) in [
        (DataType::Float16, 0x7c00u16, 0x0200, 0x3c00),
        (DataType::BFloat16, 0x7f80u16, 0x0040, 0x3f80),
    ] {
        // Include distinct NaN payloads, subnormals, signed zeros, infinities,
        // and identical keys at different indices. No host conversion touches values.
        let sign = 0x8000;
        let bits = [
            exponent | 1,
            0,
            sign,
            1,
            sign | 1,
            one,
            one,
            sign | exponent | quiet | 1,
            exponent,
            1,
            sign | exponent,
            0,
            sign,
            1,
            exponent | quiet | 2,
            exponent | 1,
            sign | 1,
            0,
            one,
            one,
            sign,
        ];
        let raw: Vec<_> = bits.iter().flat_map(|word| word.to_le_bytes()).collect();
        let data = Tensor::from_raw(dtype, vec![3, 7], &raw)?;
        let modern_opset = if dtype == DataType::BFloat16 { 24 } else { 14 };
        let mut cases = vec![(modern_opset, -1, true), (modern_opset, 0, false)];
        if dtype == DataType::Float16 {
            cases.extend([(1, -1, true), (9, 0, true), (10, -1, true)]);
        }
        for (opset, axis, largest) in cases {
            let mut session = build(dtype, opset, axis, largest, false)
                .with_context(|| format!("strict TopK {dtype:?} opset {opset} axis {axis}"))?;
            let (outer, extent, inner) = if axis < 0 { (3, 7, 1) } else { (1, 3, 7) };
            let counts = if opset < 10 {
                vec![3]
            } else {
                vec![1, extent, 2]
            };
            for count in counts {
                let k = Tensor::from_raw(DataType::Int64, vec![1], &(count as i64).to_le_bytes())?;
                let actual = if opset < 10 {
                    session.run(&[("x", &data)])?
                } else {
                    session.run(&[("x", &data), ("k", &k)])?
                };
                let mut indices = vec![0; outer * count * inner];
                let mut expected = vec![0; indices.len() * 2];
                for out in 0..outer {
                    for stride in 0..inner {
                        let source = |index| bits[(out * extent + index) * inner + stride];
                        let mut order = (0..extent).collect::<Vec<_>>();
                        order.sort_by(|&i, &j| {
                            // Reference numeric comparison groups signed zeros.
                            // Group NaNs after numbers for either selection direction.
                            let value = |i| match dtype {
                                DataType::Float16 => half::f16::from_bits(source(i)).to_f32(),
                                DataType::BFloat16 => half::bf16::from_bits(source(i)).to_f32(),
                                _ => unreachable!("paired narrow test dtypes"),
                            };
                            let (left, right) = (value(i), value(j));
                            let ordering = match (left.is_nan(), right.is_nan()) {
                                (true, true) => std::cmp::Ordering::Equal,
                                (true, false) => std::cmp::Ordering::Greater,
                                (false, true) => std::cmp::Ordering::Less,
                                (false, false) if largest => right.partial_cmp(&left).unwrap(),
                                (false, false) => left.partial_cmp(&right).unwrap(),
                            };
                            ordering.then(i.cmp(&j))
                        });
                        for (position, &index) in order[..count].iter().enumerate() {
                            let target = (out * count + position) * inner + stride;
                            indices[target] = index as i64;
                            expected[target * 2..target * 2 + 2]
                                .copy_from_slice(&source(index).to_le_bytes());
                        }
                    }
                }
                let shape = if axis < 0 { [3, count] } else { [count, 7] };
                assert_eq!(actual[0].dtype, dtype);
                assert_eq!(actual[0].shape, shape);
                assert_eq!(
                    actual[0].as_bytes(),
                    expected,
                    "TopK {dtype:?} opset {opset}, axis {axis}"
                );
                assert_eq!(actual[1].shape, shape);
                assert_eq!(actual[1].to_vec_i64(), indices);
            }
            if opset >= 10 {
                for bad in [0i64, extent as i64 + 1] {
                    let k = Tensor::from_raw(DataType::Int64, vec![1], &bad.to_le_bytes())?;
                    assert!(session.run(&[("x", &data), ("k", &k)]).is_err());
                }
            }
        }
    }
    for dtype in [
        DataType::Int32,
        DataType::Int64,
        DataType::Uint32,
        DataType::Uint64,
        DataType::Int16,
        DataType::Uint16,
        DataType::Int8,
        DataType::Uint8,
    ] {
        let width = dtype.byte_size();
        let maximum = u64::MAX >> (64 - 8 * width);
        let sign = 1u64 << (8 * width - 1);
        let nearby = if width == 8 { 1u64 << 53 } else { sign / 2 };
        let bits = [
            nearby,
            nearby + 1,
            nearby - 1,
            0,
            maximum,
            sign - 1,
            sign,
            sign + 1,
            sign,
            1,
            maximum - 1,
            sign - 1,
            nearby,
            nearby + 1,
            nearby + 1,
            maximum,
            sign + 1,
            nearby - 1,
            nearby,
            sign,
            0,
        ];
        let raw: Vec<_> = bits
            .iter()
            .flat_map(|value| value.to_le_bytes().into_iter().take(width))
            .collect();
        let data = Tensor::from_raw(dtype, vec![3, 7], &raw)?;
        let numeric = |left: u64, right: u64| match dtype {
            DataType::Int8 => (left as i8).cmp(&(right as i8)),
            DataType::Int16 => (left as i16).cmp(&(right as i16)),
            DataType::Int32 => (left as i32).cmp(&(right as i32)),
            DataType::Int64 => (left as i64).cmp(&(right as i64)),
            _ => left.cmp(&right),
        };
        for (axis, largest) in [(-1, true), (0, false)] {
            let mut session = build(dtype, 11, axis, largest, false)
                .with_context(|| format!("strict integer TopK {dtype:?}, axis {axis}"))?;
            let (outer, extent, inner) = if axis < 0 { (3, 7, 1) } else { (1, 3, 7) };
            for count in [1, extent, 2] {
                let k = Tensor::from_raw(DataType::Int64, vec![1], &(count as i64).to_le_bytes())?;
                let actual = session.run(&[("x", &data), ("k", &k)])?;
                let mut expected = vec![0; outer * count * inner * width];
                let mut indices = vec![0; outer * count * inner];
                for out in 0..outer {
                    for stride in 0..inner {
                        let source = |index| (out * extent + index) * inner + stride;
                        let mut order = (0..extent).collect::<Vec<_>>();
                        order.sort_by(|&i, &j| {
                            let compare = numeric(bits[source(i)], bits[source(j)]);
                            (if largest { compare.reverse() } else { compare }).then(i.cmp(&j))
                        });
                        for (position, &index) in order[..count].iter().enumerate() {
                            let target = (out * count + position) * inner + stride;
                            let start = source(index) * width;
                            expected[target * width..(target + 1) * width]
                                .copy_from_slice(&raw[start..start + width]);
                            indices[target] = index as i64;
                        }
                    }
                }
                let shape = if axis < 0 { [3, count] } else { [count, 7] };
                assert_eq!(actual[0].dtype, dtype);
                assert_eq!(actual[0].shape, shape);
                assert_eq!(
                    actual[0].as_bytes(),
                    expected,
                    "integer TopK {dtype:?}, axis {axis}"
                );
                assert_eq!(actual[1].shape, shape);
                assert_eq!(actual[1].to_vec_i64(), indices);
            }
        }
    }
    assert!(build(DataType::Int32, 10, -1, true, false).is_err());
    println!(
        "PASS: serialized integer TopK compares exact signed and unsigned payloads through INT64/UINT64"
    );

    let double_bits = [
        0x7ff0_0000_0000_0001_u64,
        0x8000_0000_0000_0000,
        0,
        1,
        0x8000_0000_0000_0001,
        0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x000f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0xfff8_0000_0000_0001,
        0x7ff8_0000_0000_0000,
        0x8010_0000_0000_0000,
        0x4340_0000_0000_0000,
        0x4340_0000_0000_0001,
        0xc340_0000_0000_0000,
        0xc340_0000_0000_0001,
        0xffef_ffff_ffff_ffff,
        0x7fef_ffff_ffff_ffff,
        0xfff0_0000_0000_0002,
    ];
    let raw: Vec<_> = double_bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let data = Tensor::from_raw(DataType::Float64, vec![3, 7], &raw)?;
    for (opset, axis, largest) in [
        (1, -1, true),
        (10, 0, true),
        (11, 0, false),
        (24, -1, false),
    ] {
        let mut session = build(DataType::Float64, opset, axis, largest, false)
            .with_context(|| format!("strict FP64 TopK opset {opset}, axis {axis}"))?;
        let (outer, extent, inner) = if axis < 0 { (3, 7, 1) } else { (1, 3, 7) };
        let counts = if opset < 10 {
            vec![3]
        } else {
            vec![1, extent, 2]
        };
        for count in counts {
            let k = Tensor::from_raw(DataType::Int64, vec![1], &(count as i64).to_le_bytes())?;
            let results = if opset < 10 {
                session.run(&[("x", &data)])?
            } else {
                session.run(&[("x", &data), ("k", &k)])?
            };
            let mut expected_indices = vec![0; outer * count * inner];
            let mut expected_bytes = vec![0; expected_indices.len() * 8];
            for out in 0..outer {
                for stride in 0..inner {
                    let source = |index| double_bits[(out * extent + index) * inner + stride];
                    let mut order = (0..extent).collect::<Vec<_>>();
                    order.sort_by(|&i, &j| {
                        let (left, right) = (f64::from_bits(source(i)), f64::from_bits(source(j)));
                        let numeric = match (left.is_nan(), right.is_nan()) {
                            (true, true) => std::cmp::Ordering::Equal,
                            (true, false) => std::cmp::Ordering::Greater,
                            (false, true) => std::cmp::Ordering::Less,
                            (false, false) if largest => right.partial_cmp(&left).unwrap(),
                            (false, false) => left.partial_cmp(&right).unwrap(),
                        };
                        numeric.then(i.cmp(&j))
                    });
                    for (position, &index) in order[..count].iter().enumerate() {
                        let dst = (out * count + position) * inner + stride;
                        expected_indices[dst] = index as i64;
                        expected_bytes[dst * 8..(dst + 1) * 8]
                            .copy_from_slice(&source(index).to_le_bytes());
                    }
                }
            }
            let shape = if axis < 0 { [3, count] } else { [count, 7] };
            assert_eq!(results[0].dtype, DataType::Float64);
            assert_eq!(results[0].shape, shape);
            assert_eq!(
                results[0].as_bytes(),
                expected_bytes,
                "FP64 TopK opset {opset}, axis {axis}"
            );
            assert_eq!(results[1].shape, shape);
            assert_eq!(results[1].to_vec_i64(), expected_indices);
        }
    }
    println!("PASS: serialized FP64 TopK preserves both raw words for subnormals, NaNs and ties");

    let bf16_boundary = build(DataType::BFloat16, 23, -1, true, false)
        .err()
        .expect("serialized BF16 TopK must reject opset 23");
    assert!(
        format!("{bf16_boundary:#}")
            .contains("BFloat16 is not valid at opset 23; export at opset 24")
    );
    assert!(build(DataType::Float16, 1, -1, false, true).is_err());
    assert!(build(DataType::Float16, 10, -1, false, true).is_err());
    println!("PASS: serialized FP16/BF16 TopK preserves raw payloads, ties and both K schemas");
    Ok(())
}

fn check_space_depth(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let run =
        |op, mode: &str, block, source: &Tensor, shape: [usize; 4]| -> anyhow::Result<Tensor> {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 28);
            let x = graph.create_named_value(
                "x",
                source.dtype,
                static_shape(source.shape.iter().copied()),
            );
            let y = graph.create_named_value("y", source.dtype, static_shape(shape));
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
            node.attributes
                .insert("blocksize".into(), Attribute::Int(block));
            node.attributes
                .insert("mode".into(), Attribute::String(mode.into()));
            graph.insert_node(node);
            Ok(build(graph)?.run(&[("x", source)])?.remove(0))
        };
    for dtype in [
        DataType::Bool,
        DataType::Int8,
        DataType::Uint8,
        DataType::Int16,
        DataType::Uint16,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Int32,
        DataType::Uint32,
        DataType::Float32,
        DataType::Int64,
        DataType::Uint64,
        DataType::Float64,
    ] {
        let (shape, block) = if matches!(dtype, DataType::Float32 | DataType::Uint64) {
            ([2, 2, 4, 4], 2)
        } else {
            // 81 elements makes the final word partial for 8- and 16-bit values.
            ([1, 3, 3, 9], 3)
        };
        let [batches, channels, height, spatial_width] = shape;
        let area = block * block;
        let h = height / block;
        let w = spatial_width / block;
        let packed_shape = [batches, channels * area, h, w];
        let count = batches * channels * height * spatial_width;
        let width = dtype.byte_size();
        let data: Vec<u8> = (0..count)
            .flat_map(|i| {
                let word = match (dtype, i % 9) {
                    (DataType::Bool, _) => u64::from((i * i + i / 3) % 5 > 2),
                    (DataType::Float16, 0) => 0x7e61,
                    (DataType::BFloat16, 0) => 0x7fc5,
                    (DataType::Float32, 0) => 0x7fc00019,
                    (DataType::Float64, 0) => 0x7ff8000000000019,
                    (
                        DataType::Float16
                        | DataType::BFloat16
                        | DataType::Float32
                        | DataType::Float64,
                        1,
                    ) => 1u64 << (width * 8 - 1),
                    _ => (i as u64).wrapping_mul(0x62ade97f3237ab57),
                };
                word.to_le_bytes().into_iter().take(width)
            })
            .collect();
        let source = Tensor::from_raw(dtype, shape.to_vec(), &data)?;
        for mode in ["DCR", "CRD"] {
            let mut expected = Vec::with_capacity(data.len());
            for n in 0..batches {
                for i in 0..channels * area {
                    let (channel, offset) = if mode == "DCR" {
                        (i % channels, i / channels)
                    } else {
                        (i / area, i % area)
                    };
                    for y in 0..h {
                        for x in 0..w {
                            let src_y = y * block + offset / block;
                            let src_x = x * block + offset % block;
                            let at = (((n * channels + channel) * height + src_y) * spatial_width
                                + src_x)
                                * width;
                            expected.extend_from_slice(&data[at..at + width]);
                        }
                    }
                }
            }
            let packed = run("SpaceToDepth", mode, block as i64, &source, packed_shape)?;
            assert_eq!(packed.dtype, dtype);
            assert_eq!(packed.shape, packed_shape);
            assert_eq!(packed.as_bytes(), expected, "SpaceToDepth {dtype:?} {mode}");
            let unpacked = run("DepthToSpace", mode, block as i64, &packed, shape)?;
            assert_eq!(unpacked.dtype, dtype);
            assert_eq!(unpacked.shape, shape);
            assert_eq!(
                unpacked.as_bytes(),
                source.as_bytes(),
                "DepthToSpace {dtype:?} {mode}"
            );
        }
    }
    let empty = Tensor::from_raw(DataType::Uint16, vec![2, 3, 0, 2], &[])?;
    let packed = run("SpaceToDepth", "DCR", 2, &empty, [2, 12, 0, 1])?;
    assert_eq!(packed.shape, [2, 12, 0, 1]);
    assert!(packed.as_bytes().is_empty());
    let unpacked = run("DepthToSpace", "DCR", 2, &packed, [2, 3, 0, 2])?;
    assert_eq!(unpacked.shape, [2, 3, 0, 2]);
    assert!(unpacked.as_bytes().is_empty());
    println!("PASS: space/depth roundtrips exact bytes for movable dtypes in both orders");
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_range() -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    check_range(&build)?;
    check_float_range(build)
}

fn check_range(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (dtype, opset, cases) in [
        (
            DataType::Int32,
            11,
            [
                [-7, 12, 3],
                [9, -21, -5],
                [1, 1, 7],
                [0, 1024, 1],
                [0, 1025, 1],
                [i32::MAX as i64, i32::MIN as i64, i32::MIN as i64],
            ],
        ),
        (
            DataType::Int64,
            27,
            [
                [-4_294_967_298, 7_000_000_000, 4_294_967_295],
                [i64::MAX, i64::MIN, i64::MIN],
                [3, -9, 1],
                [-1023, 1, 1],
                [1024, -1, -1],
                [9_007_199_254_740_993, 9_007_199_254_741_019, 4],
            ],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let start = graph.create_named_value("start", dtype, vec![]);
        let limit = graph.create_named_value("limit", dtype, vec![]);
        let delta = graph.create_named_value("delta", dtype, vec![]);
        let count = graph.intern_symbol("count");
        let output = graph.create_named_value("output", dtype, vec![nxrt_ir::Dim::Symbolic(count)]);
        for id in [start, limit, delta] {
            graph.add_input(id);
        }
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Range",
            vec![Some(start), Some(limit), Some(delta)],
            vec![output],
        ));

        let mut session = build(graph)?;
        let scalar = |value: i64| -> anyhow::Result<Tensor> {
            Ok(Tensor::from_raw(
                dtype,
                vec![],
                &value.to_le_bytes()[..dtype.byte_size()],
            )?)
        };
        for [start, limit, delta] in cases {
            let a = scalar(start)?;
            let b = scalar(limit)?;
            let c = scalar(delta)?;
            let count =
                nxrt_ir::range::integer_len(start, limit, delta).map_err(anyhow::Error::msg)?;
            let expected: Vec<_> = (0..count)
                .flat_map(|i| {
                    ((start as i128 + i as i128 * delta as i128) as i64)
                        .to_le_bytes()
                        .into_iter()
                        .take(dtype.byte_size())
                })
                .collect();
            let actual = session.run(&[("start", &a), ("limit", &b), ("delta", &c)])?;
            anyhow::ensure!(
                actual[0].shape == [count] && actual[0].as_bytes() == expected,
                "strict {dtype:?} Range {start}:{limit}:{delta} changed the shape or bits"
            );
        }
        let start = scalar(0)?;
        let limit = scalar(3)?;
        let delta = scalar(0)?;
        let error = session
            .run(&[("start", &start), ("limit", &limit), ("delta", &delta)])
            .unwrap_err();
        anyhow::ensure!(
            error.to_string().contains("delta must not be zero"),
            "unexpected Range error: {error}"
        );
        println!(
            "PASS: strict {dtype:?} Range-{opset} with changing lengths, empty and descending ranges"
        );
    }
    Ok(())
}

fn check_float_range(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let start = graph.create_named_value("start", DataType::Float32, vec![]);
    let limit = graph.create_named_value("limit", DataType::Float32, vec![]);
    let delta = graph.create_named_value("delta", DataType::Float32, vec![]);
    let count = graph.intern_symbol("count");
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        vec![nxrt_ir::Dim::Symbolic(count)],
    );
    for input in [start, limit, delta] {
        graph.add_input(input);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Range",
        vec![Some(start), Some(limit), Some(delta)],
        vec![output],
    ));
    let mut reference = InferenceSession::from_graph(graph.clone())?;
    let mut session = build(graph)?;
    for ([start, limit, step], count) in [
        ([0.0f32, 1.0, 0.04], 25),
        ([1.0, 2.0, 0.04], 25),
        ([10.0, 2.0, -2.5], 4),
        ([1.0, 1.0, 0.5], 0),
        ([-(3.0 * 0.3), 0.8, 0.3], 6),
    ] {
        let start_tensor = Tensor::from_f32(&[], &[start])?;
        let limit_tensor = Tensor::from_f32(&[], &[limit])?;
        let delta_tensor = Tensor::from_f32(&[], &[step])?;
        let inputs = [
            ("start", &start_tensor),
            ("limit", &limit_tensor),
            ("delta", &delta_tensor),
        ];
        let expected = reference.run(&inputs)?;
        let actual = session.run(&inputs)?;
        anyhow::ensure!(
            actual[0].shape == [count] && actual[0].as_bytes() == expected[0].as_bytes(),
            "strict FP32 Range {start}:{limit}:{step} expected {:?}, got {:?}",
            expected[0].to_vec_f32(),
            actual[0].to_vec_f32()
        );
    }
    let start = Tensor::from_f32(&[], &[0.0])?;
    let limit = Tensor::from_f32(&[], &[1.0])?;
    let delta = Tensor::from_f32(&[], &[-0.0])?;
    let error = session
        .run(&[("start", &start), ("limit", &limit), ("delta", &delta)])
        .unwrap_err();
    anyhow::ensure!(
        error.to_string().contains("delta must not be zero"),
        "unexpected FP32 Range error: {error}"
    );
    println!("PASS: strict FP32 Range with CPU-exact extent, product rounding and output bits");
    Ok(())
}

fn check_stft(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (batch, components, onesided, windowed, explicit) in [
        (2, 1, true, false, false),
        (2, 1, true, true, false),
        (2, 2, false, true, true),
        (2, 2, false, false, true),
        (0, 1, true, true, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let signal_shape = [batch, 11, components];
        let x = graph.create_named_value("x", DataType::Float32, static_shape(signal_shape));
        let step = graph.create_named_value("step", DataType::Int64, vec![]);
        graph.add_input(x);
        graph.add_input(step);
        let mut ports = vec![Some(x), Some(step)];
        if windowed || explicit {
            let window = windowed.then(|| {
                let extent = Dim::Symbolic(graph.intern_symbol("window_size"));
                let window = graph.create_named_value("window", DataType::Float32, vec![extent]);
                graph.add_input(window);
                window
            });
            ports.push(window);
        }
        if explicit {
            let length = graph.create_named_value("length", DataType::Int32, vec![]);
            graph.add_input(length);
            ports.push(Some(length));
        }
        let frame_count = Dim::Symbolic(graph.intern_symbol("stft_frames"));
        let frequency_bins = Dim::Symbolic(graph.intern_symbol("stft_bins"));
        let y = graph.create_named_value(
            "y",
            DataType::Float32,
            vec![
                Dim::Static(batch),
                frame_count,
                frequency_bins,
                Dim::Static(2),
            ],
        );
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "STFT", ports, vec![y]);
        node.attributes
            .insert("onesided".into(), Attribute::Int(i64::from(onesided)));
        graph.insert_node(node);

        let mut cpu = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph.clone())?;
        let data: Vec<_> = (0..signal_shape.iter().product::<usize>())
            .map(|i| ((i * 7 % 31) as f32 - 15.0) * 0.125)
            .collect();
        let x = Tensor::from_f32(&signal_shape, &data)?;
        for (step, length) in [(2i64, 4i32), (3, 5), (1, 1), (4, 11), (2, 4)] {
            let step_tensor = Tensor::from_i64(&[], &[step])?;
            let length_tensor = Tensor::from_raw(DataType::Int32, vec![], &length.to_le_bytes())?;
            let window: Vec<_> = (0..length)
                .map(|index| 0.25 + 0.125 * index as f32)
                .collect();
            let window_tensor = Tensor::from_f32(&[length as usize], &window)?;
            let mut feeds = vec![("x", &x), ("step", &step_tensor)];
            if windowed {
                feeds.push(("window", &window_tensor));
            }
            if explicit {
                feeds.push(("length", &length_tensor));
            }
            let expected = cpu.run(&feeds)?;
            let actual = session.run(&feeds)?;
            let length = if windowed || explicit {
                length as usize
            } else {
                11
            };
            let bins = if onesided { length / 2 + 1 } else { length };
            assert_eq!(
                actual[0].shape,
                [batch, (11 - length) / step as usize + 1, bins, 2]
            );
            assert_eq!(actual[0].shape, expected[0].shape);
            for (actual, expected) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
            {
                assert!(
                    (actual - expected).abs() <= 3e-5 * expected.abs().max(1.0),
                    "STFT step={step} length={length} components={components}: {actual} != {expected}"
                );
            }
        }
        if windowed && explicit && batch != 0 {
            let step = Tensor::from_i64(&[], &[1])?;
            let length = Tensor::from_raw(DataType::Int32, vec![], &5i32.to_le_bytes())?;
            let window = Tensor::from_f32(&[4], &[1.; 4])?;
            let error = build(graph)?
                .run(&[
                    ("x", &x),
                    ("step", &step),
                    ("window", &window),
                    ("length", &length),
                ])
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("must equal frame_length"),
                "{error:#}"
            );
        }
    }
    println!(
        "PASS: strict STFT runtime frames and window, real and complex modes, omitted controls and empty batches"
    );
    Ok(())
}

fn check_dft(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (opset, inverse, onesided, shape, runs) in [
        (17, false, false, [2, 4, 3, 1], &[(1, 4), (1, 5)][..]),
        (
            20,
            false,
            false,
            [2, 4, 3, 2],
            &[(1, 8), (-2, 7), (1, 1), (1, 8)][..],
        ),
        (
            20,
            true,
            false,
            [2, 4, 3, 2],
            &[(1, 4), (-2, 5), (1, 257)][..],
        ),
        (
            20,
            false,
            true,
            [2, 4, 3, 1],
            &[(1, 8), (-2, 5), (1, 64)][..],
        ),
        (
            20,
            true,
            true,
            [2, 4, 3, 2],
            &[(1, 6), (1, 7), (-2, 4), (1, 8)][..],
        ),
        (20, false, false, [2, 0, 3, 1], &[(1, 3)][..]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let length = graph.create_named_value("length", DataType::Int32, vec![]);
        for input in [x, length] {
            graph.add_input(input);
        }
        let mut ports = vec![Some(x), Some(length)];
        if opset >= 20 {
            let axis = graph.create_named_value("axis", DataType::Int64, vec![]);
            graph.add_input(axis);
            ports.push(Some(axis));
        }
        let mut dims: Vec<_> = (0..3)
            .map(|axis| Dim::Symbolic(graph.intern_symbol(&format!("dft_output_{axis}"))))
            .collect();
        dims.push(Dim::Static(if inverse && onesided { 1 } else { 2 }));
        let output = graph.create_named_value("output", DataType::Float32, dims);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "DFT", ports, vec![output]);
        node.attributes
            .insert("inverse".into(), Attribute::Int(i64::from(inverse)));
        node.attributes
            .insert("onesided".into(), Attribute::Int(i64::from(onesided)));
        if opset < 20 {
            node.attributes.insert("axis".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        let mut cpu = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph)?;
        let data: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|index| ((index * 11 % 37) as f32 - 18.0) * 0.125)
            .collect();
        let x = Tensor::from_f32(&shape, &data)?;
        for &(axis, length) in runs {
            let length: i32 = length;
            let axis_tensor = Tensor::from_i64(&[], &[axis])?;
            let length_tensor = Tensor::from_raw(DataType::Int32, vec![], &length.to_le_bytes())?;
            let mut feeds = vec![("x", &x), ("length", &length_tensor)];
            if opset >= 20 {
                feeds.push(("axis", &axis_tensor));
            }
            let expected = cpu.run(&feeds)?;
            let actual = session.run(&feeds)?;
            assert_eq!(actual[0].shape, expected[0].shape);
            for (index, (actual, expected)) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
                .enumerate()
            {
                assert!(
                    (actual - expected).abs() <= 4e-5 * expected.abs().max(1.0),
                    "DFT opset {opset}, inverse={inverse} onesided={onesided}, axis={axis} length={length}, element {index}: {actual} != {expected}"
                );
            }
        }
    }
    println!(
        "PASS: strict DFT radix-2 and Bluestein, real/complex and inverse modes, runtime axis and length"
    );
    Ok(())
}

fn det_graph(shape: &[usize], dtype: DataType) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 22);
    let input = graph.create_named_value("matrix", dtype, static_shape(shape.iter().copied()));
    let output = graph.create_named_value(
        "determinant",
        dtype,
        static_shape(shape[..shape.len() - 2].iter().copied()),
    );
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(NodeId(0), "Det", vec![Some(input)], vec![output]));

    graph
}

fn check_gated_recurrence(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    // ORT 1.32.0 CPU goldens for seq=3, batch=2, input=2, hidden=1,
    // bidirectional, clip=.28 and sequence lengths [0,2]. Both directions
    // start from nonzero initial states and skip different padded positions.
    let cases = [
        (
            "GRU",
            "linear_before_reset",
            0,
            [0.104_65, -0.025_810_722, -0.003_001_449, -0.129_410_46],
            [0.0, 0.0],
        ),
        (
            "GRU",
            "linear_before_reset",
            1,
            [0.104_65, -0.148_645_39, -0.033_005_033, -0.205_207_21],
            [0.0, 0.0],
        ),
        (
            "LSTM",
            "input_forget",
            0,
            [-0.026_223_036, -0.029_492_606, 0.070_807_13, -0.069_548_46],
            [0.126_420_3, -0.051_829_007],
        ),
        (
            "LSTM",
            "input_forget",
            1,
            [-0.037_205_04, -0.046_828_8, 0.064_125_65, -0.084_711_98],
            [0.114_233_54, -0.082_407_29],
        ),
    ];
    for (
        operation,
        mode_attr,
        mode,
        [first, reverse_last, last, reverse_first],
        [cell_forward, cell_reverse],
    ) in cases
    {
        for (opset, batch_first) in [(7, false), (22, false), (22, true)] {
            let lstm = operation == "LSTM";
            let gates = if lstm { 4 } else { 3 };
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), opset);
            let x = if batch_first {
                vec![2, 3, 2]
            } else {
                vec![3, 2, 2]
            };
            let specifications = [
                ("X", x),
                ("W", vec![2, gates, 2]),
                ("R", vec![2, gates, 1]),
                ("B", vec![2, gates * 2]),
                ("sequence_lens", vec![2]),
                ("initial_h", vec![2, 2, 1]),
                ("initial_c", vec![2, 2, 1]),
                ("P", vec![2, 3]),
            ];
            let mut feeds = Vec::new();
            let mut ids = Vec::new();
            for (slot, (name, shape)) in specifications
                .into_iter()
                .take(if lstm { 8 } else { 6 })
                .enumerate()
            {
                let dtype = if slot == 4 {
                    DataType::Int32
                } else {
                    DataType::Float32
                };
                let id = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
                graph.add_input(id);
                ids.push(Some(id));
                let tensor = if slot == 4 {
                    Tensor::from_raw(
                        dtype,
                        shape,
                        &[0i32.to_le_bytes(), 2i32.to_le_bytes()].concat(),
                    )?
                } else {
                    let cells: usize = shape.iter().product();
                    let original: Vec<_> = (0..cells)
                        .map(|index| (((index * 7 + (slot + 1) * 3) % 13) as f32 - 6.0) * 0.065)
                        .collect();
                    let data: Vec<_> = if batch_first && slot == 0 {
                        [0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]
                            .map(|index| original[index])
                            .to_vec()
                    } else if batch_first && matches!(slot, 5 | 6) {
                        [0, 2, 1, 3].map(|index| original[index]).to_vec()
                    } else {
                        original
                    };
                    Tensor::from_f32(&shape, &data)?
                };
                feeds.push((name, tensor));
            }
            let y_shape = if batch_first {
                vec![2, 3, 2, 1]
            } else {
                vec![3, 2, 2, 1]
            };
            let y = graph.create_named_value("Y", DataType::Float32, static_shape(y_shape));
            let yh = graph.create_named_value("Y_h", DataType::Float32, static_shape([2, 2, 1]));
            let mut outputs = vec![y, yh];
            if lstm {
                outputs.push(graph.create_named_value(
                    "Y_c",
                    DataType::Float32,
                    static_shape([2, 2, 1]),
                ));
            }
            for &output in &outputs {
                graph.add_output(output);
            }
            let mut node = Node::new(NodeId(0), operation, ids, outputs);
            if opset >= 14 {
                node.attributes
                    .insert("layout".into(), Attribute::Int(i64::from(batch_first)));
            }
            node.attributes.insert(
                "direction".into(),
                Attribute::String(b"bidirectional".to_vec()),
            );
            node.attributes
                .insert("hidden_size".into(), Attribute::Int(1));
            node.attributes
                .insert("clip".into(), Attribute::Float(0.28));
            let mode = if opset == 7 && mode != 0 { 2 } else { mode };
            node.attributes
                .insert(mode_attr.into(), Attribute::Int(mode));
            graph.insert_node(node);
            let mut session = build(graph)?;
            let feeds: Vec<_> = feeds.iter().map(|(name, tensor)| (*name, tensor)).collect();
            let actual = session.run(&feeds)?;
            let expected_y = if batch_first {
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    first,
                    reverse_last,
                    last,
                    reverse_first,
                    0.0,
                    0.0,
                ]
            } else {
                [
                    0.0,
                    first,
                    0.0,
                    reverse_last,
                    0.0,
                    last,
                    0.0,
                    reverse_first,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            };
            let expected_state = |forward, reverse| {
                if batch_first {
                    [0.0, 0.0, forward, reverse]
                } else {
                    [0.0, forward, 0.0, reverse]
                }
            };
            let yh = expected_state(last, reverse_last);
            let yc = expected_state(cell_forward, cell_reverse);
            let expected = [&expected_y[..], &yh[..], &yc[..]];
            assert_eq!(actual.len(), if lstm { 3 } else { 2 });
            for (slot, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                let values = actual.to_vec_f32();
                assert_eq!(values.len(), expected.len(), "{operation} output {slot}");
                for (index, (value, expected)) in values.iter().zip(expected).enumerate() {
                    assert!(
                        (value - expected).abs() <= 5e-6,
                        "{operation} {mode_attr}={mode} batch_first={batch_first} output {slot}[{index}]: {value} != {expected}"
                    );
                }
            }
        }
    }
    println!(
        "PASS: strict GRU and LSTM directions, layouts, masks, clipping, biases, initial states and gate modes"
    );
    Ok(())
}

fn check_gpu_sampling(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let graph_for = |op: &str, dtype: DataType, samples: Option<i64>| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 22);
        let rows = Dim::Symbolic(graph.intern_symbol("rows"));
        let output_shape = [rows, Dim::Static(samples.unwrap_or(4).max(0) as usize)];
        let input =
            graph.create_named_value("distribution", DataType::Float32, vec![rows, 4.into()]);
        let output = graph.create_named_value("draws", dtype, output_shape.into());
        let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
        node.attributes
            .insert("seed".into(), Attribute::Float(-0.375));
        node.attributes
            .insert("dtype".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        if let Some(samples) = samples {
            node.attributes
                .insert("sample_size".into(), Attribute::Int(samples));
        }
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(node);
        graph
    };

    let graph = graph_for("Bernoulli", DataType::Float32, None);
    let mut session = build(graph.clone())?;
    let mut fresh = build(graph)?;
    let probabilities = [0., 0.25, 0.75, 1.]
        .into_iter()
        .cycle()
        .take(256)
        .collect::<Vec<_>>();
    let tensor = Tensor::from_f32(&[64, 4], &probabilities)?;
    let draws = session.run(&[("distribution", &tensor)])?[0].to_vec_f32();
    assert_eq!(
        draws,
        fresh.run(&[("distribution", &tensor)])?[0].to_vec_f32()
    );
    for row in draws.chunks_exact(4) {
        assert_eq!((row[0], row[3]), (0., 1.));
        assert!(row[1..3].iter().all(|&value| value == 0. || value == 1.));
    }
    let invalid = Tensor::from_f32(&[1, 4], &[0., 0.5, f32::NAN, 1.])?;
    let error = build(graph_for("Bernoulli", DataType::Float32, None))?
        .run(&[("distribution", &invalid)])
        .expect_err("NaN probability");
    assert!(
        error.to_string().contains("probability at flat index 2"),
        "{error}"
    );
    let next_shape = Tensor::from_f32(&[63, 4], &probabilities[..252])?;
    let next = session.run(&[("distribution", &next_shape)])?;
    assert_eq!(next[0].shape, [63, 4]);
    assert_ne!(draws[..252], next[0].to_vec_f32());
    assert_eq!(
        next[0].to_vec_f32(),
        fresh.run(&[("distribution", &next_shape)])?[0].to_vec_f32()
    );
    assert!(
        session
            .visit_initial_node_execution_states(|_, _| Ok(()))
            .is_err()
    );
    println!("PASS: strict FP32 Bernoulli seed, stream, dynamic shapes, and probability limits");

    let scores = Tensor::from_f32(
        &[3, 4],
        &[
            10000.,
            f32::NEG_INFINITY,
            -10000.,
            -10000.,
            f32::NEG_INFINITY,
            10000.,
            10000.125,
            f32::NEG_INFINITY,
            -10000.,
            -10000.,
            -10000.,
            -10000.,
        ],
    )?;
    let mut first_dtype = Vec::new();
    for dtype in [DataType::Int32, DataType::Int64] {
        let graph = graph_for("Multinomial", dtype, Some(71));
        let mut session = build(graph.clone())?;
        let mut fresh = build(graph)?;
        let read = |tensor: &Tensor| match dtype {
            DataType::Int32 => tensor
                .as_bytes()
                .chunks_exact(4)
                .map(|word| i64::from(i32::from_le_bytes(word.try_into().unwrap())))
                .collect::<Vec<_>>(),
            _ => tensor.to_vec_i64(),
        };
        let result = session.run(&[("distribution", &scores)])?;
        assert_eq!(result[0].shape, [3, 71]);
        assert_eq!(result[0].dtype, dtype);
        let draws = read(&result[0]);
        assert_eq!(draws, read(&fresh.run(&[("distribution", &scores)])?[0]));
        assert!(draws[..71].iter().all(|&value| value == 0));
        assert!(draws[71..142].iter().all(|&value| value == 1 || value == 2));
        assert!((0..4).all(|value| draws[142..].contains(&value)));
        if first_dtype.is_empty() {
            first_dtype = draws.clone();
        } else {
            assert_eq!(first_dtype, draws, "INT64 packing must preserve class IDs");
        }
        let invalid = Tensor::from_f32(&[1, 4], &[f32::NEG_INFINITY; 4])?;
        let error = build(graph_for("Multinomial", dtype, Some(71)))?
            .run(&[("distribution", &invalid)])
            .expect_err("empty support");
        assert!(error.to_string().contains("no finite value"), "{error}");
        let next = read(&session.run(&[("distribution", &scores)])?[0]);
        assert_ne!(draws, next);
        assert_eq!(next, read(&fresh.run(&[("distribution", &scores)])?[0]));
        println!("PASS: strict FP32 Multinomial {dtype:?} seeded sampling and stable logits");
    }
    assert!(build(graph_for("Multinomial", DataType::Int32, Some(-1))).is_err());
    assert!(build(graph_for("Multinomial", DataType::Float32, Some(1))).is_err());
    Ok(())
}

fn check_random_generation(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let make_graph = |op: &str, seed: f32, invalid: bool| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 22);
        let shape = if op.ends_with("Like") {
            vec![Dim::Symbolic(graph.intern_symbol("rows")), Dim::Static(3)]
        } else {
            static_shape([5, 3])
        };
        let input = if op.ends_with("Like") {
            let value = graph.create_named_value("template", DataType::Float32, shape.clone());
            graph.add_input(value);
            Some(value)
        } else {
            None
        };
        // Two equally seeded nodes must each begin at the start of their own
        // stream, while a fresh Session must reproducibly do the same.
        for (index, name) in ["first", "second"].into_iter().enumerate() {
            let output = graph.create_named_value(name, DataType::Float32, shape.clone());
            let mut node = Node::new(
                NodeId(index as u32),
                op,
                input.map(Some).into_iter().collect(),
                vec![output],
            );
            node.attributes
                .insert("seed".into(), Attribute::Float(seed));
            if input.is_none() {
                node.attributes
                    .insert("shape".into(), Attribute::Ints(vec![5, 3]));
            }
            if op.starts_with("RandomNormal") {
                node.attributes
                    .insert("mean".into(), Attribute::Float(-1.25));
                node.attributes.insert(
                    "scale".into(),
                    Attribute::Float(if invalid { -2.5 } else { 2.5 }),
                );
            } else {
                node.attributes
                    .insert("low".into(), Attribute::Float(-1.25));
                node.attributes.insert(
                    "high".into(),
                    Attribute::Float(if invalid { -2.5 } else { 2.5 }),
                );
            }
            graph.insert_node(node);
            graph.add_output(output);
        }
        graph
    };

    for op in [
        "RandomUniform",
        "RandomUniformLike",
        "RandomNormal",
        "RandomNormalLike",
    ] {
        let graph = make_graph(op, -0.375, false);
        let mut drift = build(graph.clone())?;
        let mut fresh = build(graph.clone())?;
        let mut reference = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(Arc::new(CpuExecutionProvider::new()?))
            .build()?;
        let mut first_samples = Vec::new();
        for (step, rows) in [5, 0, 7, 5].into_iter().enumerate() {
            let template = Tensor::from_f32(&[rows, 3], &vec![f32::NAN; rows * 3])?;
            let feeds = op.ends_with("Like").then_some(("template", &template));
            let actual = drift.run(feeds.as_slice())?;
            let expected = reference.run(feeds.as_slice())?;
            let out_shape = [if feeds.is_some() { rows } else { 5 }, 3];
            assert_eq!(actual[0].shape, out_shape, "{op} changed output shape");
            let samples = actual[0].to_vec_f32();
            assert_eq!(
                samples,
                actual[1].to_vec_f32(),
                "{op} node streams interfered"
            );
            assert!(
                samples
                    .iter()
                    .zip(expected[0].to_vec_f32())
                    .all(|(gpu, cpu)| {
                        gpu.is_finite()
                            && (gpu - cpu).abs() < 0.0002
                            && (op.starts_with("RandomNormal") || (-1.25..2.5).contains(gpu))
                    }),
                "{op} produced unexpected samples at step {step}: {samples:?}"
            );
            if step == 0 {
                assert_eq!(
                    samples,
                    fresh.run(feeds.as_slice())?[0].to_vec_f32(),
                    "{op} seed"
                );
                first_samples = samples;
            } else {
                assert_ne!(samples, first_samples, "{op} reset its stream between runs");
            }
        }
        assert!(
            drift
                .visit_initial_node_execution_states(|_, _| Ok(()))
                .is_err(),
            "{op} must not advertise portable statelessness for its hidden stream"
        );
        assert!(
            build(make_graph(op, -0.375, true)).is_err(),
            "{op} admitted invalid attributes"
        );
        println!("PASS: strict FP32 {op} seeded GPU stream, shape changes and validation");
    }
    Ok(())
}

fn check_einsum(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (equation, input_shapes, output_shape) in [
        ("ik,kj->ji", vec![vec![3, 5], vec![5, 7]], vec![7, 3]),
        ("bii,bi->b", vec![vec![2, 3, 3], vec![2, 3]], vec![2]),
        (
            "...ij,...jk->...ik",
            vec![vec![2, 3, 5], vec![1, 5, 7]],
            vec![2, 3, 7],
        ),
        ("...i,...i->i", vec![vec![5, 3], vec![1, 3]], vec![3]),
        (
            "ij,jk,kl->il",
            vec![vec![2, 3], vec![3, 4], vec![4, 5]],
            vec![2, 5],
        ),
        ("ii->i", vec![vec![3, 3]], vec![3]),
        ("ii->", vec![vec![3, 3]], vec![]),
        ("i,i,i->", vec![vec![9]; 3], vec![]),
        (
            "ij,ij,i,j,ij->ji",
            vec![vec![3, 5], vec![3, 5], vec![3], vec![5], vec![3, 5]],
            vec![5, 3],
        ),
        ("ji", vec![vec![3, 5]], vec![5, 3]),
        (",ij->ij", vec![vec![], vec![2, 3]], vec![2, 3]),
        (",->", vec![vec![], vec![]], vec![]),
        ("ik,kj->ij", vec![vec![3, 0], vec![0, 7]], vec![3, 7]),
        ("ik,kj->ij", vec![vec![0, 5], vec![5, 7]], vec![0, 7]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 22);
        let mut names = Vec::new();
        let mut tensors = Vec::new();
        let mut input_ids = Vec::new();
        for (operand, shape) in input_shapes.iter().enumerate() {
            let name = format!("operand_{operand}");
            let input = graph.create_named_value(
                &name,
                DataType::Float32,
                static_shape(shape.iter().copied()),
            );
            graph.add_input(input);
            input_ids.push(Some(input));
            names.push(name);
            let elements: usize = shape.iter().product();
            let data: Vec<_> = (0..elements)
                .map(|i| ((i * 7 + operand * 3) as i32 % 17 - 8) as f32 * 0.25)
                .collect();
            tensors.push(Tensor::from_f32(shape, &data)?);
        }
        let output =
            graph.create_named_value("result", DataType::Float32, static_shape(output_shape));
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "Einsum", input_ids, vec![output]);
        node.attributes.insert(
            "equation".into(),
            Attribute::String(equation.as_bytes().to_vec()),
        );
        graph.insert_node(node);

        let mut cpu = InferenceSession::from_graph(graph.clone())?;
        let mut drift = build(graph)?;
        let feeds: Vec<_> = names.iter().map(String::as_str).zip(&tensors).collect();
        let expected = cpu.run(&feeds)?;
        let actual = drift.run(&feeds)?;
        assert_eq!(actual[0].shape, expected[0].shape, "Einsum {equation}");
        for (actual, expected) in actual[0]
            .to_vec_f32()
            .into_iter()
            .zip(expected[0].to_vec_f32())
        {
            assert!(
                (actual - expected).abs() <= 5e-6 * expected.abs().max(1.0),
                "Einsum {equation} {input_shapes:?}: got {actual}, expected {expected}"
            );
        }
        if equation == "ii->i" {
            let expected_bits = [0x8000_0000, 0x7fc0_0123, 0x0000_0001];
            let mut data = [0.0; 9];
            for (index, bits) in expected_bits.into_iter().enumerate() {
                data[index * 4] = f32::from_bits(bits);
            }
            let input = Tensor::from_f32(&[3, 3], &data)?;
            let output = drift.run(&[(names[0].as_str(), &input)])?;
            let actual_bits = output[0]
                .to_vec_f32()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>();
            assert_eq!(
                actual_bits, expected_bits,
                "Einsum diagonal must preserve FP32 bits"
            );
        }
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 22);
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    let inner = Dim::Symbolic(graph.intern_symbol("inner"));
    let columns = Dim::Symbolic(graph.intern_symbol("columns"));
    let left = graph.create_named_value("left", DataType::Float32, vec![rows, inner]);
    let right = graph.create_named_value("right", DataType::Float32, vec![inner, columns]);
    let output = graph.create_named_value("result", DataType::Float32, vec![columns, rows]);
    graph.add_input(left);
    graph.add_input(right);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "Einsum",
        vec![Some(left), Some(right)],
        vec![output],
    );
    node.attributes
        .insert("equation".into(), Attribute::String(b"ik,kj->ji".to_vec()));
    graph.insert_node(node);
    let mut session = build(graph)?;
    for (rows, inner, columns) in [(2, 3, 5), (3, 4, 2), (2, 0, 3), (2, 3, 5)] {
        let left = Tensor::from_f32(&[rows, inner], &vec![2.0; rows * inner])?;
        let right = Tensor::from_f32(&[inner, columns], &vec![3.0; inner * columns])?;
        let actual = session.run(&[("left", &left), ("right", &right)])?;
        assert_eq!(actual[0].shape, [columns, rows]);
        assert_eq!(
            actual[0].to_vec_f32(),
            vec![6.0 * inner as f32; rows * columns]
        );
    }
    println!(
        "PASS: strict FP32 Einsum GEMM, ellipsis, diagonal, scalar, multi-operand and changing extents"
    );
    Ok(())
}

fn check_det(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (shape, data) in [
        (
            vec![1, 3, 3, 3],
            vec![
                0.0,
                2.0,
                4.0,
                3.0,
                1.0,
                0.0,
                1.0,
                0.0,
                2.0,
                1.0,
                2.0,
                3.0,
                1.0,
                2.0,
                3.0,
                1.0,
                0.0,
                1.0,
                0.0,
                1.0,
                2.0,
                0.0,
                1.0,
                f32::NAN,
                0.0,
                4.0,
                3.0,
            ],
        ),
        (
            vec![4, 4],
            vec![
                1e20, 0.0, 0.0, 0.0, 0.0, 1e20, 0.0, 0.0, 0.0, 0.0, 1e-20, 0.0, 0.0, 0.0, 0.0,
                1e-20,
            ],
        ),
        (
            vec![2, 2, 2],
            vec![f32::INFINITY, 0.0, 0.0, 2.0, f32::INFINITY, 0.0, 0.0, 0.0],
        ),
        (
            vec![2, 2, 2],
            vec![
                f32::MIN_POSITIVE,
                0.0,
                0.0,
                0.5,
                f32::from_bits(1),
                0.0,
                0.0,
                2.0,
            ],
        ),
        (vec![2, 1, 1], vec![-0.0, f32::from_bits(0x7fc0_1234)]),
        (vec![2, 0, 0], vec![]),
        (vec![0, 3, 3], vec![]),
    ] {
        let graph = det_graph(&shape, DataType::Float32);
        let mut cpu = InferenceSession::from_graph(graph.clone())?;
        let mut drift = build(graph)?;
        let tensor = Tensor::from_f32(&shape, &data)?;
        let expected = cpu.run(&[("matrix", &tensor)])?;
        let actual = drift.run(&[("matrix", &tensor)])?;
        assert_eq!(actual[0].shape, expected[0].shape);
        for (actual, expected) in actual[0]
            .to_vec_f32()
            .into_iter()
            .zip(expected[0].to_vec_f32())
        {
            if *shape.last().unwrap() == 1
                || !expected.is_finite() && !expected.is_nan()
                || expected.abs() < f32::MIN_POSITIVE
            {
                assert_eq!(actual.to_bits(), expected.to_bits(), "Det {shape:?}");
            } else if expected.is_nan() {
                assert!(actual.is_nan(), "Det {shape:?}: got {actual}, expected NaN");
            } else {
                assert!(
                    (actual - expected).abs() <= 3e-6 * expected.abs().max(1.0),
                    "Det {shape:?}: got {actual}, expected {expected}"
                );
            }
        }
    }
    println!(
        "PASS: strict Det batched pivots, singular and non-finite inputs, scaled products and empty matrices"
    );
    Ok(())
}

fn check_det_fp16(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let diagonal_cases: [(u16, u16, u16); 11] = [
        (0x0001, 0x3800, 0x0000), // half the smallest subnormal rounds to +0
        (0x0003, 0x3800, 0x0002), // tie rounds up to the even subnormal
        (0x0400, 0x3800, 0x0200), // normal input yields a subnormal
        (0x07ff, 0x3800, 0x0400), // tie at the normal/subnormal boundary
        (0x8001, 0x3800, 0x8000), // signed underflow
        (0x3e00, 0x3c01, 0x3e02), // normal tie rounds up
        (0x3e00, 0x3c03, 0x3e04), // normal tie rounds down
        (0x7bff, 0x4000, 0x7c00), // overflow
        (0xfc00, 0x3c00, 0xfc00), // negative infinity
        (0x7c00, 0x0000, 0x7e00), // infinity and a zero pivot
        (0x7e10, 0x3c00, 0x7e00), // NaN payload is immaterial after arithmetic
    ];
    let diagonal: Vec<_> = diagonal_cases
        .iter()
        .flat_map(|&(left, right, _)| [left, 0, 0, right])
        .collect();
    let results: Vec<_> = diagonal_cases
        .iter()
        .map(|&(_, _, result)| result)
        .collect();
    for (shape, input, results) in [
        (
            vec![3, 3, 3],
            vec![
                0, 0x4000, 0, 0x4200, 0, 0, 0, 0, 0x3c00, 0x3c00, 0, 0, 0x3c00, 0, 0, 0, 0, 0x3c00,
                0x3c00, 0, 0, 0, 0x4000, 0, 0, 0, 0x4200,
            ],
            vec![0xc600, 0, 0x4600],
        ),
        (vec![11, 2, 2], diagonal, results),
        (
            vec![3, 1, 1],
            vec![0x8000, 0x7e23, 0x0001],
            vec![0x8000, 0x7e23, 0x0001],
        ),
        (vec![3, 0, 0], vec![], vec![0x3c00; 3]),
        (vec![0, 3, 3], vec![], vec![]),
    ] {
        let encode = |data: Vec<u16>| {
            data.into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let graph = det_graph(&shape, DataType::Float16);
        let mut session = build(graph)?;
        let matrix = Tensor::from_raw(DataType::Float16, shape.clone(), &encode(input))?;
        let output = session.run(&[("matrix", &matrix)])?;
        assert_eq!(output[0].shape, shape[..shape.len() - 2]);
        assert_eq!(output[0].dtype, DataType::Float16);
        assert_eq!(output[0].as_bytes(), encode(results), "FP16 Det {shape:?}");
    }
    println!("PASS: strict FP16 Det packed tails, GPU pivoting, IEEE rounding and empty shapes");
    Ok(())
}

fn check_rnn(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    #[derive(Clone, Copy)]
    struct Case {
        label: &'static str,
        direction: &'static str,
        names: &'static [&'static str],
        alpha: &'static [f32],
        beta: &'static [f32],
        batch_first: bool,
        clip: Option<f32>,
        // Optional inputs are B, sequence_lens, then initial_h.
        optional: [bool; 3],
        requested: [bool; 2],
        dimensions: [usize; 4],
        data: Option<[&'static [f32]; 6]>,
        tolerance_floor: f32,
    }

    let bidirectional = Case {
        label: "bidirectional",
        direction: "bidirectional",
        names: &["Tanh", "Sigmoid"],
        alpha: &[],
        beta: &[],
        batch_first: false,
        clip: None,
        optional: [true, true, true],
        requested: [true, true],
        dimensions: [5, 3, 3, 5],
        data: None,
        tolerance_floor: 1.0,
    };
    let cases = [
        bidirectional,
        Case {
            label: "batch-first with clip and mixed coefficient consumption",
            names: &["Relu", "Affine"],
            alpha: &[0.75],
            beta: &[-0.125],
            batch_first: true,
            clip: Some(0.45),
            ..bidirectional
        },
        Case {
            label: "leaky and thresholded ReLU",
            names: &["LeakyRelu", "ThresholdedRelu"],
            alpha: &[0.375, 0.125],
            ..bidirectional
        },
        Case {
            label: "scaled Tanh and hard sigmoid with omitted initial state",
            names: &["ScaledTanh", "HardSigmoid"],
            alpha: &[1.25, 0.625],
            beta: &[0.875, 0.375],
            batch_first: true,
            optional: [true, true, false],
            ..bidirectional
        },
        Case {
            label: "ELU and Softsign with omitted bias and output Y",
            names: &["Elu", "Softsign"],
            alpha: &[0.75],
            batch_first: true,
            optional: [false, true, true],
            requested: [false, true],
            ..bidirectional
        },
        Case {
            label: "reverse Softplus with omitted Y_h",
            direction: "reverse",
            names: &["Softplus"],
            optional: [false, true, false],
            requested: [true, false],
            ..bidirectional
        },
        Case {
            label: "forward default attributes and omitted inputs",
            direction: "forward",
            names: &[],
            optional: [false, false, false],
            ..bidirectional
        },
        Case {
            label: "initial state behind empty input slots",
            direction: "reverse",
            names: &[],
            optional: [false, false, true],
            requested: [false, true],
            ..bidirectional
        },
        Case {
            label: "bias follows cancellation of the two projections",
            direction: "forward",
            names: &["Relu"],
            optional: [true, false, true],
            dimensions: [1, 1, 1, 1],
            data: Some([&[1.0], &[1e20], &[-1e20], &[1.0, 0.0], &[], &[1.0]]),
            ..bidirectional
        },
        Case {
            label: "negative Softplus tail",
            direction: "forward",
            names: &["Softplus"],
            optional: [false, false, false],
            dimensions: [1, 1, 1, 1],
            data: Some([&[-20.0], &[1.0], &[0.0], &[], &[], &[]]),
            tolerance_floor: 1e-20,
            ..bidirectional
        },
        Case {
            label: "zero timesteps leaves Y_h zero",
            batch_first: true,
            dimensions: [0, 3, 3, 5],
            ..bidirectional
        },
        Case {
            label: "zero batch",
            dimensions: [5, 0, 3, 5],
            ..bidirectional
        },
        Case {
            label: "zero input features still uses state and bias",
            dimensions: [5, 3, 0, 5],
            ..bidirectional
        },
    ];

    for case in cases {
        let [time, batch, features, hidden] = case.dimensions;
        let directions = if case.direction == "bidirectional" {
            2
        } else {
            1
        };
        let x_shape = if case.batch_first {
            [batch, time, features]
        } else {
            [time, batch, features]
        };
        let y_shape = if case.batch_first {
            [batch, time, directions, hidden]
        } else {
            [time, directions, batch, hidden]
        };
        let yh_shape = if case.batch_first {
            [batch, directions, hidden]
        } else {
            [directions, batch, hidden]
        };
        let mut graph = Graph::new();
        // Exercise both a resolved RNN-14 schema and newer model opset imports.
        graph.set_opset_import(String::new(), if case.batch_first { 22 } else { 14 });
        let shapes = [
            x_shape.to_vec(),
            vec![directions, hidden, features],
            vec![directions, hidden, hidden],
            vec![directions, 2 * hidden],
            vec![batch],
            yh_shape.to_vec(),
        ];
        let input_names = ["x", "w", "r", "b", "lengths", "initial_h"];
        let input_types = [
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Int32,
            DataType::Float32,
        ];
        let mut inputs = Vec::new();
        let mut tensors = Vec::new();
        for (slot, ((name, dtype), shape)) in input_names
            .into_iter()
            .zip(input_types)
            .zip(&shapes)
            .enumerate()
        {
            if slot >= 3 && !case.optional[slot - 3] {
                inputs.push(None);
                continue;
            }
            let val = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
            graph.add_input(val);
            inputs.push(Some(val));
            if slot == 4 {
                continue;
            }
            let count = shape.iter().product::<usize>();
            let scale = [0.125, 0.035, 0.025, 0.0625, 0.0, 0.0875][slot];
            let data = case.data.map_or_else(
                || {
                    (0..count)
                        .map(|i| (((i * 7 + slot * 3 + 4) % 23) as f32 - 11.0) * scale)
                        .collect()
                },
                |data| data[slot].to_vec(),
            );
            tensors.push((name, Tensor::from_f32(shape, &data)?));
        }
        while inputs.last() == Some(&None) {
            inputs.pop();
        }
        let mut outputs: Vec<_> = ["y", "yh"]
            .into_iter()
            .zip([y_shape.as_slice(), yh_shape.as_slice()])
            .zip(case.requested)
            .map(|((name, shape), enabled)| {
                enabled.then(|| {
                    let val = graph.create_named_value(
                        name,
                        DataType::Float32,
                        static_shape(shape.iter().copied()),
                    );
                    graph.add_output(val);
                    val
                })
            })
            .collect();
        if outputs.last() == Some(&None) {
            outputs.pop();
        }
        let mut node = Node::new_with_output_slots(NodeId(0), "RNN", inputs, outputs);
        node.attributes
            .insert("hidden_size".into(), Attribute::Int(hidden as i64));
        if case.direction != "forward" {
            node.attributes.insert(
                "direction".into(),
                Attribute::String(case.direction.as_bytes().to_vec()),
            );
        }
        if case.batch_first {
            node.attributes.insert("layout".into(), Attribute::Int(1));
        }
        if !case.names.is_empty() {
            node.attributes.insert(
                "activations".into(),
                Attribute::Strings(
                    case.names
                        .iter()
                        .map(|name| name.as_bytes().to_vec())
                        .collect(),
                ),
            );
        }
        for (name, values) in [
            ("activation_alpha", case.alpha),
            ("activation_beta", case.beta),
        ] {
            if !values.is_empty() {
                node.attributes
                    .insert(name.into(), Attribute::Floats(values.to_vec()));
            }
        }
        if let Some(clip) = case.clip {
            node.attributes
                .insert("clip".into(), Attribute::Float(clip));
        }
        graph.insert_node(node);

        let mut cpu = InferenceSession::from_graph(graph.clone())?;
        let mut drift = build(graph.clone())
            .map_err(|error| anyhow::anyhow!("build strict RNN {}: {error:#}", case.label))?;
        for variant in 0..=usize::from(case.optional[1]) {
            let lengths: Vec<_> = (0..batch)
                .flat_map(|i| ([0, time / 2, time][(i + variant) % 3] as i32).to_le_bytes())
                .collect();
            let lengths = Tensor::from_raw(DataType::Int32, vec![batch], &lengths)?;
            let mut feeds: Vec<_> = tensors
                .iter()
                .map(|(name, tensor)| (*name, tensor))
                .collect();
            if case.optional[1] {
                feeds.push(("lengths", &lengths));
            }
            let expected = cpu.run(&feeds)?;
            let actual = drift
                .run(&feeds)
                .map_err(|error| anyhow::anyhow!("run strict RNN {}: {error:#}", case.label))?;
            assert_eq!(actual.len(), expected.len(), "RNN {}", case.label);
            for (got, expected) in actual.iter().zip(expected.iter()) {
                assert_eq!(got.dtype, DataType::Float32);
                assert_eq!(got.shape, expected.shape, "RNN {}", case.label);
                for (i, (got, expected)) in got
                    .to_vec_f32()
                    .into_iter()
                    .zip(expected.to_vec_f32())
                    .enumerate()
                {
                    assert!(
                        (got - expected).abs() <= 1e-5 * expected.abs().max(case.tolerance_floor),
                        "RNN {}, variant {variant}, output element {i}: {got} != {expected}",
                        case.label
                    );
                }
            }
        }
        if case.label == bidirectional.label {
            for invalid in [-1, time as i32 + 1] {
                let values: Vec<_> = [0, invalid, 0]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect();
                let lengths = Tensor::from_raw(DataType::Int32, vec![batch], &values)?;
                let mut feeds: Vec<_> = tensors
                    .iter()
                    .map(|(name, tensor)| (*name, tensor))
                    .collect();
                feeds.push(("lengths", &lengths));
                let error = build(graph.clone())?
                    .run(&feeds)
                    .expect_err("invalid RNN sequence length");
                let error = format!("{error:#}");
                assert!(
                    error.contains("sequence_lens[1]") && error.contains(&invalid.to_string()),
                    "{error}"
                );
            }
        }
    }
    println!(
        "PASS: strict FP32 RNN all activations, both layouts, directional sequence lengths, optional ports and empty dimensions"
    );
    Ok(())
}

fn check_classification_losses(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use nxrt_ep_api::negative_log_likelihood_loss::{OP, SOFTMAX_CROSS_ENTROPY};

    for (op, reduction, weighted, want_log_prob, label_type, shape) in [
        (OP, "none", false, false, DataType::Int64, [2, 3, 2, 2]),
        (OP, "sum", true, false, DataType::Int32, [2, 3, 2, 2]),
        (OP, "mean", true, false, DataType::Int64, [2, 3, 2, 2]),
        (OP, "mean", false, false, DataType::Int32, [2, 3, 2, 2]),
        (
            SOFTMAX_CROSS_ENTROPY,
            "none",
            true,
            true,
            DataType::Int32,
            [2, 3, 2, 2],
        ),
        (
            SOFTMAX_CROSS_ENTROPY,
            "sum",
            false,
            true,
            DataType::Int64,
            [2, 3, 2, 2],
        ),
        (
            SOFTMAX_CROSS_ENTROPY,
            "mean",
            true,
            false,
            DataType::Int64,
            [2, 3, 2, 2],
        ),
        (OP, "sum", true, false, DataType::Int32, [0, 3, 2, 2]),
        (
            SOFTMAX_CROSS_ENTROPY,
            "mean",
            true,
            true,
            DataType::Int64,
            [2, 3, 0, 2],
        ),
        (
            SOFTMAX_CROSS_ENTROPY,
            "none",
            true,
            true,
            DataType::Int32,
            [2, 0, 2, 2],
        ),
    ] {
        let [batches, classes, height, width] = shape;
        let target_shape = [batches, height, width];
        let spatial = height * width;
        let ignore = if label_type == DataType::Int64 {
            i64::MIN + 7
        } else {
            -91
        };
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let scores = graph.create_named_value("scores", DataType::Float32, static_shape(shape));
        let labels = graph.create_named_value("labels", label_type, static_shape(target_shape));
        graph.add_input(scores);
        graph.add_input(labels);
        let mut inputs = vec![Some(scores), Some(labels)];
        if weighted {
            let weight =
                graph.create_named_value("weights", DataType::Float32, static_shape([classes]));
            inputs.push(Some(weight));
            graph.add_input(weight);
        }
        let loss_shape = if reduction == "none" {
            target_shape.as_slice()
        } else {
            &[]
        };
        let loss = graph.create_named_value(
            "loss",
            DataType::Float32,
            static_shape(loss_shape.iter().copied()),
        );
        graph.add_output(loss);
        let prob = want_log_prob.then(|| {
            let id = graph.create_named_value("log_prob", DataType::Float32, static_shape(shape));
            graph.add_output(id);
            id
        });
        let outputs = if op == SOFTMAX_CROSS_ENTROPY {
            vec![Some(loss), prob]
        } else {
            vec![Some(loss)]
        };
        let mut node = Node::new_with_output_slots(NodeId(0), op, inputs, outputs);
        node.attributes.extend([
            (
                "reduction".into(),
                Attribute::String(reduction.as_bytes().to_vec()),
            ),
            ("ignore_index".into(), Attribute::Int(ignore)),
        ]);
        graph.insert_node(node);
        let mut session = build(graph)
            .map_err(|e| anyhow::anyhow!("build strict {op} / {reduction} / {shape:?}: {e:#}"))?;

        let data: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|i| ((i * 11 % 31) as f32 - 15.0) * 17.125)
            .collect();
        let scores = Tensor::from_f32(&shape, &data)?;
        let weights = &([0.5, 2.0, 0.0][..classes]);
        let weights_tensor = Tensor::from_f32(&[classes], weights)?;
        let make_labels = |data: &[i64]| {
            if label_type == DataType::Int64 {
                Tensor::from_i64(&target_shape, data)
            } else {
                let bytes: Vec<_> = data
                    .iter()
                    .flat_map(|&v| (v as i32).to_le_bytes())
                    .collect();
                Tensor::from_raw(label_type, target_shape.to_vec(), &bytes)
            }
        };
        let mut log_probs: Vec<f64> = data.iter().map(|&x| f64::from(x)).collect();
        if op == SOFTMAX_CROSS_ENTROPY && classes != 0 {
            for b in 0..batches {
                for s in 0..spatial {
                    let offset = |c| (b * classes + c) * spatial + s;
                    let max = (0..classes)
                        .map(|c| log_probs[offset(c)])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let normalizer = (0..classes)
                        .map(|c| (log_probs[offset(c)] - max).exp())
                        .sum::<f64>()
                        .ln();
                    for c in 0..classes {
                        let i = offset(c);
                        log_probs[i] = log_probs[i] - max - normalizer;
                    }
                }
            }
        }
        let check = |actual: &[f32], expected: &[f64]| {
            assert_eq!(actual.len(), expected.len(), "{op} {reduction} {shape:?}");
            for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                if expected.is_nan() {
                    assert!(
                        actual.is_nan(),
                        "{op} {reduction} {shape:?} item {i}: {actual}"
                    );
                } else {
                    assert!(
                        (f64::from(actual) - expected).abs() <= 3e-5 * expected.abs().max(1.0),
                        "{op} {reduction} {shape:?} item {i}: {actual} != {expected}"
                    );
                }
            }
        };

        for all_ignored in [false, true] {
            let raw_labels: Vec<_> = (0..batches * spatial)
                .map(|i| {
                    if all_ignored || classes == 0 {
                        ignore
                    } else {
                        [0, 2, ignore, 1, 2, 0, 1, ignore][i]
                    }
                })
                .collect();
            let labels = make_labels(&raw_labels)?;
            let mut feeds = vec![("scores", &scores), ("labels", &labels)];
            if weighted {
                feeds.push(("weights", &weights_tensor));
            }
            let actual = session
                .run(&feeds)
                .map_err(|e| anyhow::anyhow!("run strict {op} / {reduction} / {shape:?}: {e:#}"))?;
            let mut weight_sum = 0.0;
            let per_item: Vec<_> = raw_labels
                .iter()
                .enumerate()
                .map(|(i, &class)| {
                    if class == ignore {
                        return 0.0;
                    }
                    let class = class as usize;
                    let weight = if weighted {
                        f64::from(weights[class])
                    } else {
                        1.0
                    };
                    weight_sum += weight;
                    -log_probs[(i / spatial * classes + class) * spatial + i % spatial] * weight
                })
                .collect();
            let expected = match reduction {
                "none" => per_item,
                "sum" => vec![per_item.iter().sum()],
                "mean" => vec![per_item.iter().sum::<f64>() / weight_sum],
                _ => unreachable!(),
            };
            assert_eq!(actual.len(), 1 + usize::from(want_log_prob));
            assert_eq!(actual[0].dtype, DataType::Float32);
            assert_eq!(actual[0].shape, loss_shape);
            check(&actual[0].to_vec_f32(), &expected);
            if want_log_prob {
                assert_eq!(actual[1].dtype, DataType::Float32);
                assert_eq!(actual[1].shape, shape);
                check(&actual[1].to_vec_f32(), &log_probs);
            }
        }

        if reduction == "none" && classes != 0 {
            let mut raw_labels = vec![ignore; batches * spatial];
            raw_labels[0] = classes as i64;
            let labels = make_labels(&raw_labels)?;
            let mut feeds = vec![("scores", &scores), ("labels", &labels)];
            if weighted {
                feeds.push(("weights", &weights_tensor));
            }
            let error = session.run(&feeds).expect_err("invalid class label");
            let error = format!("{error:#}");
            assert!(
                error.contains("target[0] is 3") && error.contains(op),
                "{error}"
            );
        }
    }
    println!(
        "PASS: strict FP32 classification losses with weights, ignore labels, reductions, empty geometry and optional log probabilities"
    );
    Ok(())
}

fn check_ml_preprocess(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let session =
        |op: &str, dtype, out_type, shape: &[usize], attributes: Vec<(&str, Attribute)>| {
            let mut graph = Graph::new();
            graph.set_opset_import("ai.onnx.ml", 4);
            let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
            let y = graph.create_named_value("y", out_type, static_shape(shape.iter().copied()));
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
            node.set_domain("ai.onnx.ml");
            node.attributes.extend(
                attributes
                    .into_iter()
                    .map(|(name, value)| (name.into(), value)),
            );
            graph.insert_node(node);
            build(graph)
        };
    let f32 = DataType::Float32;
    let i32 = DataType::Int32;
    let i64 = DataType::Int64;
    let floats = Tensor::from_f32(&[5], &[f32::NEG_INFINITY, -0.5, 0.0, 0.5, f32::NAN])?;
    let output = session(
        "Binarizer",
        f32,
        f32,
        &[5],
        vec![("threshold", Attribute::Float(-0.5))],
    )?
    .run(&[("x", &floats)])?[0]
        .to_vec_f32();
    anyhow::ensure!(
        output == [0., 0., 1., 1., 0.],
        "strict FP32 Binarizer output {output:?}"
    );

    let ints = Tensor::from_raw(
        i32,
        vec![5],
        &[i32::MIN, -1, 0, 1, i32::MAX]
            .into_iter()
            .flat_map(i32::to_ne_bytes)
            .collect::<Vec<_>>(),
    )?;
    let output = session("Binarizer", i32, i32, &[5], vec![])?.run(&[("x", &ints)])?;
    let expected = [0i32, 0, 0, 1, 1]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect::<Vec<_>>();
    anyhow::ensure!(
        output[0].as_bytes() == expected,
        "strict INT32 Binarizer bytes {:?}",
        output[0].as_bytes()
    );

    let threshold = 1i64 << 40;
    let words = Tensor::from_i64(
        &[5],
        &[i64::MIN, threshold - 1, threshold, threshold + 1, i64::MAX],
    )?;
    let output = session(
        "Binarizer",
        i64,
        i64,
        &[5],
        vec![("threshold", Attribute::Float(threshold as f32))],
    )?
    .run(&[("x", &words)])?;
    anyhow::ensure!(
        output[0].to_vec_i64() == [0, 0, 0, 1, 1],
        "strict INT64 Binarizer {:?}",
        output[0].to_vec_i64()
    );

    let normal = Tensor::from_f32(&[2, 3], &[-6., -3., -2., -10., 0., -5.])?;
    let output = session("Normalizer", f32, f32, &[2, 3], vec![])?.run(&[("x", &normal)])?;
    anyhow::ensure!(
        output[0].to_vec_f32() == [3., 1.5, 1., -10., 0., -5.],
        "strict signed MAX Normalizer output {:?}",
        output[0].to_vec_f32()
    );

    let normalized_i32 = Tensor::from_raw(
        i32,
        vec![1, 2],
        &[-3i32, 1]
            .into_iter()
            .flat_map(i32::to_ne_bytes)
            .collect::<Vec<_>>(),
    )?;
    let output = session(
        "Normalizer",
        i32,
        f32,
        &[1, 2],
        vec![("norm", Attribute::String("L1".into()))],
    )?
    .run(&[("x", &normalized_i32)])?;
    anyhow::ensure!(
        output[0].to_vec_f32() == [-0.75, 0.25],
        "strict INT32 L1 Normalizer output {:?}",
        output[0].to_vec_f32()
    );

    let normalized_i64 = Tensor::from_i64(&[2, 2], &[3i64 << 32, -4i64 << 32, 0, 0])?;
    let output = session(
        "Normalizer",
        i64,
        f32,
        &[2, 2],
        vec![("norm", Attribute::String("L2".into()))],
    )?
    .run(&[("x", &normalized_i64)])?;
    let actual = output[0].to_vec_f32();
    anyhow::ensure!(
        actual
            .iter()
            .zip([0.6, -0.8, 0.0, 0.0])
            .all(|(a, b)| (a - b).abs() < 2e-6),
        "strict INT64 L2 Normalizer output {actual:?}"
    );

    let scaler = Tensor::from_i64(&[2, 3], &[1, 2, 3, 4, 5, 6])?;
    let output = session(
        "Scaler",
        i64,
        f32,
        &[2, 3],
        vec![
            ("offset", Attribute::Floats(vec![2., -1., 0.])),
            ("scale", Attribute::Floats(vec![0.5])),
        ],
    )?
    .run(&[("x", &scaler)])?;
    anyhow::ensure!(
        output[0].to_vec_f32() == [-0.5, 1.5, 1.5, 1., 3., 3.],
        "strict INT64 Scaler output {:?}",
        output[0].to_vec_f32()
    );

    anyhow::ensure!(
        session(
            "Scaler",
            f32,
            f32,
            &[3],
            vec![("scale", Attribute::Floats(vec![1., 2.]))]
        )
        .is_err(),
        "strict Scaler must fail placement when a vector length differs from the feature width"
    );
    println!(
        "PASS: strict Binarizer, Normalizer and Scaler across FP32, INT32 and INT64 preprocessing"
    );
    Ok(())
}

fn check_one_hot_encoder(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let categories = [
        4_294_968_321i64,
        -3,
        0,
        i64::MAX,
        i64::MIN,
        -4_294_967_424,
        4_294_968_320,
        7,
        -3,
        i32::MIN as i64,
        (f32::from_bits(0x5effffff) as i64),
        -16_777_216,
        -4_294_968_320,
    ];
    let make_graph = |shape: &[usize], dtype, zeros| {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let input = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        let output = graph.create_named_value(
            "y",
            DataType::Float32,
            static_shape(shape.iter().copied().chain([categories.len()])),
        );
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(input)], vec![output]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("cats_int64s".into(), Attribute::Ints(categories.to_vec()));
        if let Some(zeros) = zeros {
            node.attributes
                .insert("zeros".into(), Attribute::Int(zeros));
        }
        graph.insert_node(node);
        graph
    };
    let check = |input: Tensor, values: &[Option<i64>], zeros| -> anyhow::Result<()> {
        let mut session = build(make_graph(&input.shape, input.dtype, zeros))?;
        let output = session.run(&[("x", &input)])?;
        let [output] = output.as_slice() else {
            anyhow::bail!("OneHotEncoder expected one output")
        };
        let shape: Vec<_> = input
            .shape
            .iter()
            .copied()
            .chain([categories.len()])
            .collect();
        anyhow::ensure!(
            output.shape == shape,
            "OneHotEncoder shape {:?}, expected {shape:?}",
            output.shape
        );
        let bits: Vec<_> = output.to_vec_f32().into_iter().map(f32::to_bits).collect();
        let expected: Vec<_> = values
            .iter()
            .flat_map(|value| {
                let index = value
                    .and_then(|value| categories.iter().rposition(|&category| category == value));
                (0..categories.len()).map(move |i| {
                    if index == Some(i) {
                        1.0f32.to_bits()
                    } else {
                        0
                    }
                })
            })
            .collect();
        anyhow::ensure!(
            bits == expected,
            "OneHotEncoder {:?} output {bits:?}, expected {expected:?}",
            input.dtype
        );
        Ok(())
    };
    let fvalues = [
        -3.9,
        -0.9,
        7.9,
        8.0,
        4_294_968_320.0f32,
        -4_294_968_320.0,
        -9_223_372_036_854_775_808.0,
        f32::from_bits(0x5effffff),
        9_223_372_036_854_775_808.0,
        f32::NEG_INFINITY,
        f32::NAN,
        -16_777_216.0,
    ];
    let expected = fvalues.map(|value| {
        (value >= i64::MIN as f32 && value < -(i64::MIN as f32)).then_some(value as i64)
    });
    check(Tensor::from_f32(&[2, 2, 3], &fvalues)?, &expected, None)?;
    let ivals = [i32::MIN, -3, 0, 7, 999];
    let ibytes: Vec<_> = ivals.iter().flat_map(|n| n.to_ne_bytes()).collect();
    check(
        Tensor::from_raw(DataType::Int32, vec![5], &ibytes)?,
        &ivals.map(|n| Some(i64::from(n))),
        Some(1),
    )?;
    let wide = [
        i64::MIN,
        i64::MAX,
        -4_294_967_424,
        4_294_968_321,
        4_294_968_320,
        9,
    ];
    check(Tensor::from_i64(&[2, 3], &wide)?, &wide.map(Some), Some(1))?;
    check(Tensor::from_f32(&[], &[7.5])?, &[Some(7)], None)?;
    check(
        Tensor::from_raw(DataType::Int32, vec![0, 3], &[])?,
        &[],
        None,
    )?;
    anyhow::ensure!(
        build(make_graph(&[1], DataType::Int64, Some(0))).is_err(),
        "strict OneHotEncoder accepted unsupported zeros=0"
    );
    println!(
        "PASS: strict numeric OneHotEncoder maps truncated FP32 and exact INT32/INT64 categories"
    );
    Ok(())
}

fn check_packed_codecs(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let build_cpu = |graph| -> anyhow::Result<_> {
        Ok(InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(Arc::new(CpuExecutionProvider::new()?))
            .build()?)
    };
    for (radix, group, count, word) in [
        (3_i64, 5_i64, 7_usize, DataType::Uint8),
        (3, 39, 47, DataType::Uint32),
        (2, 62, 61, DataType::Uint8),
        (256, 1, 0, DataType::Uint32),
    ] {
        let bits = (64 - ((radix as u64).pow(group as u32) - 1).leading_zeros()) as usize;
        let words = (count.div_ceil(group as usize) * bits).div_ceil(word.byte_size() * 8);
        let input_shape = [2, count, 3];
        let packed_shape = [2, words, 3];
        let codes = (0..input_shape.iter().product::<usize>())
            .map(|i| (i as i64 * 11 % radix) as u8)
            .collect::<Vec<_>>();
        let x = Tensor::from_raw(DataType::Uint8, input_shape.to_vec(), &codes)?;
        let count_input = Tensor::from_raw(DataType::Int64, vec![], &(count as i64).to_le_bytes())?;
        let make = |unpack: bool| {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 29);
            let (op, in_type, in_shape, out_type, out_shape) = if unpack {
                ("Unpack", word, packed_shape, DataType::Uint8, input_shape)
            } else {
                ("Pack", DataType::Uint8, input_shape, word, packed_shape)
            };
            let input = graph.create_named_value("x", in_type, static_shape(in_shape));
            let output = graph.create_named_value("y", out_type, static_shape(out_shape));
            graph.add_input(input);
            graph.add_output(output);
            let mut inputs = vec![Some(input)];
            if unpack {
                let value = graph.create_named_value("count", DataType::Int64, vec![]);
                graph.add_input(value);
                inputs.push(Some(value));
            }
            let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
            node.attributes.insert("axis".into(), Attribute::Int(-2));
            node.attributes
                .insert("radix".into(), Attribute::Int(radix));
            node.attributes
                .insert("group_size".into(), Attribute::Int(group));
            if !unpack {
                node.attributes.insert(
                    "output_type".into(),
                    Attribute::Int(i64::from(word.to_onnx())),
                );
            }
            graph.insert_node(node);
            graph
        };
        let expected = build_cpu(make(false))?.run(&[("x", &x)])?;
        let actual = build(make(false))?.run(&[("x", &x)])?;
        anyhow::ensure!(
            actual[0].dtype == word
                && actual[0].shape == packed_shape
                && actual[0].as_bytes() == expected[0].as_bytes(),
            "Pack differs from CPU for radix={radix}, group={group}, {word:?}"
        );
        let actual = build(make(true))?.run(&[("x", &actual[0]), ("count", &count_input)])?;
        anyhow::ensure!(
            actual[0].shape == input_shape && actual[0].as_bytes() == codes,
            "Unpack differs for radix={radix}, group={group}, {word:?}"
        );
        if radix < 256 && count > 0 {
            let invalid = Tensor::from_raw(
                DataType::Uint8,
                input_shape.to_vec(),
                &vec![radix as u8; codes.len()],
            )?;
            anyhow::ensure!(build(make(false))?.run(&[("x", &invalid)]).is_err());
        }
        println!("PASS: strict Pack/Unpack radix={radix}, group={group}, count={count}, {word:?}");
    }

    use nxrt_ir::dequantize_packed::Format;
    let cases = [
        Format::Q4_0,
        Format::Q4_1,
        Format::Q5_0,
        Format::Q5_1,
        Format::Q8_0,
        Format::Q8_1,
        Format::Q2K,
        Format::Q3K,
        Format::Q4K,
        Format::Q5K,
        Format::Q6K,
        Format::Iq4Nl,
    ];
    for format in cases {
        let (width, bytes) = format.block();
        let scales = match format {
            Format::Q4_1 | Format::Q5_1 | Format::Q4K | Format::Q5K => &[0, 2][..],
            Format::Q2K => &[80, 82],
            Format::Q3K => &[108],
            Format::Q6K => &[208],
            _ => &[0],
        };
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let mut packed: Vec<_> = (0..2 * bytes)
                .map(|i| (i * 73 + i / 7 * 17) as u8)
                .collect();
            for block in 0..2 {
                for &at in scales {
                    let index = block * bytes + at;
                    packed[index..index + 2].copy_from_slice(&[1, 0x34]);
                }
            }
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 29);
            let input =
                graph.create_named_value("x", DataType::Uint8, static_shape([packed.len()]));
            let output = graph.create_named_value("y", dtype, static_shape([2, width]));
            graph.add_input(input);
            graph.add_output(output);
            let mut node = Node::new(
                NodeId(0),
                "DequantizePacked",
                vec![Some(input)],
                vec![output],
            );
            node.attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![2, width as i64]));
            node.attributes.insert(
                "output_dtype".into(),
                Attribute::Int(i64::from(dtype.to_onnx())),
            );
            graph.insert_node(node);
            let x = Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed)?;
            let expected = build_cpu(graph.clone())?.run(&[("x", &x)])?;
            let actual = build(graph.clone())?.run(&[("x", &x)])?;
            anyhow::ensure!(
                actual[0].dtype == dtype
                    && actual[0].shape == [2, width]
                    && actual[0].as_bytes() == expected[0].as_bytes(),
                "DequantizePacked {} {dtype:?} differs from CPU",
                format.name()
            );
            if matches!(format, Format::Q8_0 | Format::Iq4Nl) {
                let op = nxrt_ir::dequantize_packed_gather::OP;
                let domain = nxrt_ir::RUNTIME_DOMAIN;
                graph.set_opset_import(domain, 1);
                let rows = Dim::Symbolic(graph.intern_symbol("selected_rows"));
                let ids = graph.create_named_value("indices", DataType::Int64, vec![rows]);
                let gathered =
                    graph.create_named_value("gathered", dtype, vec![rows, Dim::Static(width)]);
                graph.add_input(ids);
                graph.set_outputs(vec![gathered]);
                let mut gather =
                    Node::new(NodeId(0), op, vec![Some(input), Some(ids)], vec![gathered]);
                gather.set_domain(domain);
                gather.version = Some(1);
                gather.attributes = graph.node(NodeId(0)).attributes.clone();
                graph.replace_node(NodeId(0), gather);
                let mut session = build(graph)?;
                let row_bytes = width * dtype.byte_size();
                let decoded = expected[0].as_bytes();
                for selected in [&[-1_i64, 0, -1][..], &[1_i64][..], &[][..]] {
                    let ids = Tensor::from_i64(&[selected.len()], selected)?;
                    let output = session.run(&[("x", &x), ("indices", &ids)])?;
                    let want: Vec<_> = selected
                        .iter()
                        .flat_map(|&index| {
                            let row = index.rem_euclid(2) as usize;
                            decoded[row * row_bytes..(row + 1) * row_bytes]
                                .iter()
                                .copied()
                        })
                        .collect();
                    anyhow::ensure!(
                        output[0].as_bytes() == want,
                        "packed Gather {} {dtype:?} selected incorrect rows",
                        format.name()
                    );
                }
                let invalid = Tensor::from_i64(&[1], &[2])?;
                anyhow::ensure!(
                    session.run(&[("x", &x), ("indices", &invalid)]).is_err(),
                    "packed Gather accepted an invalid row"
                );
            }
        }
        println!(
            "PASS: strict DequantizePacked {} FP32, FP16 and BF16",
            format.name()
        );
    }
    Ok(())
}

fn check_qmoe(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    resident_initializers: impl Fn() -> usize,
) -> anyhow::Result<()> {
    // Three experts, with two exactly tied at the k=1 boundary. Their
    // projections differ so including both or selecting the later one fails.
    for (bits, width, block, fusion, normalize, dtype) in [
        (4usize, 3usize, 0, 0, 0, DataType::Float32),
        (8, 16, 16, 0, 1, DataType::Float32),
        (4, 3, 0, 1, 1, DataType::Float16),
        (4, 3, 0, 2, 0, DataType::BFloat16),
    ] {
        let experts = 3usize;
        let rows = 3usize;
        let fc1 = if fusion == 0 { width } else { 2 * width };
        let pack = 8 / bits;
        let packed_width = width.div_ceil(pack);
        let midpoint = 1 << (bits - 1);
        let packed = |outputs: usize, first: bool| {
            let mut data = vec![0u8; experts * outputs * packed_width];
            for expert in 0..experts {
                for output in 0..outputs {
                    let mapped = if first && fusion == 1 {
                        output / 2
                    } else {
                        output % width
                    };
                    for input in 0..width {
                        let value = midpoint + if input == mapped { expert + 1 } else { 0 };
                        let at = (expert * outputs + output) * packed_width + input / pack;
                        data[at] |= (value as u8) << ((input % pack) * bits);
                    }
                }
            }
            data
        };
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let scale_shape = |outputs| {
            if block == 0 {
                vec![experts, outputs]
            } else {
                vec![experts, outputs, 1]
            }
        };
        let specs = [
            ("x", dtype, vec![1, rows, width]),
            ("router", dtype, vec![rows, experts]),
            ("fc1", DataType::Uint8, vec![experts, fc1, packed_width]),
            ("scale1", dtype, scale_shape(fc1)),
            ("fc2", DataType::Uint8, vec![experts, width, packed_width]),
            ("scale2", dtype, scale_shape(width)),
            ("bias2", dtype, vec![experts, width]),
        ];
        let tokens = Dim::Symbolic(graph.intern_symbol("tokens"));
        let ids = specs.each_ref().map(|(name, dt, shape)| {
            let shape = match *name {
                "x" => vec![1.into(), tokens, width.into()],
                "router" => vec![tokens, experts.into()],
                _ => static_shape(shape.iter().copied()),
            };
            graph.create_named_value(*name, *dt, shape)
        });
        let out = graph.create_named_value("y", dtype, vec![1.into(), tokens, width.into()]);
        let mut node = Node::new(
            NodeId(0),
            "QMoE",
            vec![
                Some(ids[0]),
                Some(ids[1]),
                Some(ids[2]),
                Some(ids[3]),
                None,
                Some(ids[4]),
                Some(ids[5]),
                Some(ids[6]),
            ],
            vec![out],
        );
        node.set_domain("com.microsoft");
        let k = if normalize == 0 { 1 } else { 2 };
        node.attributes
            .insert("expert_weight_bits".into(), Attribute::Int(bits as i64));
        node.attributes
            .insert("block_size".into(), Attribute::Int(block as i64));
        node.attributes.insert(
            "normalize_routing_weights".into(),
            Attribute::Int(normalize),
        );
        node.attributes.insert("k".into(), Attribute::Int(k as i64));
        node.attributes
            .insert("swiglu_fusion".into(), Attribute::Int(fusion));
        node.attributes.insert(
            "activation_type".into(),
            Attribute::String(if fusion == 0 { "identity" } else { "swiglu" }.into()),
        );
        if block != 0 {
            node.attributes
                .insert("prefill_min_tokens".into(), Attribute::Int(64));
        }
        graph.insert_node(node);
        graph.add_output(out);
        let floats = |shape: &[usize], data: &[f32]| -> anyhow::Result<Tensor> {
            if dtype == DataType::Float32 {
                return Ok(Tensor::from_f32(shape, data)?);
            }
            let bits: Vec<_> = data
                .iter()
                .flat_map(|&x| {
                    (if dtype == DataType::Float16 {
                        half::f16::from_f32(x).to_bits()
                    } else {
                        half::bf16::from_f32(x).to_bits()
                    })
                    .to_le_bytes()
                })
                .collect();
            Ok(Tensor::from_raw(dtype, shape.to_vec(), &bits)?)
        };
        let x: Vec<_> = (0..rows * width)
            .map(|i| (i % 9) as f32 / 16.0 - 0.25)
            .collect();
        let logits = [[1.0f32, 1.0, 0.0], [-1.0, 0.0, 2.0], [-0.0, 0.0, -0.0]];
        let logits_flat: Vec<_> = logits.into_iter().flatten().collect();
        let bias: Vec<_> = (0..experts * width)
            .map(|i| (i / width) as f32 / 4.0)
            .collect();
        let data = [
            floats(&specs[0].2, &x)?,
            floats(&specs[1].2, &logits_flat)?,
            Tensor::from_raw(DataType::Uint8, specs[2].2.clone(), &packed(fc1, true))?,
            floats(&specs[3].2, &vec![1.0; experts * fc1])?,
            Tensor::from_raw(DataType::Uint8, specs[4].2.clone(), &packed(width, false))?,
            floats(&specs[5].2, &vec![1.0; experts * width])?,
            floats(&specs[6].2, &bias)?,
        ];
        // Cover fully dynamic banks, a mixed model with a runtime scale,
        // and fully immutable narrow banks.
        let immutable: &[usize] = match (dtype, block) {
            (DataType::Float32, 0) => &[],
            (DataType::Float32, _) => &[2, 3, 4],
            _ => &[2, 3, 4, 5],
        };
        let runtime_scale = dtype == DataType::Float32 && block != 0;
        let mut feeds = Vec::new();
        for (slot, (id, tensor)) in ids.into_iter().zip(&data).enumerate() {
            if immutable.contains(&slot) {
                graph.set_initializer(
                    id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        tensor.dtype,
                        tensor.shape.clone(),
                        tensor.as_bytes().to_vec(),
                    ))),
                );
            }
            if !immutable.contains(&slot) {
                graph.add_input(id);
                feeds.push((specs[slot].0, tensor));
            }
        }
        let mut session = build(graph)?;
        let decode = |tensor: &Tensor| {
            assert_eq!(tensor.dtype, dtype);
            if dtype == DataType::Float32 {
                return tensor.to_vec_f32();
            }
            tensor
                .as_bytes()
                .chunks_exact(2)
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    if dtype == DataType::Float16 {
                        half::f16::from_bits(bits).to_f32()
                    } else {
                        half::bf16::from_bits(bits).to_f32()
                    }
                })
                .collect()
        };
        let before = resident_initializers();
        let actual = decode(&session.run(&feeds)?[0]);
        anyhow::ensure!(
            resident_initializers() == before + immutable.len(),
            "QMoE must upload only immutable weights and scales"
        );
        let mut expected = Vec::new();
        let mut expected_without_fc2_weights = Vec::new();
        for (row, logits) in logits.iter().enumerate() {
            let mut sorted = [0usize, 1, 2];
            sorted.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
            let maximum = logits[sorted[0]];
            let denom = sorted[..if normalize == 0 { experts } else { k }]
                .iter()
                .map(|&expert| (logits[expert] - maximum).exp())
                .sum::<f32>();
            for column in 0..width {
                let mut value = 0.0;
                let mut bias_only = 0.0;
                for &expert in &sorted[..k] {
                    let factor = (expert + 1) as f32;
                    let h = x[row * width + column] * factor;
                    let activated = if fusion == 0 {
                        h
                    } else {
                        h * h / (1.0 + (-h).exp())
                    };
                    let route = (logits[expert] - maximum).exp() / denom;
                    let bias = bias[expert * width + column];
                    value += route * (activated * factor + bias);
                    bias_only += route * bias;
                }
                expected.push(value);
                expected_without_fc2_weights.push(bias_only);
            }
        }
        let tolerance = if dtype == DataType::Float32 {
            1e-5
        } else {
            8e-3
        };
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(&expected) {
            anyhow::ensure!(
                (*a - *e).abs() <= tolerance,
                "QMoE ({bits}, {block}, {fusion}, {normalize}, {dtype:?}): {a} != {e}"
            );
        }
        let after = resident_initializers();
        if runtime_scale {
            let zero_scales = floats(&specs[5].2, &vec![0.0; experts * width])?;
            let mut overridden = feeds.clone();
            overridden
                .iter_mut()
                .find(|(name, _)| *name == "scale2")
                .unwrap()
                .1 = &zero_scales;
            let values = decode(&session.run(&overridden)?[0]);
            anyhow::ensure!(
                values.len() == expected_without_fc2_weights.len()
                    && values
                        .iter()
                        .zip(&expected_without_fc2_weights)
                        .all(|(a, e)| (*a - *e).abs() <= tolerance),
                "QMoE must use the supplied runtime scale each run"
            );
        }
        let repeated = decode(&session.run(&feeds)?[0]);
        anyhow::ensure!(
            repeated == actual && resident_initializers() == after,
            "QMoE must reuse immutable banks and preserve values across repeated execution"
        );
        for count in [1, 0] {
            let x_actual = floats(&[1, count, width], &x[..count * width])?;
            let route_actual = floats(&[count, experts], &logits_flat[..count * experts])?;
            let mut feeds = feeds.clone();
            feeds[0].1 = &x_actual;
            feeds[1].1 = &route_actual;
            let values = decode(&session.run(&feeds)?[0]);
            anyhow::ensure!(
                values.len() == count * width
                    && values
                        .iter()
                        .zip(&expected)
                        .all(|(a, e)| (*a - *e).abs() <= tolerance)
            );
        }
        println!(
            "PASS: strict QMoE {bits} bits block={block} fusion={fusion} normalize={normalize} {dtype:?}"
        );
    }
    Ok(())
}

fn check_linear_regressor(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let floats = |shape: &[usize], values: &[f32]| Tensor::from_f32(shape, values);
    let cases = [
        (
            floats(&[2, 2], &[1.0, 2.0, -1.0, 3.0])?,
            2,
            vec![1.0, 2.0, -1.0, 1.0],
            Some(vec![0.5, -0.5]),
            "NONE",
            vec![5.5, 0.5, 5.5, 3.5],
        ),
        (
            Tensor::from_raw(
                DataType::Int32,
                vec![2],
                &[3i32.to_le_bytes(), (-2i32).to_le_bytes()].concat(),
            )?,
            2,
            vec![0.5, 0.25, -0.5, -0.25],
            None,
            "LOGISTIC",
            vec![1.0 / (1.0 + (-1.0f32).exp()), 1.0 / (1.0 + 1.0f32.exp())],
        ),
        (
            Tensor::from_raw(
                DataType::Int64,
                vec![1, 2],
                &[(1i64 << 40).to_le_bytes(), (-(1i64 << 40)).to_le_bytes()].concat(),
            )?,
            2,
            vec![2.0f32.powi(-40), 0.0, 0.0, 2.0f32.powi(-40)],
            None,
            "NONE",
            vec![1.0, -1.0],
        ),
        (
            floats(&[1], &[1.0])?,
            3,
            vec![0.0, 1.0, 2.0],
            None,
            "SOFTMAX",
            {
                let den = 1.0 + 1.0f32.exp() + 2.0f32.exp();
                vec![1.0 / den, 1.0f32.exp() / den, 2.0f32.exp() / den]
            },
        ),
        (
            floats(&[2, 1], &[1.0, 0.0])?,
            3,
            vec![0.0, -1.0, 1.0],
            None,
            "SOFTMAX_ZERO",
            vec![
                0.0,
                1.0 / (1.0 + 2.0f32.exp()),
                1.0 / (1.0 + (-2.0f32).exp()),
                f32::NAN,
                f32::NAN,
                f32::NAN,
            ],
        ),
        (
            floats(&[1], &[1.0])?,
            7,
            vec![0.0, 0.25, 0.5, 0.75, 1.0, -1.0, 2.0],
            None,
            "PROBIT",
            vec![
                f32::NEG_INFINITY,
                -0.674_574_2,
                0.0,
                0.674_574_2,
                f32::INFINITY,
                f32::NAN,
                f32::NAN,
            ],
        ),
        (
            floats(&[2, 0], &[])?,
            2,
            vec![],
            Some(vec![3.0, -1.0]),
            "NONE",
            vec![3.0, -1.0, 3.0, -1.0],
        ),
        (floats(&[0, 1], &[])?, 1, vec![1.0], None, "NONE", vec![]),
    ];
    for (x, targets, coefficients, intercepts, transform, expected) in cases {
        let rows = if x.shape.len() == 1 { 1 } else { x.shape[0] };
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("ai.onnx.ml", 1);
        let input = graph.create_named_value("x", x.dtype, static_shape(x.shape.clone()));
        let y_shape = vec![rows, targets];
        let output =
            graph.create_named_value("y", DataType::Float32, static_shape(y_shape.clone()));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "LinearRegressor",
            vec![Some(input)],
            vec![output],
        );
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("targets".into(), Attribute::Int(targets as i64));
        node.attributes
            .insert("coefficients".into(), Attribute::Floats(coefficients));
        if let Some(intercepts) = intercepts {
            node.attributes
                .insert("intercepts".into(), Attribute::Floats(intercepts));
        }
        node.attributes
            .insert("post_transform".into(), Attribute::String(transform.into()));
        graph.insert_node(node);
        let out = build(graph)?.run(&[("x", &x)])?;
        let actual = out[0].to_vec_f32();
        anyhow::ensure!(
            out[0].shape == y_shape
                && actual.len() == expected.len()
                && actual.iter().zip(&expected).all(|(&a, &b)| {
                    if b.is_nan() {
                        a.is_nan()
                    } else if b.is_infinite() {
                        a == b
                    } else {
                        (a - b).abs() < 2e-5
                    }
                }),
            "LinearRegressor {transform} {:?} shape {:?}: {actual:?}, expected {expected:?}",
            x.dtype,
            out[0].shape,
        );
        println!(
            "PASS: strict LinearRegressor {transform} {:?} input {:?}",
            x.dtype, x.shape
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_narrow_swish() -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    let alpha = -1.7033_f32;
    let round_bits = |dtype, value| match dtype {
        DataType::Float16 => half::f16::from_f32(value).to_bits(),
        DataType::BFloat16 => half::bf16::from_f32(value).to_bits(),
        _ => unreachable!("narrow Swish fixture"),
    };
    let decode = |dtype, bits| match dtype {
        DataType::Float16 => half::f16::from_bits(bits).to_f32(),
        DataType::BFloat16 => half::bf16::from_bits(bits).to_f32(),
        _ => unreachable!("narrow Swish fixture"),
    };
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 24);
        let count = Dim::Symbolic(graph.intern_symbol("count"));
        let x = graph.create_named_value("x", dtype, vec![count]);
        let y = graph.create_named_value("y", dtype, vec![count]);
        graph.add_input(x);
        graph.add_output(y);
        let mut swish = Node::new(NodeId(0), "Swish", vec![Some(x)], vec![y]);
        swish
            .attributes
            .insert("alpha".into(), Attribute::Float(alpha));
        graph.insert_node(swish);
        let mut session = build(graph)?;
        for values in [
            &[-6.25, -0.91, -0.0, 0.06, 0.911, 3.85, 5.625][..],
            &[][..],
            &[-0.37, 2.88][..],
        ] {
            let words: Vec<_> = values
                .iter()
                .map(|&value| round_bits(dtype, value))
                .collect();
            let shape = vec![values.len()];
            let x = Tensor::from_raw(
                dtype,
                shape.clone(),
                &words
                    .iter()
                    .flat_map(|bits| bits.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            let round = |value| decode(dtype, round_bits(dtype, value));
            let expected = words
                .iter()
                .flat_map(|&word| {
                    let x = decode(dtype, word);
                    let z = round(round(alpha) * x);
                    let e = (-z.abs()).exp();
                    let sigmoid = (if z < 0.0 { e } else { 1.0 }) / (1.0 + e);
                    round_bits(dtype, x * round(sigmoid)).to_le_bytes()
                })
                .collect::<Vec<_>>();
            let actual = session.run(&[("x", &x)])?;
            assert_eq!(actual[0].dtype, dtype);
            assert_eq!(actual[0].shape, shape);
            assert_eq!(actual[0].as_bytes(), expected, "{dtype:?} Swish");
        }
    }
    Ok(())
}

fn elementary_contrib_graph(
    op: &str,
    inputs: &[(DataType, &[usize])],
    output: (DataType, &[usize]),
    attrs: &[(&str, Attribute)],
    omit_scale: bool,
) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    graph.set_opset_import("com.microsoft", 1);
    let mut ports = Vec::new();
    for (i, &(dtype, shape)) in inputs.iter().enumerate() {
        let id =
            graph.create_named_value(format!("x{i}"), dtype, static_shape(shape.iter().copied()));
        ports.push(Some(id));
        graph.add_input(id);
    }
    if omit_scale {
        ports.push(None);
    }
    let y = graph.create_named_value("y", output.0, static_shape(output.1.iter().copied()));
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), op, ports, vec![y]);
    node.set_domain("com.microsoft");
    node.attributes.extend(
        attrs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone())),
    );
    graph.insert_node(node);
    graph
}

fn elementary_contrib_tensor(
    dtype: DataType,
    shape: &[usize],
    values: &[f32],
) -> anyhow::Result<Tensor> {
    let bytes: Vec<_> = match dtype {
        DataType::Float16 => values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
            .collect(),
        DataType::BFloat16 => values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_ne_bytes())
            .collect(),
        DataType::Float32 => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        DataType::Float64 => values
            .iter()
            .flat_map(|&v| f64::from(v).to_ne_bytes())
            .collect(),
        _ => unreachable!("test fixture dtype"),
    };
    Ok(Tensor::from_raw(dtype, shape.to_vec(), &bytes)?)
}

fn check_elementary_contrib(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let make = elementary_contrib_graph;
    let tensor = elementary_contrib_tensor;
    let sigmoid = |x: f32| {
        let exp = (-x.abs()).exp();
        (if x < 0.0 { exp } else { 1.0 }) / (1.0 + exp)
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let round = |value| match dtype {
            DataType::Float16 => half::f16::from_f32(value).to_f32(),
            DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
            _ => value,
        };
        let data = [-6.25, -0.91, -0.004, 0.911, 5.625].map(round);
        let x = tensor(dtype, &[5], &data)?;
        for (op, attr, runtime_scale, omit_scale) in [
            ("QuickGelu", 1.7033, None, false),
            ("ScaledSiLU", 1.7033, None, true),
            ("ScaledSiLU", 2.0, Some(1.70183), false),
        ] {
            let mut ports: Vec<(DataType, &[usize])> = vec![(dtype, &[5])];
            if runtime_scale.is_some() {
                ports.push((DataType::Float32, &[]));
            }
            let mut session = build(make(
                op,
                &ports,
                (dtype, &[5]),
                &[("alpha", Attribute::Float(attr))],
                omit_scale,
            ))
            .with_context(|| format!("build strict {op} with {dtype:?} storage"))?;
            let scale = tensor(DataType::Float32, &[], &[runtime_scale.unwrap_or(1.0)])?;
            let mut inputs = vec![("x0", &x)];
            if runtime_scale.is_some() {
                inputs.push(("x1", &scale));
            }
            let y = session
                .run(&inputs)
                .with_context(|| format!("run strict {op} with {dtype:?} storage"))?;
            let expected = data.map(|x| {
                let (factor, quick) = if op == "QuickGelu" {
                    (round(attr), true)
                } else {
                    (runtime_scale.unwrap_or(attr), false)
                };
                let z = round(factor * x);
                round((if quick { x } else { z }) * round(sigmoid(z)))
            });
            let want = tensor(dtype, &[5], &expected)?;
            if dtype == DataType::Float32 {
                for (actual, expected) in y[0].to_vec_f32().into_iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() <= 1e-6,
                        "{op} {actual} != {expected}"
                    );
                }
            } else {
                assert_eq!(y[0].as_bytes(), want.as_bytes(), "{op} {dtype:?}");
            }
        }
    }
    for op in ["QuickGelu", "ScaledSiLU"] {
        let mut session = build(make(
            op,
            &[(DataType::Float32, &[4])],
            (DataType::Float32, &[4]),
            &[],
            false,
        ))
        .with_context(|| format!("build strict {op} nonfinite-value case"))?;
        let x = tensor(
            DataType::Float32,
            &[4],
            &[f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.0],
        )?;
        let output = session.run(&[("x0", &x)])?;
        let values = output[0].to_vec_f32();
        assert!(values[0].is_nan() && values[2].is_nan(), "{op}: {values:?}");
        assert_eq!(values[1], f32::INFINITY, "{op}");
        assert_eq!(values[3].to_bits(), (-0.0f32).to_bits(), "{op}");
    }
    check_bias_add(&build)?;
    for dtype in [
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float64,
    ] {
        for flag in [None, Some("isnan_only"), Some("isinf_only")] {
            let attrs: Vec<_> = flag
                .into_iter()
                .map(|name| (name, Attribute::Int(1)))
                .collect();
            let mut session = build(make(
                "IsAllFinite",
                &[(dtype, &[133]), (dtype, &[0]), (dtype, &[2, 1])],
                (DataType::Bool, &[]),
                &attrs,
                false,
            ))
            .with_context(|| {
                format!("build strict IsAllFinite with {dtype:?} storage and {flag:?}")
            })?;
            let empty = tensor(dtype, &[0], &[])?;
            let good = tensor(dtype, &[2, 1], &[42., -0.0])?;
            for (bad, expectation) in [
                (42., true),
                (f32::NEG_INFINITY, flag == Some("isnan_only")),
                (f32::NAN, flag == Some("isinf_only")),
            ] {
                let mut values = vec![1.; 133];
                values[132] = bad;
                let x = tensor(dtype, &[133], &values)?;
                let y = session.run(&[("x0", &x), ("x1", &empty), ("x2", &good)])?;
                assert!(y[0].shape.is_empty());
                assert_eq!(
                    y[0].as_bytes(),
                    [u8::from(expectation)],
                    "IsAllFinite {dtype:?} {flag:?}"
                );
            }
        }
    }
    println!(
        "PASS: strict QuickGelu, ScaledSiLU, BiasAdd and variadic IsAllFinite with reduced-precision rounding"
    );
    Ok(())
}

fn check_bias_add(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let tensor = elementary_contrib_tensor;
    for (dtype, midpoint) in [
        (DataType::Float32, 2f32.powi(-24)),
        (DataType::Float16, 2f32.powi(-11)),
    ] {
        let mut session = build(elementary_contrib_graph(
            "BiasAdd",
            &[(dtype, &[1, 2, 3]), (dtype, &[3]), (dtype, &[1, 2, 3])],
            (dtype, &[1, 2, 3]),
            &[],
            false,
        ))
        .with_context(|| format!("build strict BiasAdd with {dtype:?} storage"))?;
        let x = tensor(dtype, &[1, 2, 3], &[1., 2., 3., 1., 2., 3.])?;
        let bias = tensor(dtype, &[3], &[midpoint, 1., -1.])?;
        let skip = tensor(dtype, &[1, 2, 3], &[-1., 1., -2., -1., -1., 2.])?;
        let y = session
            .run(&[("x0", &x), ("x1", &bias), ("x2", &skip)])
            .with_context(|| format!("run strict BiasAdd {dtype:?}"))?;
        let expected = tensor(dtype, &[1, 2, 3], &[0., 4., 0., 0., 2., 4.])?;
        assert_eq!(y[0].as_bytes(), expected.as_bytes(), "BiasAdd {dtype:?}");
    }
    Ok(())
}

fn check_narrow_add(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let tensor = elementary_contrib_tensor;
    for (dtype, midpoint) in [
        (DataType::Float16, 2f32.powi(-11)),
        (DataType::BFloat16, 2f32.powi(-8)),
    ] {
        let rhs = [midpoint, 1., -1.];
        let right = tensor(dtype, &[1, 3], &rhs)?;
        for rows in [1, 0, 3] {
            let mut graph = Graph::new();
            graph.set_opset_import("", 13);
            let left_rows = Dim::Symbolic(graph.intern_symbol("rows"));
            let left_width = Dim::Symbolic(graph.intern_symbol("left_width"));
            let width = if rows == 0 {
                Dim::Symbolic(graph.intern_symbol("right_width"))
            } else {
                Dim::Static(3)
            };
            let a = graph.create_named_value("left", dtype, vec![left_rows, left_width]);
            let b = graph.create_named_value("right", dtype, vec![Dim::Static(1), width]);
            let output = graph.create_named_value("output", dtype, vec![Dim::Static(rows), width]);
            graph.set_inputs(vec![a, b]);
            graph.set_outputs(vec![output]);
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(a), Some(b)],
                vec![output],
            ));

            let mut session = build(graph)?;
            let lhs = &[1., -2., 4.][..rows];
            let expected: Vec<_> = lhs
                .iter()
                .flat_map(|&a| rhs.into_iter().map(move |b| a + b))
                .collect();
            let expected = tensor(dtype, &[rows, 3], &expected)?;
            for columns in [1, 3, 1] {
                let values: Vec<_> = lhs
                    .iter()
                    .flat_map(|&value| std::iter::repeat_n(value, columns))
                    .collect();
                let left = tensor(dtype, &[rows, columns], &values)?;
                let out = session.run(&[("left", &left), ("right", &right)])?;
                assert_eq!(out[0].dtype, dtype);
                assert_eq!(out[0].shape, [rows, 3]);
                assert_eq!(
                    out[0].as_bytes(),
                    expected.as_bytes(),
                    "{dtype:?} Add {rows}x{columns}"
                );
            }
            let incompatible = tensor(dtype, &[rows, 2], &vec![0.; rows * 2])?;
            let error = session
                .run(&[("left", &incompatible), ("right", &right)])
                .expect_err("incompatible narrow Add operands must fail even with an empty axis");
            assert!(format!("{error:#}").contains("broadcast"), "{error:#}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_bias_add() -> anyhow::Result<()> {
    check_bias_add(strict_test_builder()?)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_narrow_add() -> anyhow::Result<()> {
    check_narrow_add(strict_test_builder()?)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_narrow_add_refuses_unbounded_caller_output() -> anyhow::Result<()> {
    use nxrt_memory_api::{
        AllocationReleaseOutcome, DeviceAllocator, DeviceKey, HostAllocator, MemoryError,
    };
    use std::{
        ptr::NonNull,
        sync::atomic::{AtomicUsize, Ordering},
    };

    #[derive(Debug, Default)]
    struct RejectLarge {
        rejected: AtomicUsize,
    }

    impl DeviceAllocator for RejectLarge {
        fn device(&self) -> DeviceKey {
            HostAllocator.device()
        }

        fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
            if bytes > 1 << 20 {
                self.rejected.fetch_max(bytes, Ordering::Relaxed);
                return Err(MemoryError::AllocationFailed {
                    tier: "host",
                    requested: bytes as u64,
                    reason: "narrow Add test allocator refuses large requests".into(),
                });
            }
            HostAllocator.allocate(bytes, align)
        }

        unsafe fn release(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> AllocationReleaseOutcome {
            // SAFETY: every successful allocation came from this host allocator.
            unsafe { HostAllocator.release(ptr, bytes, align) }
        }
    }

    let allocator = Arc::new(RejectLarge::default());
    let cpu = Arc::new(CpuExecutionProvider::new()?.with_memory(allocator.clone())?);
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the built Drift plugin")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let provider = strict_provider_with_cpu(&path, &device, cpu.clone())?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    let columns = Dim::Symbolic(graph.intern_symbol("columns"));
    let dtype = DataType::Float16;
    let left = graph.create_named_value("left", dtype, vec![rows, Dim::Static(1)]);
    let right = graph.create_named_value("right", dtype, vec![Dim::Static(1), columns]);
    let output = graph.create_named_value("output", dtype, vec![rows, columns]);
    graph.set_inputs(vec![left, right]);
    graph.set_outputs(vec![output]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(left), Some(right)],
        vec![output],
    ));
    let error = match InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .cpu_fallback_provider(cpu)
        .build()
    {
        Ok(mut session) => {
            let bytes = vec![0; 65_536 * 2];
            let left = Tensor::from_raw(dtype, vec![65_536, 1], &bytes)?;
            let right = Tensor::from_raw(dtype, vec![1, 65_536], &bytes)?;
            session
                .run(&[("left", &left), ("right", &right)])
                .expect_err("oversized narrow Add must not run")
        }
        Err(error) => error,
    };
    assert_eq!(
        allocator.rejected.load(Ordering::Relaxed),
        0,
        "Native Session requested the oversized output before validating Add: {error:#}"
    );
    assert!(
        format!("{error:#}").contains("GetCapability claimed no nodes"),
        "{error:#}"
    );
    Ok(())
}

fn check_linear_classifier(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let label0 = i64::MIN + 123;
    let label1 = (1i64 << 40) + 9;
    let label2 = -71i64;
    for (x, coefficients, intercepts, classes, transform, expected_y, expected_z) in [
        (
            Tensor::from_raw(
                DataType::Int32,
                vec![3, 1],
                &[-2i32, 0, 2]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?,
            vec![1.0],
            vec![0.0],
            vec![label0, label1],
            "NONE",
            vec![label0, label0, label1],
            vec![3.0, -2.0, 1.0, 0.0, -1.0, 2.0],
        ),
        (
            Tensor::from_raw(DataType::Int64, vec![1], &(1i64 << 40).to_le_bytes())?,
            vec![2.0f32.powi(-40)],
            vec![0.0],
            vec![label0, label1],
            "LOGISTIC",
            vec![label1],
            vec![1.0 / (1.0 + 1.0f32.exp()), 1.0 / (1.0 + (-1.0f32).exp())],
        ),
        (
            Tensor::from_f32(&[2, 1], &[1.0, -1.0])?,
            vec![1.0, 1.0, -2.0],
            vec![0.0, 0.0, 0.0],
            vec![label0, label1, label2],
            "SOFTMAX",
            vec![label0, label2],
            {
                let e3 = 3.0f32.exp();
                vec![
                    1.0 / (2.0 + 1.0 / e3),
                    1.0 / (2.0 + 1.0 / e3),
                    1.0 / (1.0 + 2.0 * e3),
                    1.0 / (2.0 + e3),
                    1.0 / (2.0 + e3),
                    e3 / (2.0 + e3),
                ]
            },
        ),
    ] {
        let rows = if x.shape.len() == 1 { 1 } else { x.shape[0] };
        let labels_shape = vec![rows];
        let scores_shape = vec![rows, classes.len()];
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("ai.onnx.ml", 1);
        let input = graph.create_named_value("x", x.dtype, static_shape(x.shape.clone()));
        let y = graph.create_named_value("y", DataType::Int64, static_shape(labels_shape.clone()));
        let z =
            graph.create_named_value("z", DataType::Float32, static_shape(scores_shape.clone()));
        graph.add_input(input);
        graph.add_output(y);
        graph.add_output(z);
        let mut node = Node::new(NodeId(0), "LinearClassifier", vec![Some(input)], vec![y, z]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("coefficients".into(), Attribute::Floats(coefficients));
        node.attributes
            .insert("intercepts".into(), Attribute::Floats(intercepts));
        node.attributes
            .insert("classlabels_ints".into(), Attribute::Ints(classes));
        node.attributes
            .insert("post_transform".into(), Attribute::String(transform.into()));
        graph.insert_node(node);
        let actual = build(graph)?.run(&[("x", &x)])?;
        assert_eq!(actual[0].shape, labels_shape);
        assert_eq!(actual[0].to_vec_i64(), expected_y);
        assert_eq!(actual[1].shape, scores_shape);
        let scores = actual[1].to_vec_f32();
        anyhow::ensure!(
            scores
                .iter()
                .zip(&expected_z)
                .all(|(&a, &b)| (a - b).abs() < 2e-5),
            "LinearClassifier {transform} scores {scores:?} expected {expected_z:?}"
        );
        println!(
            "PASS: strict LinearClassifier {transform} {:?} input, exact INT64 labels and FP32 scores",
            x.dtype
        );
    }
    Ok(())
}

fn check_svm_regressor(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let vectors = [1.0f32, -2.0];
    let coefficients = [0.75f32, -0.25];
    let params = [0.5f32, 0.25, 3.0];
    let rho = -0.25f32;
    let input = [-1.0f32, 0.0, 2.0];
    for (kind, dtype, supports, one_class, post) in [
        ("LINEAR", DataType::Float32, false, false, "NONE"),
        ("LINEAR", DataType::Int32, true, false, "NONE"),
        ("POLY", DataType::Float32, true, false, "NONE"),
        ("RBF", DataType::Int64, true, false, "NONE"),
        ("SIGMOID", DataType::Float32, true, false, "LOGISTIC"),
        ("LINEAR", DataType::Float32, false, true, "LOGISTIC"),
    ] {
        let shape = vec![input.len(), 1];
        let x = match dtype {
            DataType::Float32 => Tensor::from_f32(&shape, &input)?,
            DataType::Int32 => Tensor::from_raw(
                dtype,
                shape.clone(),
                &input
                    .iter()
                    .flat_map(|&x| (x as i32).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            DataType::Int64 => Tensor::from_raw(
                dtype,
                shape.clone(),
                &input
                    .iter()
                    .flat_map(|&x| (x as i64).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            _ => unreachable!(),
        };
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("ai.onnx.ml", 1);
        let value = graph.create_named_value("x", dtype, static_shape(shape.clone()));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape.clone()));
        graph.add_input(value);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "SVMRegressor", vec![Some(value)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("rho".into(), Attribute::Floats(vec![rho]));
        node.attributes
            .insert("kernel_type".into(), Attribute::String(kind.into()));
        node.attributes
            .insert("post_transform".into(), Attribute::String(post.into()));
        node.attributes
            .insert("one_class".into(), Attribute::Int(i64::from(one_class)));
        node.attributes.insert(
            "coefficients".into(),
            Attribute::Floats(if supports {
                coefficients.to_vec()
            } else {
                vec![0.25]
            }),
        );
        if supports {
            node.attributes
                .insert("n_supports".into(), Attribute::Int(2));
            node.attributes.insert(
                "support_vectors".into(),
                Attribute::Floats(vectors.to_vec()),
            );
            node.attributes
                .insert("kernel_params".into(), Attribute::Floats(params.to_vec()));
        }
        graph.insert_node(node);
        let actual = build(graph)?.run(&[("x", &x)])?;
        let expected = input.map(|x| {
            let score = if supports {
                rho + vectors
                    .iter()
                    .zip(coefficients)
                    .map(|(&v, coeff)| {
                        let dot = x * v;
                        let kernel = match kind {
                            "POLY" => (params[0] * dot + params[1]).powi(3),
                            "RBF" => (-params[0] * (x - v).powi(2)).exp(),
                            "SIGMOID" => (params[0] * dot + params[1]).tanh(),
                            _ => dot,
                        };
                        kernel * coeff
                    })
                    .sum::<f32>()
            } else {
                rho + x * 0.25
            };
            if one_class {
                if score > 0.0 { 1.0 } else { -1.0 }
            } else if post == "LOGISTIC" {
                1.0 / (1.0 + (-score).exp())
            } else {
                score
            }
        });
        assert_eq!(actual[0].shape, shape);
        let actual = actual[0].to_vec_f32();
        anyhow::ensure!(
            actual
                .iter()
                .zip(expected)
                .all(|(&a, b)| (a - b).abs() < 1e-5),
            "SVMRegressor {kind} {dtype:?} produced {actual:?}, expected {expected:?}"
        );
        println!(
            "PASS: strict SVMRegressor {kind} {dtype:?}, supports={supports}, one_class={one_class}, transform={post}"
        );
    }
    Ok(())
}

fn check_svm_classifier(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let labels = [i64::MIN + 17, (1i64 << 48) + 5, -77, i64::MAX - 4];
    let graph_for = |dtype,
                     features: usize,
                     rows: usize,
                     labels: &[i64],
                     scores: usize,
                     attrs: Vec<(&str, Attribute)>| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("ai.onnx.ml", 1);
        let input = graph.create_named_value("x", dtype, static_shape([rows, features]));
        let y = graph.create_named_value("y", DataType::Int64, static_shape([rows]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([rows, scores]));
        graph.add_input(input);
        graph.add_output(y);
        graph.add_output(z);
        let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(input)], vec![y, z]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("classlabels_ints".into(), Attribute::Ints(labels.to_vec()));
        for (name, attr) in attrs {
            node.attributes.insert(name.into(), attr);
        }
        graph.insert_node(node);
        graph
    };
    {
        let x = Tensor::from_f32(&[2, 1], &[0.25, 0.5])?;
        let graph = graph_for(
            x.dtype,
            1,
            2,
            &labels[..2],
            2,
            vec![
                ("coefficients", Attribute::Floats(vec![1.0, 0.0])),
                ("rho", Attribute::Floats(vec![0.0])),
            ],
        );
        let actual = build(graph)?.run(&[("x", &x)])?;
        assert_eq!(actual[0].to_vec_i64(), labels[..2]);
        assert_eq!(actual[1].to_vec_f32(), [0.25, 0.0, 0.5, 0.0]);
        println!(
            "PASS: strict direct SVMClassifier with exact INT64 labels and positive-weight threshold"
        );
    }
    for calibrated in [false, true] {
        let x = Tensor::from_raw(
            DataType::Int64,
            vec![3, 1],
            &[-1i64, 0, 1]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let mut attrs = vec![
            ("coefficients", Attribute::Floats(vec![1.0, -1.0])),
            ("support_vectors", Attribute::Floats(vec![1.0, -1.0])),
            ("vectors_per_class", Attribute::Ints(vec![1, 1])),
            ("rho", Attribute::Floats(vec![0.0])),
        ];
        if calibrated {
            attrs.push(("prob_a", Attribute::Floats(vec![-1.0])));
            attrs.push(("prob_b", Attribute::Floats(vec![0.0])));
        }
        let graph = graph_for(x.dtype, 1, 3, &labels[..2], 2, attrs);
        let actual = build(graph)?.run(&[("x", &x)])?;
        assert_eq!(actual[0].to_vec_i64(), [labels[1], labels[1], labels[0]]);
        let scores = actual[1].to_vec_f32();
        if calibrated {
            for (&margin, pair) in [-2.0f32, 0.0, 2.0].iter().zip(scores.chunks_exact(2)) {
                let probability = 1.0 / (1.0 + (-margin).exp());
                anyhow::ensure!(
                    (pair[0] - probability).abs() < 0.004
                        && (pair[1] - (1.0 - probability)).abs() < 0.004,
                    "SVMClassifier calibrated scores {scores:?}"
                );
            }
        } else {
            assert_eq!(scores, [2.0, -2.0, 0.0, 0.0, -2.0, 2.0]);
        }
        println!(
            "PASS: strict binary support-vector SVMClassifier with calibrated={calibrated}, score sign and zero-to-second vote"
        );
    }
    {
        let x = Tensor::from_raw(
            DataType::Int32,
            vec![2, 1],
            &[-1i32, 2]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let offsets = [0.0f32, 1.0, -1.0, 0.0, 0.0, 0.0];
        let graph = graph_for(
            x.dtype,
            1,
            2,
            &labels,
            6,
            vec![
                ("coefficients", Attribute::Floats(vec![1.0; 9])),
                ("support_vectors", Attribute::Floats(vec![1.0, 2.0, -2.0])),
                ("vectors_per_class", Attribute::Ints(vec![1, 0, 1, 1])),
                ("rho", Attribute::Floats(offsets.to_vec())),
            ],
        );
        let actual = build(graph)?.run(&[("x", &x)])?;
        let mut expected_scores = Vec::new();
        let mut expected_labels = Vec::new();
        for x in [-1.0f32, 2.0] {
            let values = [x, 0.0, 2.0 * x, -2.0 * x];
            let mut votes = [0; 4];
            let mut pair = 0;
            for first in 0..4 {
                for second in first + 1..4 {
                    let score = values[first] + values[second] + offsets[pair];
                    votes[if score > 0.0 { first } else { second }] += 1;
                    expected_scores.push(score);
                    pair += 1;
                }
            }
            let winner = votes
                .iter()
                .position(|v| v == votes.iter().max().unwrap())
                .unwrap();
            expected_labels.push(labels[winner]);
        }
        assert_eq!(actual[0].to_vec_i64(), expected_labels);
        assert_eq!(actual[1].shape, [2, 6]);
        assert_eq!(actual[1].to_vec_f32(), expected_scores);
        println!(
            "PASS: strict four-class SVMClassifier pairwise score order, empty support range and vote labels"
        );
    }
    Ok(())
}

fn check_label_encoder(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let nan = f32::from_bits(0x7fc0_0001);
    let other_nan = f32::from_bits(0xffc0_0300);
    for opset in [2, 4] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        graph.set_opset_import("ai.onnx.ml", opset);
        let dim = Dim::Symbolic(graph.intern_symbol("label_count"));
        let x = graph.create_named_value("x", DataType::Float32, vec![dim]);
        let y = graph.create_named_value("y", DataType::Int64, vec![dim]);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(
            "keys_floats".into(),
            Attribute::Floats(vec![0.0, -0.0, nan, 1.0, 1.0]),
        );
        node.attributes.insert(
            "values_int64s".into(),
            Attribute::Ints(vec![i64::MAX, i64::MIN, 30, 40, 50]),
        );
        graph.insert_node(node);
        let mut session = build(graph)?;
        let values = [0.0, -0.0, nan, other_nan, 1.0, -2.0];
        let outputs = if opset == 2 {
            [i64::MAX, i64::MIN, 30, -1, 50, -1]
        } else {
            [i64::MIN, i64::MIN, 30, 30, 50, -1]
        };
        for count in [6, 3, 6] {
            let input = Tensor::from_f32(&[count], &values[..count])?;
            let result = session.run(&[("x", &input)])?;
            assert_eq!(result[0].to_vec_i64(), outputs[..count]);
        }
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    graph.set_opset_import("ai.onnx.ml", 4);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    node.attributes.insert(
        "keys_int64s".into(),
        Attribute::Ints(vec![-1, i64::MIN, i64::MAX]),
    );
    node.attributes.insert(
        "values_floats".into(),
        Attribute::Floats(vec![2.0, -0.0, other_nan]),
    );
    graph.insert_node(node);
    let mut session = build(graph)?;
    let input = Tensor::from_i64(&[4], &[i64::MAX, -1, i64::MIN, 0])?;
    let result = session.run(&[("x", &input)])?;
    let expected = [other_nan, 2.0, -0.0, -0.0];
    assert_eq!(
        result[0]
            .to_vec_f32()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        expected.map(f32::to_bits),
    );
    println!(
        "PASS: strict numeric LabelEncoder with versioned NaN/zero keys and exact output bits"
    );
    Ok(())
}

fn check_ml_features(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let session = |op: &str,
                   inputs: &[(&str, &Tensor)],
                   dtype,
                   shape: &[usize],
                   attributes: Vec<(&str, Attribute)>| {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 4);
        let inputs = inputs
            .iter()
            .map(|(name, tensor)| {
                let id = graph.create_named_value(
                    *name,
                    tensor.dtype,
                    static_shape(tensor.shape.iter().copied()),
                );
                graph.add_input(id);
                Some(id)
            })
            .collect();
        let y = graph.create_named_value("y", dtype, static_shape(shape.iter().copied()));
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, inputs, vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.extend(
            attributes
                .into_iter()
                .map(|(name, value)| (name.into(), value)),
        );
        graph.insert_node(node);
        build(graph)
    };
    let dtype = DataType::Int64;
    let data = Tensor::from_i64(&[4], &[i64::MIN, 10, i64::MAX, 20])?;
    let indices = Tensor::from_i64(&[1, 3], &[2, 0, 2])?;
    let inputs = [("x", &data), ("indices", &indices)];
    let mut gather = session("ArrayFeatureExtractor", &inputs, dtype, &[1, 3], vec![])?;
    let result = gather.run(&inputs)?;
    anyhow::ensure!(
        result[0].to_vec_i64() == [i64::MAX, i64::MIN, i64::MAX],
        "ArrayFeatureExtractor must retain exact bits and repeated indices"
    );
    let invalid = Tensor::from_i64(&[1, 3], &[2, 0, -1])?;
    let rejected = gather
        .run(&[("x", &data), ("indices", &invalid)])
        .unwrap_err()
        .to_string();
    anyhow::ensure!(
        rejected.contains("indices[2]=-1"),
        "ArrayFeatureExtractor rejection lost the invalid index: {rejected}"
    );

    let value = Tensor::from_i64(&[2, 2], &[i64::MIN, 1, 2, i64::MIN])?;
    let inputs = [("x", &value)];
    let result = session(
        "Imputer",
        &inputs,
        dtype,
        &[2, 2],
        vec![
            (
                "imputed_value_int64s",
                Attribute::Ints(vec![i64::MAX, -(1 << 42)]),
            ),
            ("replaced_value_int64", Attribute::Int(i64::MIN)),
        ],
    )?
    .run(&inputs)?;
    anyhow::ensure!(
        result[0].to_vec_i64() == [i64::MAX, 1, 2, -(1 << 42)],
        "Imputer must replace exact integer sentinels per feature"
    );

    let source = Tensor::from_f32(
        &[2, 3],
        &[f32::NAN, 1.0, -0.0, f32::NEG_INFINITY, f32::NAN, 4.0],
    )?;
    let inputs = [("x", &source)];
    let result = session(
        "Imputer",
        &inputs,
        DataType::Float32,
        &[2, 3],
        vec![
            ("imputed_value_floats", Attribute::Floats(vec![7.0])),
            (
                "replaced_value_float",
                Attribute::Float(f32::from_bits(0x7fc00012)),
            ),
        ],
    )?
    .run(&inputs)?;
    let expected = [7.0f32, 1.0, -0.0, f32::NEG_INFINITY, 7.0, 4.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result[0].as_bytes() == expected,
        "Imputer should replace NaNs while preserving signed zeros and infinities"
    );

    let a = Tensor::from_i64(&[2, 3], &[1, 2, 3, 4, 5, 6])?;
    let halfway = (1i64 << 35) + (1 << 11);
    let b = Tensor::from_i64(&[2, 1], &[halfway + 1, i64::MIN])?;
    let inputs = [("a", &a), ("b", &b)];
    let result = session(
        "FeatureVectorizer",
        &inputs,
        DataType::Float32,
        &[2, 5],
        vec![("inputdimensions", Attribute::Ints(vec![2, 3]))],
    )?
    .run(&inputs)?;
    anyhow::ensure!(
        result[0].to_vec_f32()
            == [
                1.,
                2.,
                (halfway + 1) as f32,
                0.,
                0.,
                4.,
                5.,
                i64::MIN as f32,
                0.,
                0.,
            ],
        "FeatureVectorizer must truncate and zero-pad each block: {:?}",
        result[0].to_vec_f32()
    );
    println!("PASS: strict ArrayFeatureExtractor, Imputer, and FeatureVectorizer");
    Ok(())
}

fn check_tfidf(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let wide = (1_i64 << 32) + 7;
    for (
        mode,
        dtype,
        input_shape,
        input,
        counts,
        pool,
        indexes,
        weights,
        [min_gram, max_skip],
        expected,
    ) in [
        (
            "TF",
            DataType::Int32,
            vec![12],
            vec![1, 1, 3, 3, 3, 7, 8, 6, 7, 5, 6, 8],
            vec![0, 4],
            vec![2, 3, 5, 4, 5, 6, 7, 8, 6, 7],
            vec![0, 1, 2, 3, 4, 5, 6],
            vec![],
            [2, 5],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 1.0],
        ),
        (
            "TF",
            DataType::Int64,
            vec![2, 5],
            vec![-1, 7, -1, 7, -1, wide, -1, 7, wide, -1],
            vec![0, 2],
            vec![-1, wide, -1, 7, 7, -1, -1, -1, wide, -1],
            vec![2, 7, 2, 2, 2, 9],
            vec![2.0, 4.0, 5.0, 7.0, 13.0, 2.0],
            [1, 1],
            vec![
                0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0,
                0.0, 2.0, 0.0, 2.0,
            ],
        ),
        (
            "IDF",
            DataType::Int64,
            vec![2, 5],
            vec![-1, 7, -1, 7, -1, wide, -1, 7, wide, -1],
            vec![0, 2],
            vec![-1, wide, -1, 7, 7, -1, -1, -1, wide, -1],
            vec![2, 7, 2, 2, 2, 9],
            vec![2.0, 4.0, 5.0, 7.0, 13.0, 2.0],
            [1, 1],
            vec![
                0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0,
                0.0, 4.0, 0.0, 2.0,
            ],
        ),
        (
            "TFIDF",
            DataType::Int64,
            vec![2, 5],
            vec![-1, 7, -1, 7, -1, wide, -1, 7, wide, -1],
            vec![0, 2],
            vec![-1, wide, -1, 7, 7, -1, -1, -1, wide, -1],
            vec![2, 7, 2, 2, 2, 9],
            vec![2.0, 4.0, 5.0, 7.0, 13.0, 2.0],
            [1, 1],
            vec![
                0.0, 0.0, 56.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16.0, 0.0, 0.0, 0.0,
                0.0, 8.0, 0.0, 4.0,
            ],
        ),
        (
            "IDF",
            DataType::Int32,
            vec![2],
            vec![7, -1],
            vec![0, 2],
            vec![-1, wide, -1, 7, 7, -1, -1, -1, wide, -1],
            vec![2, 7, 2, 2, 2, 9],
            vec![2.0, 4.0, 5.0, 7.0, 13.0, 2.0],
            [1, 1],
            // INT32 7 may match [7,-1] but never [wide,-1].
            vec![0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            "TFIDF",
            DataType::Int64,
            vec![1, 4],
            vec![3, 7, 5, -8],
            vec![0, 0, 0],
            vec![3, 5, -8],
            vec![0],
            vec![0.5],
            [3, i64::MAX],
            // No constant stride matches this trigram in the row.
            vec![0.0],
        ),
        (
            "TFIDF",
            DataType::Int64,
            vec![5],
            vec![3, 7, 5, 7, -8],
            vec![0, 0, 0],
            vec![3, 5, -8],
            vec![0],
            vec![0.5],
            [3, i64::MAX],
            vec![0.5],
        ),
    ] {
        let features = *indexes.iter().max().unwrap() as usize + 1;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let seq = Dim::Symbolic(graph.intern_symbol("tokens_per_document"));
        let output_shape = if input_shape.len() == 1 {
            vec![features]
        } else {
            vec![input_shape[0], features]
        };
        let token_shape = if input_shape.len() == 1 {
            vec![seq]
        } else {
            vec![Dim::Static(input_shape[0]), seq]
        };
        let tokens = graph.create_named_value("tokens", dtype, token_shape);
        let output = graph.create_named_value(
            "features",
            DataType::Float32,
            static_shape(output_shape.iter().copied()),
        );
        graph.add_input(tokens);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "TfIdfVectorizer",
            vec![Some(tokens)],
            vec![output],
        );
        node.attributes.extend([
            ("mode".into(), Attribute::String(mode.as_bytes().to_vec())),
            (
                "max_gram_length".into(),
                Attribute::Int(counts.len() as i64),
            ),
            ("min_gram_length".into(), Attribute::Int(min_gram)),
            ("max_skip_count".into(), Attribute::Int(max_skip)),
            ("ngram_counts".into(), Attribute::Ints(counts)),
            ("ngram_indexes".into(), Attribute::Ints(indexes)),
            ("pool_int64s".into(), Attribute::Ints(pool)),
        ]);
        if !weights.is_empty() {
            node.attributes
                .insert("weights".into(), Attribute::Floats(weights));
        }
        graph.insert_node(node);
        let mut session = build(graph).map_err(|error| {
            anyhow::anyhow!("build strict TfIdfVectorizer {mode} {dtype:?}: {error:#}")
        })?;
        let make_tokens = |shape: &[usize], input: &[i64]| {
            if dtype == DataType::Int64 {
                Tensor::from_i64(shape, input)
            } else {
                let bytes: Vec<_> = input
                    .iter()
                    .flat_map(|&v| (v as i32).to_le_bytes())
                    .collect();
                Tensor::from_raw(dtype, shape.to_vec(), &bytes)
            }
        };
        let mut empty_shape = input_shape.clone();
        *empty_shape.last_mut().unwrap() = 0;
        let empty_expected = vec![0.0; output_shape.iter().product()];
        for (shape, input, expected) in [
            (&input_shape, input.as_slice(), &expected),
            (&empty_shape, &[][..], &empty_expected),
            (&input_shape, input.as_slice(), &expected),
        ] {
            let tensor = make_tokens(shape, input)?;
            let actual = session.run(&[("tokens", &tensor)]).map_err(|error| {
                anyhow::anyhow!("run strict TfIdfVectorizer {mode} {dtype:?} {shape:?}: {error:#}")
            })?;
            assert_eq!(actual[0].dtype, DataType::Float32);
            assert_eq!(actual[0].shape, output_shape);
            assert_eq!(
                &actual[0].to_vec_f32(),
                expected,
                "{mode} {dtype:?} {shape:?}"
            );
        }
    }
    println!(
        "PASS: strict TfIdfVectorizer sparse numeric tokens, three weighting modes, skip distances and changing row lengths"
    );
    Ok(())
}

fn check_structural_values(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 28);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    let first = graph.create_named_value("first", DataType::Float32, static_shape([2, 2]));
    let wrapped = graph.create_named_value("wrapped", DataType::Undefined, static_shape([]));
    let has = graph.create_named_value("has", DataType::Bool, static_shape([]));
    let got = graph.create_named_value("got", DataType::Float32, static_shape([2, 2]));
    let sequence = graph.create_named_value("sequence", DataType::Float32, static_shape([]));
    let concatenated =
        graph.create_named_value("concatenated", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    for (op, input, output) in [
        ("Neg", x, first),
        ("Optional", first, wrapped),
        ("OptionalHasElement", wrapped, has),
        ("OptionalGetElement", wrapped, got),
        ("SplitToSequence", got, sequence),
        ("ConcatFromSequence", sequence, concatenated),
        ("Neg", concatenated, y),
    ] {
        let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
        if op == "ConcatFromSequence" {
            node.attributes.insert("axis".into(), Attribute::Int(0));
        }
        graph.insert_node(node);
    }
    graph.add_output(has);
    graph.add_output(y);
    let mut session = build(graph)?;
    let partitions = session
        .graph()
        .nodes()
        .values()
        .filter(|node| node.op_type == "NativePluginFused")
        .count();
    anyhow::ensure!(
        partitions == 2,
        "expected GPU partitions on both sides of native containers, got {partitions}"
    );
    let input = Tensor::from_f32(&[2, 2], &[-5.0, 3.0, 1.5, -2.0])?;
    let output = session.run(&[("x", &input)])?;
    anyhow::ensure!(output[0].as_bytes() == &[1]);
    anyhow::ensure!(output[1].as_bytes() == input.as_bytes());
    println!("PASS: strict GPU tensor operations across native optional and sequence values");
    Ok(())
}

fn check_control_flow(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let value = |graph: &mut Graph, name, dtype, shape: &[usize]| {
        graph.create_named_value(name, dtype, static_shape(shape.iter().copied()))
    };

    // An intermediate condition selects a branch with alternate result
    // geometry. Both branches use runtime captures, and Add also uses an
    // immutable lexical capture from the enclosing graph.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let lhs = value(&mut graph, "lhs", DataType::Float32, &[]);
    let rhs = value(&mut graph, "rhs", DataType::Float32, &[]);
    let data = value(&mut graph, "data", DataType::Float32, &[2]);
    let factor = value(&mut graph, "factor", DataType::Float32, &[2]);
    let sequence_index = value(&mut graph, "sequence_index", DataType::Int64, &[]);
    for input in [lhs, rhs, data, factor, sequence_index] {
        graph.add_input(input);
    }
    let offset = value(&mut graph, "offset", DataType::Float32, &[2]);
    graph.set_initializer(
        offset,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [1.0f32, 2.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))),
    );
    let condition = value(&mut graph, "condition", DataType::Bool, &[]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Less",
        vec![Some(lhs), Some(rhs)],
        vec![condition],
    ));
    let output_dim = Dim::Symbolic(graph.intern_symbol("branch_output_length"));
    let output = graph.create_named_value("output", DataType::Float32, vec![output_dim]);
    graph.add_output(output);
    let branch = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for is_then in [true, false] {
        let mut body = Graph::new();
        let data = value(&mut body, "data", DataType::Float32, &[2]);
        let result = if is_then {
            let factor = value(&mut body, "factor", DataType::Float32, &[2]);
            let offset = value(&mut body, "offset", DataType::Float32, &[2]);
            let sum = value(&mut body, "sum", DataType::Float32, &[2]);
            let result = value(&mut body, "result", DataType::Float32, &[2]);
            body.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(data), Some(offset)],
                vec![sum],
            ));
            body.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(sum), Some(factor)],
                vec![result],
            ));
            result
        } else {
            // The nested body must resolve "factor" to this initializer,
            // rather than the runtime input with the same name one scope up.
            let factor = value(&mut body, "factor", DataType::Float32, &[2]);
            body.set_initializer(
                factor,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![2],
                    [9.0f32, 10.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                ))),
            );
            let condition = value(&mut body, "condition", DataType::Bool, &[]);
            let result = value(&mut body, "result", DataType::Float32, &[4]);
            let inner = body.insert_node(Node::new(
                NodeId(0),
                "If",
                vec![Some(condition)],
                vec![result],
            ));
            for name in ["then_branch", "else_branch"] {
                let mut leaf = Graph::new();
                let data = value(&mut leaf, "data", DataType::Float32, &[2]);
                let factor = value(&mut leaf, "factor", DataType::Float32, &[2]);
                let sequence = leaf.create_value(DataType::Undefined, vec![]);
                let index = value(&mut leaf, "sequence_index", DataType::Int64, &[]);
                leaf.insert_node(Node::new(
                    NodeId(0),
                    "SequenceConstruct",
                    vec![Some(data), Some(factor)],
                    vec![sequence],
                ));
                let selected = value(&mut leaf, "selected", DataType::Float32, &[2]);
                leaf.insert_node(Node::new(
                    NodeId(0),
                    "SequenceAt",
                    vec![Some(sequence), Some(index)],
                    vec![selected],
                ));
                let output = value(&mut leaf, "output", DataType::Float32, &[4]);
                let mut concat = Node::new(
                    NodeId(0),
                    "Concat",
                    vec![Some(data), Some(selected)],
                    vec![output],
                );
                concat.attributes.insert("axis".into(), Attribute::Int(0));
                leaf.insert_node(concat);
                leaf.add_output(output);
                body.set_subgraph(inner, name, leaf);
            }
            result
        };
        let wrapped = body.create_value(DataType::Undefined, vec![]);
        body.insert_node(Node::new(
            NodeId(0),
            "Optional",
            vec![Some(result)],
            vec![wrapped],
        ));
        let unwrapped = value(
            &mut body,
            "unwrapped",
            DataType::Float32,
            &[if is_then { 2 } else { 4 }],
        );
        body.insert_node(Node::new(
            NodeId(0),
            "OptionalGetElement",
            vec![Some(wrapped)],
            vec![unwrapped],
        ));
        body.add_output(unwrapped);
        graph.set_subgraph(
            branch,
            if is_then {
                "then_branch"
            } else {
                "else_branch"
            },
            body,
        );
    }
    let mut session = build(graph).map_err(|e| anyhow::anyhow!("build strict Drift If: {e:#}"))?;
    let rhs = Tensor::from_f32(&[], &[0.0])?;
    let data = Tensor::from_f32(&[2], &[-3.0, 4.0])?;
    let factor = Tensor::from_f32(&[2], &[2.0, 3.0])?;
    for (lhs, sequence_index, expected) in [
        (-1.0, 1, vec![-4.0, 18.0]),
        (1.0, 1, vec![-3.0, 4.0, 9.0, 10.0]),
        (1.0, 0, vec![-3.0, 4.0, -3.0, 4.0]),
        (-1.0, 1, vec![-4.0, 18.0]),
    ] {
        let lhs = Tensor::from_f32(&[], &[lhs])?;
        let sequence_index = Tensor::from_i64(&[], &[sequence_index])?;
        let got = session.run(&[
            ("lhs", &lhs),
            ("rhs", &rhs),
            ("data", &data),
            ("factor", &factor),
            ("sequence_index", &sequence_index),
        ])?;
        assert_eq!(got[0].shape, [expected.len()]);
        assert_eq!(got[0].to_vec_f32(), expected);
    }

    // Loop state and scan outputs reflect the actual number of body calls:
    // runtime trip count bounds execution while a GPU comparison stops early.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let trip = value(&mut graph, "trip", DataType::Int64, &[]);
    let condition = value(&mut graph, "condition", DataType::Bool, &[]);
    let initial = value(&mut graph, "initial", DataType::Float32, &[]);
    let threshold = value(&mut graph, "threshold", DataType::Float32, &[]);
    let one = value(&mut graph, "one", DataType::Float32, &[]);
    graph.set_initializer(
        one,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            1.0f32.to_le_bytes().to_vec(),
        ))),
    );
    for input in [trip, condition, initial, threshold] {
        graph.add_input(input);
    }
    let final_state = value(&mut graph, "final_state", DataType::Float32, &[]);
    let length = Dim::Symbolic(graph.intern_symbol("iterations"));
    let scan_result = graph.create_named_value("scan_result", DataType::Float32, vec![length]);
    graph.add_output(final_state);
    graph.add_output(scan_result);
    let owner = graph.insert_node(Node::new(
        NodeId(0),
        "Loop",
        vec![Some(trip), Some(condition), Some(initial)],
        vec![final_state, scan_result],
    ));
    let mut body = Graph::new();
    let iteration = value(&mut body, "iteration", DataType::Int64, &[]);
    let incoming_condition = value(&mut body, "incoming_condition", DataType::Bool, &[]);
    let previous = value(&mut body, "previous", DataType::Float32, &[]);
    for input in [iteration, incoming_condition, previous] {
        body.add_input(input);
    }
    let threshold = value(&mut body, "threshold", DataType::Float32, &[]);
    let one = value(&mut body, "one", DataType::Float32, &[]);
    let current = value(&mut body, "current", DataType::Float32, &[]);
    let continue_loop = value(&mut body, "continue_loop", DataType::Bool, &[]);
    let scan = value(&mut body, "scan", DataType::Float32, &[]);
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(previous), Some(one)],
        vec![current],
    ));
    body.insert_node(Node::new(
        NodeId(0),
        "Less",
        vec![Some(current), Some(threshold)],
        vec![continue_loop],
    ));
    body.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(current), Some(current)],
        vec![scan],
    ));
    for result in [continue_loop, current, scan] {
        body.add_output(result);
    }
    graph.set_subgraph(owner, "body", body);
    let mut session =
        build(graph).map_err(|e| anyhow::anyhow!("build strict Drift Loop: {e:#}"))?;
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1])?;
    let initial = Tensor::from_f32(&[], &[0.0])?;
    let threshold = Tensor::from_f32(&[], &[3.0])?;
    for (trip, expected_state, expected_scan) in [
        (10, 3.0, vec![1.0, 4.0, 9.0]),
        (2, 2.0, vec![1.0, 4.0]),
        (0, 0.0, vec![]),
    ] {
        let trip = Tensor::from_i64(&[], &[trip])?;
        let got = session.run(&[
            ("trip", &trip),
            ("condition", &condition),
            ("initial", &initial),
            ("threshold", &threshold),
        ])?;
        assert_eq!(got[0].to_vec_f32(), [expected_state]);
        assert_eq!(got[1].shape, [expected_scan.len()]);
        assert_eq!(got[1].to_vec_f32(), expected_scan);
    }

    // Scan advances along a nonleading axis in reverse; output direction is
    // independent of input direction, and a zero-axis input returns no steps.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let state = value(&mut graph, "state", DataType::Float32, &[2]);
    let length = Dim::Symbolic(graph.intern_symbol("scan_length"));
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Static(2), length]);
    graph.add_input(state);
    graph.add_input(input);
    let final_state = value(&mut graph, "final_state", DataType::Float32, &[2]);
    let trace = graph.create_named_value("trace", DataType::Float32, vec![Dim::Static(2), length]);
    graph.add_output(final_state);
    graph.add_output(trace);
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(state), Some(input)],
        vec![final_state, trace],
    );
    scan.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(1));
    for name in [
        "scan_input_axes",
        "scan_input_directions",
        "scan_output_axes",
        "scan_output_directions",
    ] {
        scan.attributes
            .insert(name.into(), Attribute::Ints(vec![1]));
    }
    let owner = graph.insert_node(scan);
    let mut body = Graph::new();
    let previous = value(&mut body, "previous", DataType::Float32, &[2]);
    let item = value(&mut body, "item", DataType::Float32, &[2]);
    body.add_input(previous);
    body.add_input(item);
    let current = value(&mut body, "current", DataType::Float32, &[2]);
    let snapshot = value(&mut body, "snapshot", DataType::Float32, &[2]);
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(previous), Some(item)],
        vec![current],
    ));
    body.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(current)],
        vec![snapshot],
    ));
    body.add_output(current);
    body.add_output(snapshot);
    graph.set_subgraph(owner, "body", body);
    let mut session =
        build(graph).map_err(|e| anyhow::anyhow!("build strict Drift Scan: {e:#}"))?;
    let state = Tensor::from_f32(&[2], &[0.0, 0.0])?;
    for (count, samples, expected_state, expected_scan) in [
        (
            3,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [6.0, 15.0],
            vec![6.0, 5.0, 3.0, 15.0, 11.0, 6.0],
        ),
        (0, vec![], [0.0, 0.0], vec![]),
    ] {
        let input = Tensor::from_f32(&[2, count], &samples)?;
        let got = session.run(&[("state", &state), ("input", &input)])?;
        assert_eq!(got[0].to_vec_f32(), expected_state);
        assert_eq!(got[1].shape, [2, count]);
        assert_eq!(got[1].to_vec_f32(), expected_scan);
    }
    println!("PASS: strict Drift If, Loop and Scan with native control flow and GPU tensor bodies");
    Ok(())
}

fn check_unique(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, Kernel, TensorView, resources::KernelExecutionContext};
    use nxrt_ep_ops::unique::UniqueFactory;
    for (dtype, shape, axis, sorted, omit_indices, data) in [
        (
            DataType::Float32,
            vec![7],
            None,
            true,
            false,
            [
                0x40000000u32,
                0x7fc01234,
                0x80000000,
                0,
                0x7fc01235,
                0x3f800000,
                0x40000000,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        ),
        (
            DataType::Float16,
            vec![5],
            None,
            false,
            true,
            [0x3c00u16, 0x7e09, 0x8000, 0, 0x3c00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        ),
        (
            DataType::Uint8,
            vec![2, 2, 3],
            Some(-1),
            false,
            true,
            vec![2, 2, 1, 4, 4, 3, 6, 6, 5, 8, 8, 7],
        ),
        (
            DataType::Int64,
            vec![2, 2, 3],
            Some(1),
            true,
            false,
            [9i64, 6, i64::MIN, 2, 3, 4, 9, 6, i64::MIN, 2, 3, 4]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ),
        (
            DataType::Uint8,
            vec![2, 3, 0],
            Some(1),
            true,
            true,
            Vec::new(),
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 11);
        let n = Dim::Symbolic(graph.intern_symbol("unique_groups"));
        let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        graph.add_input(x);
        let mut value_shape = static_shape(shape.iter().copied());
        let normalized_axis = axis.map(|axis| {
            if axis < 0 {
                axis + shape.len() as i64
            } else {
                axis
            }
        });
        if let Some(axis) = normalized_axis {
            value_shape[axis as usize] = n;
        } else {
            value_shape = vec![n];
        }
        let inverse_extent =
            normalized_axis.map_or_else(|| shape.iter().product(), |axis| shape[axis as usize]);
        let mut outputs = Vec::new();
        for (name, dtype, dims) in [
            ("values", dtype, value_shape),
            ("indices", DataType::Int64, vec![n]),
            (
                "inverse",
                DataType::Int64,
                vec![Dim::Static(inverse_extent)],
            ),
            ("counts", DataType::Int64, vec![n]),
        ] {
            if name == "indices" && omit_indices {
                outputs.push(None);
            } else {
                let port = graph.create_named_value(name, dtype, dims);
                graph.add_output(port);
                outputs.push(Some(port));
            }
        }
        let mut node = Node::new_with_output_slots(NodeId(0), "Unique", vec![Some(x)], outputs);
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        node.attributes
            .insert("sorted".into(), Attribute::Int(i64::from(sorted)));
        let reference = UniqueFactory.parse(&node, 11)?;
        graph.insert_node(node);
        let mut session = build(graph).map_err(|error| {
            anyhow::anyhow!("build Drift Unique {dtype:?} axis={axis:?}: {error:#}")
        })?;
        let tensor = Tensor::from_raw(dtype, shape.clone(), &data)?;
        let zero_bytes = vec![0; data.len()];
        let zeros = Tensor::from_raw(dtype, shape.clone(), &zero_bytes)?;
        for input in [&tensor, &zeros, &tensor] {
            let strides = nxrt_ir::compute_contiguous_strides(&shape)?;
            let view = TensorView::new(
                DevicePtr(input.as_bytes().as_ptr().cast()),
                dtype,
                &shape,
                &strides,
                nxrt_ir::DeviceId::cpu(),
            );
            let expected: Vec<_> = reference
                .execute_kernel_sized(
                    &[view],
                    &[true, !omit_indices, true, true],
                    KernelExecutionContext::new(None, None),
                )?
                .into_iter()
                .flatten()
                .collect();
            let actual = session.run(&[("x", input)]).map_err(|error| {
                anyhow::anyhow!("run Drift Unique {dtype:?} axis={axis:?}: {error:#}")
            })?;
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!(actual.shape, expected.shape, "{dtype:?} axis={axis:?}");
                assert_eq!(
                    actual.as_bytes(),
                    expected.bytes.as_ref(),
                    "{dtype:?} axis={axis:?}"
                );
            }
        }
    }
    println!(
        "PASS: strict Unique flattened and axis grouping, optional INT64 metadata, packed words and runtime group counts"
    );
    Ok(())
}

fn check_non_max_suppression(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    const BOXES: usize = 67;
    for (opset, center) in [(10, false), (11, true)] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let mut ports = Vec::new();
        for (name, dtype, shape) in [
            ("boxes", DataType::Float32, vec![2, BOXES, 4]),
            ("scores", DataType::Float32, vec![2, 2, BOXES]),
            ("limit", DataType::Int64, vec![]),
            ("iou", DataType::Float32, vec![]),
            ("score", DataType::Float32, vec![]),
        ] {
            let port = graph.create_named_value(name, dtype, static_shape(shape));
            graph.add_input(port);
            ports.push(Some(port));
        }
        let selected = Dim::Symbolic(graph.intern_symbol("selected"));
        let output =
            graph.create_named_value("output", DataType::Int64, vec![selected, Dim::Static(3)]);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "NonMaxSuppression", ports, vec![output]);
        node.attributes
            .insert("center_point_box".into(), Attribute::Int(i64::from(center)));
        graph.insert_node(node);
        let mut reference = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph.clone())?;
        let mut boxes = Vec::new();
        let mut scores = Vec::new();
        for batch in 0..2 {
            for i in 0..BOXES {
                // Cross the packed-mask word and tile boundaries with repeated, overlapping
                // and disjoint boxes. Some overlaps have IoU exactly 1/2.
                let x = if i < 3 {
                    0.0
                } else {
                    ((i - 3) % 27) as f32 * 6.0 + 8.0
                };
                let y = batch as f32 * 5.0;
                let w = if i % 3 == 0 { 1.0 } else { 2.0 };
                boxes.extend(if center {
                    [x + w * 0.5, y + 1.0, w, 2.0]
                } else {
                    [y + 2.0, x, y, x + w]
                });
            }
            for class in 0..2 {
                scores.extend((0..BOXES).map(|i| {
                    if i == 3 {
                        f32::NAN
                    } else if i < 3 {
                        1.0
                    } else if class == 0 {
                        0.75
                    } else {
                        (i % 5) as f32 * 0.25
                    }
                }));
            }
        }
        let boxes = Tensor::from_f32(&[2, BOXES, 4], &boxes)?;
        let scores = Tensor::from_f32(&[2, 2, BOXES], &scores)?;
        for (limit, threshold, score_threshold) in [
            (67, 0.5, 0.25),
            (67, 1.0, 0.0),
            (2, 0.0, 0.0),
            (0, 0.5, 0.25),
            (67, 0.5, 0.25),
        ] {
            let limit = Tensor::from_i64(&[], &[limit])?;
            let iou = Tensor::from_f32(&[], &[threshold])?;
            let score = Tensor::from_f32(&[], &[score_threshold])?;
            let feeds = [
                ("boxes", &boxes),
                ("scores", &scores),
                ("limit", &limit),
                ("iou", &iou),
                ("score", &score),
            ];
            let expected = reference.run(&feeds)?;
            let actual = session.run(&feeds)?;
            assert_eq!(
                actual[0].shape, expected[0].shape,
                "center={center}, IoU={threshold}"
            );
            assert_eq!(
                actual[0].as_bytes(),
                expected[0].as_bytes(),
                "center={center}, IoU={threshold}"
            );
        }
        let limit = Tensor::from_i64(&[], &[-1])?;
        let zero = Tensor::from_f32(&[], &[0.0])?;
        let error = build(graph)?
            .run(&[
                ("boxes", &boxes),
                ("scores", &scores),
                ("limit", &limit),
                ("iou", &zero),
                ("score", &zero),
            ])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("max_output_boxes_per_class must be nonnegative"),
            "{error:#}"
        );
    }
    println!(
        "PASS: strict NonMaxSuppression tiled overlap, stable score ties, both coordinate modes and runtime limits"
    );
    Ok(())
}

fn check_image_decoder(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use image::{
        DynamicImage, ExtendedColorType, ImageEncoder as _, ImageFormat, RgbImage,
        codecs::png::PngEncoder,
    };

    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(
        &[0, 0, 255, 255, 255, 255],
        1,
        2,
        ExtendedColorType::Rgb8,
    )?;
    let ppm = b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00";
    // Lossless 2x1 RGB JP2 generated by FFmpeg's reversible JPEG 2000 encoder.
    let jp2 = include_bytes!("fixtures/red-green.jp2");
    // The JP2 fixtures contain two lossless samples encoded with opj_compress
    // (-n 1 -mct 0, planar UINT8 input) and colr set to sYCC, CMYK or YCCK.
    // The ICC fixture attaches a generated sRGB profile to red-green.jp2.
    // The CMYK/YCCK goldens were independently checked with Little CMS.
    let color_fixtures: [(&[u8], [u8; 6], [u8; 2]); 4] = [
        (
            include_bytes!("fixtures/color-sycc.jp2"),
            [254, 0, 0, 0, 255, 1],
            [76, 150],
        ),
        (
            include_bytes!("fixtures/color-cmyk.jp2"),
            [255, 255, 255, 0, 174, 239],
            [255, 129],
        ),
        (
            include_bytes!("fixtures/color-ycck.jp2"),
            [255, 255, 255, 35, 31, 32],
            [255, 32],
        ),
        (
            include_bytes!("fixtures/color-srgb-icc.jp2"),
            [255, 0, 0, 0, 255, 0],
            [76, 150],
        ),
    ];
    // The per-thousand BT.601 coefficients would round this blue to 29.
    let gray_rounding = b"P6\n1 1\n255\n\x00\x00\xfa";

    let mut jpeg = std::io::Cursor::new(Vec::new());
    let gray = DynamicImage::ImageLuma8(image::GrayImage::from_pixel(2, 1, image::Luma([128])));
    gray.write_to(&mut jpeg, ImageFormat::Jpeg)?;
    let jpeg = jpeg.into_inner();
    let rgb =
        DynamicImage::ImageRgb8(RgbImage::from_raw(2, 1, vec![255, 0, 0, 0, 255, 0]).unwrap());
    let mut fixtures = Vec::new();
    for format in [ImageFormat::Bmp, ImageFormat::Tiff, ImageFormat::WebP] {
        let mut encoded = std::io::Cursor::new(Vec::new());
        rgb.write_to(&mut encoded, format)?;
        fixtures.push(encoded.into_inner());
    }
    for (format, expected_ppm, expected_png) in [
        (
            None,
            vec![255, 0, 0, 0, 255, 0],
            vec![0, 0, 255, 255, 255, 255],
        ),
        (
            Some("BGR"),
            vec![0, 0, 255, 0, 255, 0],
            vec![255, 0, 0, 255, 255, 255],
        ),
        (Some("Grayscale"), vec![76, 150], vec![29, 255]),
    ] {
        let channels = if format == Some("Grayscale") { 1 } else { 3 };
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 20);
        let length = Dim::Symbolic(graph.intern_symbol("encoded_len"));
        let width = Dim::Symbolic(graph.intern_symbol("image_width"));
        let height = Dim::Symbolic(graph.intern_symbol("image_height"));
        let input = graph.create_named_value("encoded", DataType::Uint8, vec![length]);
        let output = graph.create_named_value(
            "image",
            DataType::Uint8,
            vec![height, width, Dim::Static(channels)],
        );
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "ImageDecoder", vec![Some(input)], vec![output]);
        if let Some(format) = format {
            node.attributes
                .insert("pixel_format".into(), Attribute::String(format.into()));
        }
        graph.insert_node(node);

        let mut session = build(graph.clone())?;
        let cases = [
            (ppm.as_slice(), [1, 2, channels], expected_ppm.as_slice()),
            (jp2.as_slice(), [1, 2, channels], expected_ppm.as_slice()),
            (png.as_slice(), [2, 1, channels], expected_png.as_slice()),
            (b"not an image".as_slice(), [0, 0, channels], [].as_slice()),
            (b"".as_slice(), [0, 0, channels], [].as_slice()),
        ];
        let gray_pixels = vec![128; 2 * channels];
        for (encoded, shape, pixels) in cases
            .into_iter()
            .chain([(jpeg.as_slice(), [1, 2, channels], gray_pixels.as_slice())])
            .chain(fixtures.iter().map(|encoded| {
                (
                    encoded.as_slice(),
                    [1, 2, channels],
                    expected_ppm.as_slice(),
                )
            }))
        {
            let input = Tensor::from_raw(DataType::Uint8, vec![encoded.len()], encoded)?;
            let output = session.run(&[("encoded", &input)])?;
            assert_eq!(output[0].dtype, DataType::Uint8);
            assert_eq!(output[0].shape, shape);
            assert_eq!(output[0].as_bytes(), pixels);
        }

        for (encoded, rgb, gray) in color_fixtures {
            let exact = match format {
                Some("Grayscale") => gray.to_vec(),
                Some("BGR") => vec![rgb[2], rgb[1], rgb[0], rgb[5], rgb[4], rgb[3]],
                _ => rgb.to_vec(),
            };
            let input = Tensor::from_raw(DataType::Uint8, vec![encoded.len()], encoded)?;
            let output = session.run(&[("encoded", &input)])?;
            assert_eq!(output[0].shape, [1, 2, channels]);
            assert_eq!(output[0].as_bytes(), exact);
        }
        let input = Tensor::from_raw(DataType::Uint8, vec![gray_rounding.len()], gray_rounding)?;
        let output = session.run(&[("encoded", &input)])?;
        let expected: &[u8] = match format {
            Some("Grayscale") => &[28],
            Some("BGR") => &[250, 0, 0],
            _ => &[0, 0, 250],
        };
        assert_eq!(output[0].shape, [1, 1, channels]);
        assert_eq!(output[0].as_bytes(), expected);

        if format.is_none() {
            let mut oversized_profile = jp2.to_vec();
            let header = oversized_profile
                .windows(4)
                .position(|x| x == b"jp2h")
                .unwrap()
                - 4;
            let color = oversized_profile
                .windows(4)
                .position(|x| x == b"colr")
                .unwrap()
                - 4;
            let original =
                u32::from_be_bytes(oversized_profile[color..color + 4].try_into().unwrap());
            let header_size =
                u32::from_be_bytes(oversized_profile[header..header + 4].try_into().unwrap());
            let profile_bytes = 1024 * 1024 + 1;
            let size = 11 + profile_bytes as u32;
            let mut replacement = size.to_be_bytes().to_vec();
            replacement.extend_from_slice(b"colr\x02\x00\x00");
            replacement.resize(size as usize, 0);
            oversized_profile[header..header + 4]
                .copy_from_slice(&(header_size - original + size).to_be_bytes());
            oversized_profile.splice(color..color + original as usize, replacement);
            let input = Tensor::from_raw(
                DataType::Uint8,
                vec![oversized_profile.len()],
                &oversized_profile,
            )?;
            let mut profile_session = build(graph)?;
            let error = profile_session.run(&[("encoded", &input)]).unwrap_err();
            assert!(
                format!("{error:#}").contains("ICC profile has 1048577 bytes"),
                "{error:#}"
            );
        }

        let oversized = b"P6\n8192 8192\n255\n";
        let input = Tensor::from_raw(DataType::Uint8, vec![oversized.len()], oversized)?;
        let error = session.run(&[("encoded", &input)]).unwrap_err();
        assert!(format!("{error:#}").contains("decode budget"), "{error:#}");
    }
    println!(
        "PASS: strict ImageDecoder runtime HWC, JP2 sYCC/CMYK/YCCK/ICC, grayscale rounding, malformed streams and limits"
    );
    Ok(())
}

fn check_nonzero(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let make = |dtype, rank: usize| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let dims = (0..rank)
            .map(|axis| Dim::Symbolic(graph.intern_symbol(&format!("nonzero_axis_{axis}"))))
            .collect();
        let input = graph.create_named_value("x", dtype, dims);
        let nnz = Dim::Symbolic(graph.intern_symbol("nnz"));
        let output =
            graph.create_named_value("output", DataType::Int64, vec![Dim::Static(rank), nnz]);
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(input)],
            vec![output],
        ));
        graph
    };

    let mut session = build(make(DataType::Float32, 3))?;
    for (shape, input, coords) in [
        (
            [2, 1, 3],
            vec![0., 3., -0., f32::NAN, 0., f32::from_bits(1)],
            vec![0, 1, 1, 0, 0, 0, 1, 0, 2],
        ),
        (
            [1, 2, 3],
            vec![0., 3., -0., f32::NAN, 0., 5.],
            vec![0, 0, 0, 0, 1, 1, 1, 0, 2],
        ),
        ([2, 1, 3], vec![-0.; 6], vec![]),
        ([0, 2, 3], vec![], vec![]),
    ] {
        let input = Tensor::from_f32(&shape, &input)?;
        let actual = session.run(&[("x", &input)])?;
        assert_eq!(actual[0].shape, [3, coords.len() / 3]);
        assert_eq!(actual[0].to_vec_i64(), coords);
    }

    for (dtype, bytes, nnz) in [
        (DataType::Bool, vec![0, 1, 1, 0], vec![1, 2]),
        (
            DataType::Float16,
            [0u16, 0x8000, 1, 0x7e00]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            vec![2, 3],
        ),
        (
            DataType::BFloat16,
            [0u16, 0x8000, 1, 0x7fc0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            vec![2, 3],
        ),
        (
            DataType::Float64,
            [0u64, 0x8000000000000000, 1, 0x7ff8000000000000]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
            vec![2, 3],
        ),
        (
            DataType::Int64,
            [0i64, i64::MIN, 1, 0]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
            vec![1, 2],
        ),
        (
            DataType::Complex64,
            [0u32, 0x80000000, 0, 1, 0x80000000, 0, 0x7fc00000, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            vec![1, 3],
        ),
    ] {
        let mut session = build(make(dtype, 1))?;
        let input = Tensor::from_raw(dtype, vec![4], &bytes)?;
        let actual = session.run(&[("x", &input)])?;
        assert_eq!(actual[0].shape, [1, 2]);
        assert_eq!(actual[0].to_vec_i64(), nnz, "{dtype:?}");
    }

    let mut scalar = build(make(DataType::Float32, 0))?;
    for (value, nnz) in [(-0.0, 0), (1.0, 1)] {
        let input = Tensor::from_f32(&[], &[value])?;
        let actual = scalar.run(&[("x", &input)])?;
        assert_eq!(actual[0].shape, [0, nnz]);
        assert!(actual[0].as_bytes().is_empty());
    }
    println!(
        "PASS: strict NonZero dynamic axis-major INT64 coordinates, exact zero classification, scalars and empty input"
    );
    Ok(())
}

fn check_max_unpool(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (dtype, opset, explicit, elements, bytes) in [
        (
            DataType::Float32,
            9,
            false,
            3,
            [0x3f800000u32, 0x7fc12345, 0x80000000]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        ),
        (
            DataType::Float16,
            11,
            true,
            3,
            [0x3c00u16, 0x7e07, 0x8000]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        ),
        (
            DataType::BFloat16,
            22,
            true,
            3,
            [0x3f80u16, 0x7fc7, 0x8000]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        ),
        (
            DataType::Float64,
            22,
            true,
            3,
            [
                0x3ff0000000000000u64,
                0x7ff8000000001234,
                0x8000000000000000,
            ]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect(),
        ),
        (DataType::Float16, 22, true, 0, Vec::new()),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let shape = [1, 1, elements];
        let x = graph.create_named_value("x", dtype, static_shape(shape));
        let indices = graph.create_named_value("indices", DataType::Int64, static_shape(shape));
        graph.add_input(x);
        graph.add_input(indices);
        let mut inputs = vec![Some(x), Some(indices)];
        if explicit {
            let output_shape =
                graph.create_named_value("output_shape", DataType::Int64, static_shape([3]));
            graph.add_input(output_shape);
            inputs.push(Some(output_shape));
        }
        let spatial = Dim::Symbolic(graph.intern_symbol("unpooled_length"));
        let output = graph.create_named_value(
            "output",
            dtype,
            vec![Dim::Static(1), Dim::Static(1), spatial],
        );
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "MaxUnpool", inputs, vec![output]);
        node.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![3]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![2]));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 0]));
        graph.insert_node(node);
        let mut cpu = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph.clone())?;
        let x = Tensor::from_raw(dtype, shape.to_vec(), &bytes)?;
        let indices = Tensor::from_i64(&shape, &[1, 1, 4][..elements])?;
        let extents: &[i64] = if explicit { &[5, 8, 5] } else { &[7] };
        for &extent in extents {
            let output_shape = Tensor::from_i64(&[3], &[1, 1, extent])?;
            let mut feeds = vec![("x", &x), ("indices", &indices)];
            if explicit {
                feeds.push(("output_shape", &output_shape));
            }
            let expected = cpu.run(&feeds)?;
            let actual = session.run(&feeds)?;
            assert_eq!(actual[0].shape, [1, 1, extent as usize]);
            assert_eq!(
                actual[0].as_bytes(),
                expected[0].as_bytes(),
                "{dtype:?} extent {extent}"
            );
        }
        if opset == 9 {
            let invalid = Tensor::from_i64(&shape, &[1, 7, 0])?;
            let error = build(graph)?
                .run(&[("x", &x), ("indices", &invalid)])
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("I[1]=7 is outside [0, 7)"),
                "{error:#}"
            );
        }
    }
    println!(
        "PASS: strict MaxUnpool runtime output shape, repeated and invalid flat indices, empty input, and exact FP16 BF16 FP32 FP64 bytes"
    );
    Ok(())
}

fn check_max_roi_pool(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (opset, shape) in [(1, [2, 2, 4, 5]), (22, [2, 2, 0, 5])] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let n = Dim::Symbolic(graph.intern_symbol("num_rois"));
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let rois = graph.create_named_value("rois", DataType::Float32, vec![n, Dim::Static(5)]);
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            vec![n, Dim::Static(2), Dim::Static(2), Dim::Static(3)],
        );
        graph.add_input(x);
        graph.add_input(rois);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "MaxRoiPool",
            vec![Some(x), Some(rois)],
            vec![output],
        );
        node.attributes
            .insert("pooled_shape".into(), Attribute::Ints(vec![2, 3]));
        node.attributes
            .insert("spatial_scale".into(), Attribute::Float(0.5));
        graph.insert_node(node);
        let mut reference = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph.clone())?;
        let data: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|index| {
                if index >= shape[2] * shape[3] * 3 {
                    f32::NAN
                } else {
                    -((index * 7 % 29) as f32) - 1.0
                }
            })
            .collect();
        let x = Tensor::from_f32(&shape, &data)?;
        let boxes = [
            1.,
            -1.,
            -1.,
            7.,
            5.,
            0.,
            11.,
            12.,
            14.,
            18.,
            0.,
            5.,
            3.,
            1.,
            1.,
            1.,
            -4294967296.,
            -2.,
            4294967040.,
            6.,
        ];
        for count in [4, 1, 0, 4] {
            let rois = Tensor::from_f32(&[count, 5], &boxes[..count * 5])?;
            let feeds = [("x", &x), ("rois", &rois)];
            let expected = reference.run(&feeds)?;
            let actual = session.run(&feeds)?;
            assert_eq!(actual[0].shape, [count, 2, 2, 3]);
            assert_eq!(actual[0].to_vec_f32(), expected[0].to_vec_f32());
        }
        if opset == 1 {
            let rois = Tensor::from_f32(&[1, 5], &[0.5, 0., 0., 1., 1.])?;
            let error = build(graph)?
                .run(&[("x", &x), ("rois", &rois)])
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("batch_id 0.5 must be an integer"),
                "{error:#}"
            );
        }
    }
    println!(
        "PASS: strict MaxRoiPool exact clipped bins, dynamic ROIs, empty planes, negative maxima, and invalid batch IDs"
    );
    Ok(())
}

fn check_roi_align(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (opset, mode, ratio, half_pixel, feature_shape) in [
        (10, "avg", 2, false, [2, 2, 4, 5]),
        (16, "max", 0, true, [2, 2, 4, 5]),
        (22, "avg", 0, false, [2, 2, 4, 5]),
        (22, "max", 2, true, [2, 2, 0, 5]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let count = Dim::Symbolic(graph.intern_symbol("num_rois"));
        let x = graph.create_named_value("x", DataType::Float32, static_shape(feature_shape));
        let rois = graph.create_named_value("rois", DataType::Float32, vec![count, Dim::Static(4)]);
        let indices = graph.create_named_value("indices", DataType::Int64, vec![count]);
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            vec![count, Dim::Static(2), Dim::Static(2), Dim::Static(3)],
        );
        for port in [x, rois, indices] {
            graph.add_input(port);
        }
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "RoiAlign",
            vec![Some(x), Some(rois), Some(indices)],
            vec![output],
        );
        for (name, value) in [
            ("output_height", 2),
            ("output_width", 3),
            ("sampling_ratio", ratio),
        ] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        node.attributes
            .insert("mode".into(), Attribute::String(mode.into()));
        node.attributes
            .insert("spatial_scale".into(), Attribute::Float(0.5));
        if opset >= 16 {
            let coordinate = if half_pixel {
                "half_pixel"
            } else {
                "output_half_pixel"
            };
            node.attributes.insert(
                "coordinate_transformation_mode".into(),
                Attribute::String(coordinate.into()),
            );
        }
        graph.insert_node(node);
        let mut reference = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph.clone())?;
        let data: Vec<_> = (0..feature_shape.iter().product::<usize>())
            .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.125)
            .collect();
        let x = Tensor::from_f32(&feature_shape, &data)?;
        let coordinates = [
            -4.25, -2.0, 9.75, 8.0, 0.0, 0.0, 9.0, 8.0, 2.0, 2.0, 2.0, 2.0, 14.0, 12.0, 20.0, 19.0,
        ];
        if opset == 16 {
            let rois = Tensor::from_f32(&[1, 4], &coordinates[..4])?;
            let indices = Tensor::from_i64(&[1], &[2])?;
            let error = build(graph.clone())?
                .run(&[("x", &x), ("rois", &rois), ("indices", &indices)])
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("batch_indices[0] is 2"),
                "{error:#}"
            );
            let rois = Tensor::from_f32(&[1, 4], &[f32::NAN, 0.0, 3.0, 3.0])?;
            let indices = Tensor::from_i64(&[1], &[0])?;
            let error = build(graph.clone())?
                .run(&[("x", &x), ("rois", &rois), ("indices", &indices)])
                .unwrap_err();
            assert!(format!("{error:#}").contains("non-finite"), "{error:#}");
        }
        for count in [4, 1, 0, 4] {
            let rois = Tensor::from_f32(&[count, 4], &coordinates[..count * 4])?;
            let indices = Tensor::from_i64(&[count], &[1, 0, 1, 0][..count])?;
            let feeds = [("x", &x), ("rois", &rois), ("indices", &indices)];
            let expected = reference.run(&feeds)?;
            let actual = session.run(&feeds)?;
            assert_eq!(actual[0].shape, [count, 2, 2, 3]);
            assert_eq!(actual[0].shape, expected[0].shape);
            for (actual, expected) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
            {
                assert!(
                    (actual - expected).abs() <= 2e-5,
                    "RoiAlign {opset} {mode}, {count} ROIs: {actual} != {expected}"
                );
            }
        }
    }
    println!(
        "PASS: strict RoiAlign legacy and half-pixel coordinates, fixed and adaptive sampling, avg and max pooling, and invalid inputs"
    );
    Ok(())
}

fn check_resize(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (opset, use_sizes, mode, coordinate, roi) in [
        (10, false, "nearest", "asymmetric", false),
        (13, false, "nearest", "half_pixel", false),
        (13, false, "linear", "pytorch_half_pixel", false),
        (13, true, "linear", "align_corners", false),
        (18, true, "cubic", "half_pixel", false),
        (19, false, "linear", "half_pixel_symmetric", false),
        (19, true, "linear", "tf_crop_and_resize", true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let shape = [1, 2, 3, 4];
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        graph.add_input(x);
        let shape_slots = if opset >= 18 { 2 } else { shape.len() };
        let geometry = graph.create_named_value(
            "geometry",
            if use_sizes {
                DataType::Int64
            } else {
                DataType::Float32
            },
            static_shape([shape_slots]),
        );
        graph.add_input(geometry);
        let roi_port = roi.then(|| {
            let port =
                graph.create_named_value("roi", DataType::Float32, static_shape([shape_slots * 2]));
            graph.add_input(port);
            port
        });
        let output_shape = (0..shape.len())
            .map(|axis| Dim::Symbolic(graph.intern_symbol(&format!("resize_{axis}"))))
            .collect();
        let output = graph.create_named_value("output", DataType::Float32, output_shape);
        graph.add_output(output);
        let inputs = if opset == 10 {
            vec![Some(x), Some(geometry)]
        } else if use_sizes {
            vec![Some(x), roi_port, None, Some(geometry)]
        } else {
            vec![Some(x), roi_port, Some(geometry)]
        };
        let mut node = Node::new(NodeId(0), "Resize", inputs, vec![output]);
        node.attributes
            .insert("mode".into(), Attribute::String(mode.into()));
        if opset != 10 {
            node.attributes.insert(
                "coordinate_transformation_mode".into(),
                Attribute::String(coordinate.into()),
            );
            node.attributes.insert(
                "nearest_mode".into(),
                Attribute::String("round_prefer_ceil".into()),
            );
        }
        if opset >= 18 {
            node.attributes
                .insert("axes".into(), Attribute::Ints(vec![-1, -2]));
        }
        if mode == "cubic" {
            node.attributes
                .insert("exclude_outside".into(), Attribute::Int(1));
        }
        if roi {
            node.attributes
                .insert("extrapolation_value".into(), Attribute::Float(-7.0));
        }
        graph.insert_node(node);
        let mut reference = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph)?;
        let input_values: Vec<_> = (0..24)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.25)
            .collect();
        let input = Tensor::from_f32(&shape, &input_values)?;
        let crop = Tensor::from_f32(&[4], &[-0.25, 0.125, 0.875, 1.25])?;
        for (width, height) in [(7, 5), (1, 2), (4, 3), (7, 5)] {
            let geometry = if use_sizes {
                let sizes = if shape_slots == 2 {
                    vec![width, height]
                } else {
                    vec![1, 2, height, width]
                };
                Tensor::from_i64(&[shape_slots], &sizes)?
            } else {
                let scales = if shape_slots == 2 {
                    vec![width as f32 / 4.0, (height as f32 + 0.25) / 3.0]
                } else {
                    vec![1.0, 1.0, (height as f32 + 0.25) / 3.0, width as f32 / 4.0]
                };
                Tensor::from_f32(&[shape_slots], &scales)?
            };
            let mut feeds = vec![("x", &input), ("geometry", &geometry)];
            if roi {
                feeds.push(("roi", &crop));
            }
            let expected = reference.run(&feeds)?;
            let actual = session.run(&feeds)?;
            assert_eq!(actual[0].shape, [1, 2, height as usize, width as usize]);
            assert_eq!(actual[0].shape, expected[0].shape);
            let tolerance = if mode == "nearest" { 0.0 } else { 2e-5 };
            for (actual, expected) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
            {
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "Resize {opset} {mode} {coordinate} {width}x{height}: {actual} != {expected}"
                );
            }
        }
    }
    println!(
        "PASS: strict Resize runtime sizes and scales, legacy nearest, linear, cubic, axis order, and ROI extrapolation"
    );
    Ok(())
}

fn check_narrow_resize(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    if cfg!(target_endian = "big") {
        return Ok(());
    }
    let sizes = Tensor::from_i64(&[1], &[9])?;
    for (dtype, packed) in [
        (
            DataType::Float16,
            [0x8000u16, 0x0001, 0x7c01, 0x3c00, 0x7e22],
        ),
        (
            DataType::BFloat16,
            [0x8000u16, 0x0001, 0x7f81, 0x3f80, 0x7fc2],
        ),
    ] {
        for (mode, with_roi) in [("nearest", false), ("nearest", true), ("linear", false)] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 19);
            let x = graph.create_named_value("x", dtype, static_shape([5]));
            let shape = graph.create_named_value("sizes", DataType::Int64, static_shape([1]));
            let output = graph.create_named_value("output", dtype, static_shape([9]));
            graph.add_input(x);
            graph.add_input(shape);
            graph.add_output(output);
            let roi = with_roi.then(|| {
                let roi = graph.create_named_value("roi", DataType::Float32, static_shape([2]));
                graph.add_input(roi);
                roi
            });
            let mut node = Node::new(
                NodeId(0),
                "Resize",
                vec![Some(x), roi, None, Some(shape)],
                vec![output],
            );
            node.attributes
                .insert("mode".into(), Attribute::String(mode.into()));
            node.attributes.insert(
                "coordinate_transformation_mode".into(),
                Attribute::String(
                    if with_roi {
                        "tf_crop_and_resize"
                    } else if mode == "nearest" {
                        "asymmetric"
                    } else {
                        "align_corners"
                    }
                    .into(),
                ),
            );
            if mode == "nearest" {
                node.attributes
                    .insert("nearest_mode".into(), Attribute::String("floor".into()));
            }
            if with_roi {
                node.attributes
                    .insert("extrapolation_value".into(), Attribute::Float(-2.0));
            }
            graph.insert_node(node);
            let mut session = build(graph)?;
            let encode = |value: f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(value).to_bits()
                } else {
                    half::bf16::from_f32(value).to_bits()
                }
            };
            let (source, expected) = if with_roi {
                let fill = encode(-2.0);
                (
                    packed,
                    [
                        fill, fill, packed[0], packed[1], packed[2], packed[3], packed[4], fill,
                        fill,
                    ],
                )
            } else if mode == "nearest" {
                (packed, [0, 0, 1, 1, 2, 2, 3, 3, 4].map(|i| packed[i]))
            } else {
                (
                    [-2.0f32, -1.0, 1.0, 0.0, 3.0].map(encode),
                    [-2.0f32, -1.5, -1.0, 0.0, 1.0, 0.5, 0.0, 1.5, 3.0].map(encode),
                )
            };
            let bytes: Vec<_> = source.into_iter().flat_map(u16::to_le_bytes).collect();
            let x = Tensor::from_raw(dtype, vec![5], &bytes)?;
            let crop = Tensor::from_f32(&[2], &[-0.5, 1.5])?;
            let mut feeds = vec![("x", &x), ("sizes", &sizes)];
            if with_roi {
                feeds.push(("roi", &crop));
            }
            let actual = session.run(&feeds)?;
            let expected: Vec<_> = expected.into_iter().flat_map(u16::to_le_bytes).collect();
            assert_eq!(actual[0].shape, [9]);
            assert_eq!(actual[0].dtype, dtype);
            assert_eq!(
                actual[0].as_bytes(),
                expected,
                "Resize {dtype:?} {mode}, ROI={with_roi}"
            );
        }
    }
    println!(
        "PASS: strict packed FP16/BF16 Resize preserves nearest payloads and rounds linear interpolation"
    );
    Ok(())
}

fn check_upsample(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let input = Tensor::from_f32(&[1, 1, 2, 2], &[0.0, 2.0, 4.0, 6.0])?;
    for (opset, mode) in [(1, "bilinear"), (7, "linear"), (9, "nearest")] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, 2, 2]));
        graph.add_input(x);
        let mut inputs = vec![Some(x)];
        if opset == 9 {
            let scales = graph.create_named_value("scales", DataType::Float32, static_shape([4]));
            graph.add_input(scales);
            inputs.push(Some(scales));
        }
        let height = Dim::Symbolic(graph.intern_symbol("upsample_height"));
        let width = Dim::Symbolic(graph.intern_symbol("upsample_width"));
        let y = graph.create_named_value(
            "y",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(1), height, width],
        );
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Upsample", inputs, vec![y]);
        node.attributes
            .insert("mode".into(), Attribute::String(mode.into()));
        if opset == 1 {
            node.attributes
                .insert("height_scale".into(), Attribute::Float(2.0));
            node.attributes
                .insert("width_scale".into(), Attribute::Float(2.0));
        } else if opset == 7 {
            node.attributes
                .insert("scales".into(), Attribute::Floats(vec![1.0, 1.0, 2.0, 2.0]));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        if opset == 9 {
            for factor in [2, 3, 2] {
                let scales = Tensor::from_f32(&[4], &[1.0, 1.0, 2.0, factor as f32])?;
                let result = session.run(&[("x", &input), ("scales", &scales)])?;
                let expected = (0..4)
                    .flat_map(|row| {
                        (0..2 * factor).map(move |col| (4 * (row / 2) + 2 * (col / factor)) as f32)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(result[0].shape, [1, 1, 4, 2 * factor]);
                assert_eq!(result[0].to_vec_f32(), expected);
            }
            let scales = Tensor::from_f32(&[4], &[1.0, 1.0, 0.5, 2.0])?;
            assert!(session.run(&[("x", &input), ("scales", &scales)]).is_err());
        } else {
            let result = session.run(&[("x", &input)])?;
            assert_eq!(result[0].shape, [1, 1, 4, 4]);
            assert_eq!(
                result[0].to_vec_f32(),
                [
                    0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 5.0, 6.0, 6.0, 4.0, 5.0, 6.0, 6.0,
                ]
            );
        }
    }
    println!("PASS: strict Upsample legacy interpolation and changing runtime scales");
    Ok(())
}

fn check_deform_conv_packed16(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (dtype, one, half, quarter, two, negative_half, tie_input, tie_weight) in [
        (
            DataType::Float16,
            0x3c00,
            0x3800,
            0x3400,
            0x4000,
            0xb800,
            0x0003,
            0x3800,
        ),
        (
            DataType::BFloat16,
            0x3f80,
            0x3f00,
            0x3e80,
            0x4000,
            0xbf00,
            0x3fc0,
            0x3f81,
        ),
    ] {
        let make_graph = |shapes: &[Vec<usize>], output: &[usize], pads: [i64; 4]| {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 22);
            let names = ["x", "w", "offset", "bias", "mask"];
            let mut inputs = Vec::new();
            for (name, shape) in names.iter().zip(shapes) {
                let id =
                    graph.create_named_value(*name, dtype, static_shape(shape.iter().copied()));
                graph.add_input(id);
                inputs.push(Some(id));
            }
            let y = graph.create_named_value("y", dtype, static_shape(output.iter().copied()));
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), "DeformConv", inputs, vec![y]);
            node.attributes
                .insert("pads".into(), Attribute::Ints(pads.into()));
            graph.insert_node(node);
            graph
        };
        let tensor = |shape: &[usize], bits: &[u16]| {
            let bytes: Vec<_> = bits.iter().flat_map(|&word| word.to_le_bytes()).collect();
            Tensor::from_raw(dtype, shape.to_vec(), &bytes)
        };
        let cases = [
            (
                vec![
                    vec![1, 1, 3, 3],
                    vec![1, 1, 2, 2],
                    vec![1, 8, 3, 3],
                    vec![1],
                    vec![1, 4, 3, 3],
                ],
                vec![1, 1, 3, 3],
                [1, 1, 0, 0],
                vec![
                    vec![one, half, two, 0, negative_half, one, half, two, quarter],
                    vec![one, negative_half, two, quarter],
                    vec![quarter; 72],
                    vec![negative_half],
                    [half, 0, one].repeat(12),
                ],
            ),
            (
                vec![vec![1, 1, 1, 3], vec![1, 1, 1, 1], vec![1, 2, 1, 3]],
                vec![1, 1, 1, 3],
                [0; 4],
                vec![
                    vec![tie_input, tie_input | 0x8000, one],
                    vec![tie_weight],
                    vec![0; 6],
                ],
            ),
        ];
        for (shapes, output_shape, pads, bits) in cases {
            let graph = make_graph(&shapes, &output_shape, pads);
            let mut drift = build(graph.clone())?;
            let mut reference = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(Arc::new(CpuExecutionProvider::new()?))
                .build()?;
            let tensors = shapes
                .iter()
                .zip(&bits)
                .map(|(shape, bits)| tensor(shape, bits))
                .collect::<Result<Vec<_>, _>>()?;
            let feeds: Vec<_> = ["x", "w", "offset", "bias", "mask"]
                .into_iter()
                .zip(&tensors)
                .collect();
            let actual = drift.run(&feeds)?;
            let expected = reference.run(&feeds)?;
            assert_eq!(actual[0].dtype, dtype);
            assert_eq!(actual[0].shape, output_shape);
            assert_eq!(
                actual[0].as_bytes(),
                expected[0].as_bytes(),
                "{dtype:?} output bits"
            );
        }
        println!(
            "PASS: strict {dtype:?} DeformConv GPU widening, odd packed tails and IEEE rounding"
        );
    }
    Ok(())
}

fn check_deform_conv(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let make_graph = |with_bias,
                      with_mask,
                      group,
                      offset_group,
                      kernel: [usize; 2],
                      strides: [i64; 2],
                      dilations: [i64; 2],
                      pads: [i64; 4],
                      channels: usize,
                      output_channels: usize| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 22);
        let batch = Dim::Symbolic(graph.intern_symbol("deform_batch"));
        let height = Dim::Symbolic(graph.intern_symbol("deform_height"));
        let width = Dim::Symbolic(graph.intern_symbol("deform_width"));
        let out_h = Dim::Symbolic(graph.intern_symbol("deform_out_height"));
        let out_w = Dim::Symbolic(graph.intern_symbol("deform_out_width"));
        let mask_channels = offset_group as usize * kernel.iter().product::<usize>();
        let mut make_input = |name, shape| {
            let id = graph.create_named_value(name, DataType::Float32, shape);
            graph.add_input(id);
            id
        };
        let x = make_input("x", vec![batch, channels.into(), height, width]);
        let w = make_input(
            "w",
            static_shape([
                output_channels,
                channels / group as usize,
                kernel[0],
                kernel[1],
            ]),
        );
        let offset = make_input(
            "offset",
            vec![batch, (mask_channels * 2).into(), out_h, out_w],
        );
        let mut inputs = vec![Some(x), Some(w), Some(offset)];
        if with_bias || with_mask {
            inputs.push(with_bias.then(|| make_input("bias", static_shape([output_channels]))));
        }
        if with_mask {
            inputs.push(Some(make_input(
                "mask",
                vec![batch, mask_channels.into(), out_h, out_w],
            )));
        }
        let y = graph.create_named_value(
            "y",
            DataType::Float32,
            vec![batch, output_channels.into(), out_h, out_w],
        );
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "DeformConv", inputs, vec![y]);
        node.attributes
            .insert("group".into(), Attribute::Int(group));
        node.attributes
            .insert("offset_group".into(), Attribute::Int(offset_group));
        node.attributes
            .insert("strides".into(), Attribute::Ints(strides.into()));
        node.attributes
            .insert("dilations".into(), Attribute::Ints(dilations.into()));
        node.attributes
            .insert("pads".into(), Attribute::Ints(pads.into()));
        graph.insert_node(node);
        graph
    };

    let input = Tensor::from_f32(&[1, 1, 3, 3], &[0., 1., 2., 3., 4., 5., 6., 7., 8.])?;
    let weight = Tensor::from_f32(&[1, 1, 2, 2], &[1.; 4])?;
    let offset = Tensor::from_f32(&[1, 8, 2, 2], &[0.; 32])?;
    let simple = make_graph(false, false, 1, 1, [2, 2], [1, 1], [1, 1], [0; 4], 1, 1);
    let mut drift = build(simple)?;
    assert_eq!(
        drift.run(&[("x", &input), ("w", &weight), ("offset", &offset)])?[0].to_vec_f32(),
        [8., 12., 20., 24.]
    );

    for (with_bias, with_mask) in [(true, true), (false, true), (true, false)] {
        // Convolution groups contain three channels each, and offset groups
        // contain two. One offset group therefore straddles a convolution group.
        let graph = make_graph(
            with_bias,
            with_mask,
            2,
            3,
            [2, 2],
            [2, 2],
            [2, 1],
            [1, 2, 0, 1],
            6,
            4,
        );
        let mut drift = build(graph.clone())?;
        let mut cpu = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(Arc::new(CpuExecutionProvider::new()?))
            .build()?;
        for (n, h, w, out_h, out_w) in [(2, 4, 5, 2, 4), (1, 6, 4, 3, 3), (1, 0, 4, 0, 3)] {
            let x = Tensor::from_f32(
                &[n, 6, h, w],
                &(0..n * 6 * h * w)
                    .map(|i| (i % 19) as f32 * 0.0625 - 0.5)
                    .collect::<Vec<_>>(),
            )?;
            let weight = Tensor::from_f32(
                &[4, 3, 2, 2],
                &(0..48)
                    .map(|i| (i % 13) as f32 * 0.03125 - 0.25)
                    .collect::<Vec<_>>(),
            )?;
            let offset = Tensor::from_f32(
                &[n, 24, out_h, out_w],
                &(0..n * 24 * out_h * out_w)
                    .map(|i| match i % 23 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        _ => (i % 9) as f32 * 0.25 - 1.0,
                    })
                    .collect::<Vec<_>>(),
            )?;
            let bias = Tensor::from_f32(&[4], &[0.5, -0.5, 0.75, -0.75])?;
            let mask = Tensor::from_f32(
                &[n, 12, out_h, out_w],
                &(0..n * 12 * out_h * out_w)
                    .map(|i| (i % 8) as f32 * 0.25 - 0.5)
                    .collect::<Vec<_>>(),
            )?;
            let mut feeds = vec![("x", &x), ("w", &weight), ("offset", &offset)];
            if with_bias {
                feeds.push(("bias", &bias));
            }
            if with_mask {
                feeds.push(("mask", &mask));
            }
            let expected = cpu.run(&feeds)?;
            let actual = drift.run(&feeds)?;
            assert_eq!(actual[0].shape, [n, 4, out_h, out_w]);
            assert_eq!(actual[0].shape, expected[0].shape);
            for (actual, expected) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
            {
                assert!(
                    (actual - expected).abs() <= 0.00002 * expected.abs().max(1.0),
                    "DeformConv bias={with_bias}, mask={with_mask}: {actual} != {expected}"
                );
            }
        }
    }

    let empty_source = make_graph(
        true,
        false,
        1,
        1,
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 0, 1, 0],
        2,
        2,
    );
    let x = Tensor::from_f32(&[1, 2, 0, 3], &[])?;
    let w = Tensor::from_f32(&[2, 2, 1, 1], &[1.; 4])?;
    let offsets = Tensor::from_f32(&[1, 2, 2, 3], &[0.; 12])?;
    let bias = Tensor::from_f32(&[2], &[7., -3.])?;
    let output =
        build(empty_source)?.run(&[("x", &x), ("w", &w), ("offset", &offsets), ("bias", &bias)])?;
    assert_eq!(
        output[0].to_vec_f32(),
        [7., 7., 7., 7., 7., 7., -3., -3., -3., -3., -3., -3.]
    );
    println!(
        "PASS: strict FP32 DeformConv offsets, interleaved groups, optional mask and bias, dynamic and empty shapes"
    );
    Ok(())
}

fn check_grid_sample(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let samples = [
        -2.5, -1.25, -1.0, -1.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 3.5, 4.25,
    ];
    for (opset, shape, modes) in [
        (
            16,
            &[2, 2, 3, 4][..],
            &["nearest", "bilinear", "bicubic"][..],
        ),
        (20, &[2, 2, 2, 3, 4][..], &["nearest", "linear"][..]),
    ] {
        let rank = shape.len() - 2;
        for &mode in modes {
            for padding in ["zeros", "border", "reflection"] {
                for align in [0, 1] {
                    let mut graph = Graph::new();
                    graph.set_opset_import(String::new(), opset);
                    let x = graph.create_named_value(
                        "x",
                        DataType::Float32,
                        static_shape(shape.iter().copied()),
                    );
                    graph.add_input(x);
                    let mut spatial: Vec<_> = (0..rank)
                        .map(|axis| Dim::Symbolic(graph.intern_symbol(&format!("grid_{axis}"))))
                        .collect();
                    let grid_shape =
                        [&[Dim::Static(2)][..], &spatial, &[Dim::Static(rank)]].concat();
                    let grid = graph.create_named_value("grid", DataType::Float32, grid_shape);
                    graph.add_input(grid);
                    spatial.splice(..0, [Dim::Static(2), Dim::Static(2)]);
                    let output = graph.create_named_value("output", DataType::Float32, spatial);
                    graph.add_output(output);
                    let mut node = Node::new(
                        NodeId(0),
                        "GridSample",
                        vec![Some(x), Some(grid)],
                        vec![output],
                    );
                    node.attributes
                        .insert("mode".into(), Attribute::String(mode.into()));
                    node.attributes
                        .insert("padding_mode".into(), Attribute::String(padding.into()));
                    node.attributes
                        .insert("align_corners".into(), Attribute::Int(align));
                    graph.insert_node(node);
                    let mut reference = InferenceSession::from_graph(graph.clone())?;
                    let mut session = build(graph)?;
                    let values: Vec<_> = (0..shape.iter().product::<usize>())
                        .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.25)
                        .collect();
                    let input = Tensor::from_f32(shape, &values)?;
                    for width in [3, 2, 0, 3] {
                        let mut geometry = vec![1; rank + 2];
                        geometry[0] = 2;
                        geometry[rank - 1] = 2;
                        geometry[rank] = width;
                        geometry[rank + 1] = rank;
                        let coords: Vec<_> = (0..geometry.iter().product::<usize>())
                            .map(|i| samples[(i + i / 12) % samples.len()])
                            .collect();
                        let grid = Tensor::from_f32(&geometry, &coords)?;
                        let feeds = [("x", &input), ("grid", &grid)];
                        let expected = reference.run(&feeds)?;
                        let actual = session.run(&feeds)?;
                        assert_eq!(actual[0].shape, expected[0].shape);
                        let tolerance = if mode == "nearest" { 0.0 } else { 2e-5 };
                        for (actual, expected) in actual[0]
                            .to_vec_f32()
                            .into_iter()
                            .zip(expected[0].to_vec_f32())
                        {
                            assert!(
                                (actual - expected).abs() <= tolerance,
                                "{mode} {padding} align={align}, rank={rank}: {actual} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Exercise the producer and consumer through the plugin boundary with a dynamic grid.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 20);
    let theta = graph.create_named_value("theta", DataType::Float32, static_shape([1, 2, 3]));
    let size = graph.create_named_value("size", DataType::Int64, static_shape([4]));
    let input = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, 2, 2]));
    for port in [theta, size, input] {
        graph.add_input(port);
    }
    let height = Dim::Symbolic(graph.intern_symbol("sample_height"));
    let width = Dim::Symbolic(graph.intern_symbol("sample_width"));
    let grid = graph.create_named_value(
        "grid",
        DataType::Float32,
        vec![Dim::Static(1), height, width, Dim::Static(2)],
    );
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Static(1), height, width],
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "AffineGrid",
        vec![Some(theta), Some(size)],
        vec![grid],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "GridSample",
        vec![Some(input), Some(grid)],
        vec![output],
    ));
    graph.add_output(output);
    let mut session = build(graph)?;
    let theta = Tensor::from_f32(&[1, 2, 3], &[1., 0., 0., 0., 1., 0.])?;
    let input = Tensor::from_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.])?;
    for (size, expected) in [
        ([1, 1, 2, 2], &[1., 2., 3., 4.][..]),
        ([1, 1, 1, 1], &[2.5][..]),
    ] {
        let size = Tensor::from_i64(&[4], &size)?;
        let actual = session.run(&[("theta", &theta), ("size", &size), ("x", &input)])?;
        assert_eq!(actual[0].to_vec_f32(), expected);
    }
    println!(
        "PASS: strict GridSample CPU parity across sampling modes and padding, dynamic AffineGrid producer"
    );
    Ok(())
}

fn check_col2im(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (rank, input_shape, geometries) in [
        (
            2,
            [2, 8, 4],
            &[
                (&[3, 3][..], &[2, 2][..]),
                (&[2, 5][..], &[2, 2][..]),
                (&[1, 7][..], &[1, 4][..]),
                (&[3, 3][..], &[2, 2][..]),
            ][..],
        ),
        (3, [1, 16, 18], &[(&[3, 4, 5][..], &[2, 2, 2][..])][..]),
        (
            2,
            [1, 9, 0],
            &[(&[2, 2][..], &[3, 3][..]), (&[0, 2][..], &[3, 3][..])][..],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let data = graph.create_named_value("data", DataType::Float32, static_shape(input_shape));
        let image = graph.create_named_value("image", DataType::Int64, static_shape([rank]));
        let block = graph.create_named_value("block", DataType::Int64, static_shape([rank]));
        for value in [data, image, block] {
            graph.add_input(value);
        }
        let output_shape = (0..rank + 2)
            .map(|i| Dim::Symbolic(graph.intern_symbol(&format!("col2im_output_{i}"))))
            .collect();
        let output = graph.create_named_value("output", DataType::Float32, output_shape);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "Col2Im",
            vec![Some(data), Some(image), Some(block)],
            vec![output],
        );
        if rank == 3 {
            for (name, attribute) in [
                ("pads", vec![1, 0, 2, 0, 1, 0]),
                ("strides", vec![2, 1, 2]),
                ("dilations", vec![1, 2, 2]),
            ] {
                node.attributes
                    .insert(name.into(), Attribute::Ints(attribute));
            }
        }
        graph.insert_node(node);
        let mut cpu = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph)?;
        let data: Vec<_> = (0..input_shape.iter().product())
            .map(|index| [1.0e8, 1.0, -1.0e8, 0.25, -7.0][index % 5])
            .collect();
        let data = Tensor::from_f32(&input_shape, &data)?;
        for (image, block) in geometries {
            let image = Tensor::from_i64(&[rank], image)?;
            let block = Tensor::from_i64(&[rank], block)?;
            let feeds = [("data", &data), ("image", &image), ("block", &block)];
            let expected = cpu.run(&feeds)?;
            let actual = session.run(&feeds)?;
            assert_eq!(actual[0].shape, expected[0].shape);
            assert_eq!(actual[0].to_vec_f32(), expected[0].to_vec_f32());
        }
        if rank == 3 {
            let image = Tensor::from_i64(&[rank], &[5, 4, 5])?;
            let block = Tensor::from_i64(&[rank], &[2, 2, 2])?;
            let error = session
                .run(&[("data", &data), ("image", &image), ("block", &block)])
                .unwrap_err();
            assert!(format!("{error:#}").contains("27 columns"), "{error:#}");
        }
    }
    println!(
        "PASS: strict Col2Im runtime 2-D and 3-D geometry, overlap order, asymmetric padding, empty columns, invalid shape"
    );
    Ok(())
}

fn check_affine_grid(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for (rank, theta, cases) in [
        (
            2usize,
            &[0., 2., 1., -1., 0., 3., 1., 0., 0., 0., 1., 0.][..],
            &[
                (
                    &[2, 2][..],
                    &[
                        0., 3.5, 0., 2.5, 2., 3.5, 2., 2.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5,
                        0.5,
                    ][..],
                ),
                (&[1, 1][..], &[1., 3., 0., 0.][..]),
                (&[0, 2][..], &[][..]),
            ][..],
        ),
        (
            3,
            &[1., 0., 0., 1., 0., 1., 0., 2., 0., 0., 1., 3.][..],
            &[
                (
                    &[2, 1, 2][..],
                    &[0., 2., 2., 2., 2., 2., 0., 2., 4., 2., 2., 4.][..],
                ),
                (&[1, 1, 1][..], &[1., 2., 3.][..]),
            ][..],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 20);
        let batch = theta.len() / (rank * (rank + 1));
        let theta_shape = vec![batch, rank, rank + 1];
        let theta_port = graph.create_named_value(
            "theta",
            DataType::Float32,
            theta_shape.iter().map(|&n| Dim::Static(n)).collect(),
        );
        let size_port =
            graph.create_named_value("size", DataType::Int64, vec![Dim::Static(rank + 2)]);
        graph.add_input(theta_port);
        graph.add_input(size_port);
        let mut shape = vec![Dim::Static(batch)];
        shape.extend(
            (0..rank).map(|axis| Dim::Symbolic(graph.intern_symbol(&format!("spatial_{axis}")))),
        );
        shape.push(Dim::Static(rank));
        let output = graph.create_named_value("grid", DataType::Float32, shape);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "AffineGrid",
            vec![Some(theta_port), Some(size_port)],
            vec![output],
        );
        if rank == 3 {
            node.attributes
                .insert("align_corners".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        let mut session = build(graph)?;
        let theta = Tensor::from_f32(&theta_shape, theta)?;
        for &(spatial, expected) in cases.iter().chain(cases[..1].iter()) {
            let values = [&[batch as i64, 2][..], spatial].concat();
            let bytes: Vec<_> = values.iter().flat_map(|n| n.to_le_bytes()).collect();
            let size = Tensor::from_raw(DataType::Int64, vec![rank + 2], &bytes)?;
            let actual = session.run(&[("theta", &theta), ("size", &size)])?;
            let shape = [
                vec![batch],
                spatial.iter().map(|&n| n as usize).collect(),
                vec![rank],
            ]
            .concat();
            assert_eq!(actual[0].shape, shape);
            assert_eq!(actual[0].to_vec_f32(), expected);
        }
        if rank == 2 {
            // This spans multiple dispatch rows and reaches the second batch.
            let size: Vec<_> = [batch as i64, 2, 513, 513]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect();
            let size = Tensor::from_raw(DataType::Int64, vec![4], &size)?;
            let actual = session.run(&[("theta", &theta), ("size", &size)])?;
            assert_eq!(actual[0].shape, [batch, 513, 513, 2]);
            let grid = actual[0].to_vec_f32();
            let extent = 512.0 / 513.0;
            for (actual, expected) in grid[..2].iter().chain(&grid[grid.len() - 2..]).zip([
                1.0 - 2.0 * extent,
                3.0 + extent,
                extent,
                extent,
            ]) {
                assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
            }
        }
        let bad_size: Vec<_> = [batch as i64 + 1, 2]
            .into_iter()
            .chain(std::iter::repeat_n(1i64, rank))
            .flat_map(i64::to_le_bytes)
            .collect();
        let size = Tensor::from_raw(DataType::Int64, vec![rank + 2], &bad_size)?;
        let error = format!(
            "{:#}",
            session
                .run(&[("theta", &theta), ("size", &size)])
                .unwrap_err()
        );
        assert!(error.contains("does not match size batch"), "{error}");
    }
    println!(
        "PASS: strict AffineGrid 2-D and 3-D geometry, both align modes, dynamic and empty grids, invalid batch"
    );
    Ok(())
}

fn check_mel_weight_matrix(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let names = ["bins", "dft", "rate", "lower", "upper"];
    let ports = names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let dtype = if index < 3 {
                DataType::Int32
            } else {
                DataType::Float32
            };
            let value = graph.create_named_value(name, dtype, vec![]);
            graph.add_input(value);
            Some(value)
        })
        .collect();
    let rows = graph.intern_symbol("spectral_bins");
    let cols = graph.intern_symbol("mel_bins");
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        vec![nxrt_ir::Dim::Symbolic(rows), nxrt_ir::Dim::Symbolic(cols)],
    );
    graph.add_output(output);
    graph.insert_node(Node::new(NodeId(0), "MelWeightMatrix", ports, vec![output]));
    let mut session = build(graph)?;
    let scalar = |value: i32| Tensor::from_raw(DataType::Int32, vec![], &value.to_le_bytes());
    // The first row uses the ONNX backend fixture. The other rows use reference
    // bin boundaries for runtime geometry and edge changes.
    for (bins, dft, rate, lower, upper, edges) in [
        (
            8,
            16,
            8192,
            0.0,
            4096.0,
            &[0, 0, 0, 1, 1, 2, 3, 4, 5, 6][..],
        ),
        (3, 31, 16000, 0.0, 8000.0, &[0, 0, 2, 4, 9][..]),
        (3, 31, 16000, 1000.0, 8000.0, &[2, 3, 5, 7, 11][..]),
        (3, 32, 16000, 1000.0, 8000.0, &[2, 3, 5, 7, 11][..]),
    ] {
        let inputs = [
            scalar(bins)?,
            scalar(dft)?,
            scalar(rate)?,
            Tensor::from_f32(&[], &[lower])?,
            Tensor::from_f32(&[], &[upper])?,
        ];
        let feeds: Vec<_> = names.into_iter().zip(&inputs).collect();
        let outputs = session.run(&feeds)?;
        let rows = (dft / 2 + 1) as usize;
        assert_eq!(outputs[0].shape, [rows, bins as usize]);
        let mut expected = vec![0.0f32; rows * bins as usize];
        for (column, band) in edges.windows(3).enumerate() {
            let [left, peak, right] = <[usize; 3]>::try_from(band)?;
            expected[peak * bins as usize + column] = 1.0;
            for row in left..peak {
                expected[row * bins as usize + column] = (row - left) as f32 / (peak - left) as f32;
            }
            for row in peak + 1..right {
                expected[row * bins as usize + column] =
                    (right - row) as f32 / (right - peak) as f32;
            }
        }
        let actual = outputs[0].to_vec_f32();
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "MelWeightMatrix {rows}x{bins}, lower={lower} at {index}: got {actual}, expected {expected}"
            );
        }
    }
    let invalid = [
        scalar(3)?,
        scalar(31)?,
        scalar(16000)?,
        Tensor::from_f32(&[], &[8000.0])?,
        Tensor::from_f32(&[], &[0.0])?,
    ];
    let feeds: Vec<_> = names.into_iter().zip(&invalid).collect();
    let error = session.run(&feeds).unwrap_err();
    assert!(
        format!("{error:#}").contains("frequency edges"),
        "{error:#}"
    );
    println!(
        "PASS: strict MelWeightMatrix ONNX fixture, changed edges and lengths, invalid frequency range"
    );
    Ok(())
}

fn check_signal_windows(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    for op in ["HannWindow", "HammingWindow", "BlackmanWindow"] {
        for (periodic, dtype) in [(true, DataType::Int64), (false, DataType::Int32)] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 17);
            let size = graph.create_named_value("size", dtype, vec![]);
            let length = graph.intern_symbol("window_length");
            let output = graph.create_named_value(
                "output",
                DataType::Float32,
                vec![nxrt_ir::Dim::Symbolic(length)],
            );
            graph.add_input(size);
            graph.add_output(output);
            let mut node = Node::new(NodeId(0), op, vec![Some(size)], vec![output]);
            if !periodic {
                node.attributes.insert("periodic".into(), Attribute::Int(0));
                node.attributes
                    .insert("output_datatype".into(), Attribute::Int(1));
            }
            graph.insert_node(node);
            let mut reference = InferenceSession::from_graph(graph.clone())?;
            let mut session = build(graph)?;
            for count in [0_i32, 1, 17, 257, 17] {
                let size = if dtype == DataType::Int64 {
                    Tensor::from_i64(&[], &[i64::from(count)])?
                } else {
                    Tensor::from_raw(dtype, vec![], &count.to_le_bytes())?
                };
                let inputs = [("size", &size)];
                let expected = reference.run(&inputs)?;
                let actual = session.run(&inputs)?;
                assert_eq!(actual[0].shape, [count as usize]);
                assert_eq!(actual[0].shape, expected[0].shape);
                for (actual, expected) in actual[0]
                    .to_vec_f32()
                    .into_iter()
                    .zip(expected[0].to_vec_f32())
                {
                    assert!(
                        actual.is_finite() && (actual - expected).abs() <= 2e-6,
                        "{op} periodic={periodic} size={count}: got {actual}, expected {expected}"
                    );
                }
            }
            println!("PASS: strict FP32 {op} periodic={periodic}, runtime sizes and CPU parity");
        }
    }
    for (label, periodic, alpha, beta) in [
        ("opset29_default_periodic", true, None, None),
        ("opset29_default_symmetric", false, None, None),
        (
            "opset29_custom_hann_like",
            true,
            Some(0.5_f32),
            Some(0.5_f32),
        ),
        (
            "opset29_custom_symmetric",
            false,
            Some(0.6_f32),
            Some(0.25_f32),
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let size = graph.create_named_value("size", DataType::Int64, vec![]);
        let length = graph.intern_symbol("window_length");
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            vec![nxrt_ir::Dim::Symbolic(length)],
        );
        graph.add_input(size);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "HammingWindow", vec![Some(size)], vec![output]);
        node.attributes
            .insert("periodic".into(), Attribute::Int(i64::from(periodic)));
        if let Some(a) = alpha {
            node.attributes.insert("alpha".into(), Attribute::Float(a));
        }
        if let Some(b) = beta {
            node.attributes.insert("beta".into(), Attribute::Float(b));
        }
        graph.insert_node(node);
        let mut reference = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph)?;
        for count in [0_i64, 1, 5, 17, 257] {
            let size = Tensor::from_i64(&[], &[count])?;
            let inputs = [("size", &size)];
            let expected = reference.run(&inputs)?;
            let actual = session.run(&inputs)?;
            assert_eq!(actual[0].shape, [count as usize]);
            assert_eq!(actual[0].shape, expected[0].shape);
            for (actual, expected) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
            {
                assert!(
                    actual.is_finite() && (actual - expected).abs() <= 2e-6,
                    "HammingWindow {label} size={count}: got {actual}, expected {expected}"
                );
            }
        }
        println!("PASS: strict FP32 HammingWindow {label} runtime sizes and CPU parity");
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_signal_windows() -> anyhow::Result<()> {
    anyhow::ensure!(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY").is_some(),
        "Set NXRT_ML_DRIFT_BACKEND_LIBRARY to the native Drift backend library"
    );
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").ok_or_else(|| {
            anyhow::anyhow!("Set NXRT_ML_DRIFT_TEST_PLUGIN to the nxrt Drift EP plugin library")
        })?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu,
    )?);
    check_signal_windows(|graph| {
        InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .map_err(anyhow::Error::from)
    })
}

fn check_one_hot(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    for (axis, dtype) in [
        (0, DataType::Float32),
        (1, DataType::Int64),
        (-1, DataType::Float32),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 11);
        let indices = graph.create_named_value("indices", DataType::Int64, static_shape([2, 3]));
        let depth = graph.create_named_value("depth", DataType::Int64, vec![]);
        let values = graph.create_named_value("values", dtype, static_shape([2]));
        let mut output_shape = static_shape([2, 3]);
        let extent = nxrt_ir::Dim::Symbolic(graph.intern_symbol("depth_extent"));
        output_shape.insert(if axis < 0 { 2 } else { axis as usize }, extent);
        let output = graph.create_named_value("output", dtype, output_shape);
        for input in [indices, depth, values] {
            graph.add_input(input);
        }
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "OneHot",
            vec![Some(indices), Some(depth), Some(values)],
            vec![output],
        );
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        graph.insert_node(node);
        let mut reference = InferenceSession::from_graph(graph.clone())?;
        let mut session = build(graph)?;
        let indices = Tensor::from_i64(&[2, 3], &[0, -1, 4, -3, i64::MAX, i64::MIN])?;
        for (extent, payload) in [(3, 0x7fc00003), (5, 0xffc00001), (5, 0x7fc00004)] {
            let depth = Tensor::from_i64(&[], &[extent])?;
            let values = if dtype == DataType::Float32 {
                Tensor::from_f32(&[2], &[-0.0, f32::from_bits(payload)])?
            } else {
                Tensor::from_i64(&[2], &[i64::MIN + i64::from(payload), i64::MAX])?
            };
            let inputs = [
                ("indices", &indices),
                ("depth", &depth),
                ("values", &values),
            ];
            let expected = reference.run(&inputs)?;
            let actual = session.run(&inputs)?;
            assert_eq!(actual[0].shape, expected[0].shape, "OneHot axis {axis}");
            assert_eq!(
                actual[0].as_bytes(),
                expected[0].as_bytes(),
                "OneHot axis {axis}, {dtype:?}, depth {extent}"
            );
        }
        println!("PASS: strict OneHot axis {axis}, {dtype:?}, runtime depth and exact payloads");
    }
    Ok(())
}

fn check_trigonometry(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let angles = [
        -4096.0f32,
        -1000.25,
        -PI,
        -FRAC_PI_2,
        -FRAC_PI_4,
        -0.0,
        0.0,
        0.00021,
        0.125,
        FRAC_PI_4,
        FRAC_PI_2,
        PI,
        7.0,
        48.01,
        2048.0,
        4096.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let input = Tensor::from_f32(&[angles.len()], &angles)?;
    for (op, reference) in [("Sin", f32::sin as fn(f32) -> f32), ("Cos", f32::cos)] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let a = graph.create_named_value("angles", DataType::Float32, static_shape([angles.len()]));
        let y = graph.create_named_value("values", DataType::Float32, static_shape([angles.len()]));
        graph.add_input(a);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(a)], vec![y]));
        let output = build(graph)?.run(&[("angles", &input)])?;
        for (angle, actual) in angles.into_iter().zip(output[0].to_vec_f32()) {
            let expected = reference(angle);
            anyhow::ensure!(
                (actual.is_nan() && expected.is_nan())
                    || (expected == 0.0 && actual.to_bits() == expected.to_bits())
                    || (expected != 0.0 && (actual - expected).abs() <= 0.000002),
                "{op}({angle:?}) expected {expected:?}, got {actual:?}"
            );
        }
        println!("PASS: strict FP32 {op} range reduction and non-finite values");
    }
    Ok(())
}

fn check_pow(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let bases = [
        -2.0f32,
        -3.0,
        -2.0,
        -2.0,
        -0.0,
        -0.0,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for (base_shape, shape) in [
        (vec![bases.len()], vec![]),
        (vec![bases.len()], vec![bases.len()]),
        (vec![1, 1, 2, 2, 2], vec![1, 1, 2, 2, 2]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 15);
        let a = graph.create_named_value(
            "base",
            DataType::Float32,
            static_shape(base_shape.iter().copied()),
        );
        let b = graph.create_named_value(
            "exponent",
            DataType::Float32,
            static_shape(shape.iter().copied()),
        );
        let y = graph.create_named_value(
            "output",
            DataType::Float32,
            static_shape(base_shape.iter().copied()),
        );
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Pow", vec![Some(a), Some(b)], vec![y]));

        let exponents = if shape.is_empty() {
            vec![2.0]
        } else {
            vec![2.0, 3.0, -3.0, 0.5, 3.0, -3.0, 3.0, 0.0]
        };
        let base = Tensor::from_f32(&base_shape, &bases)?;
        let exponent = Tensor::from_f32(&shape, &exponents)?;
        let output = build(graph)?.run(&[("base", &base), ("exponent", &exponent)])?;
        assert_eq!(output[0].shape, base_shape);
        for (index, actual) in output[0].to_vec_f32().into_iter().enumerate() {
            let expected = bases[index].powf(exponents[index % exponents.len()]);
            anyhow::ensure!(
                (actual.is_nan() && expected.is_nan())
                    || (actual.to_bits() == expected.to_bits())
                    || (expected.is_finite()
                        && expected != 0.0
                        && (actual - expected).abs() < 0.0001),
                "Pow index {index} expected {expected:?}, got {actual:?}"
            );
        }
        println!("PASS: strict FP32 Pow handles signed bases with exponent shape {shape:?}");
    }
    let base_shape = [2, 3, 2, 5];
    let exponent_shape = [1, 3, 1, 1];
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 15);
    let a = graph.create_named_value("base", DataType::Float32, static_shape(base_shape));
    let b = graph.create_named_value("exponent", DataType::Float32, static_shape(exponent_shape));
    let y = graph.create_named_value("output", DataType::Float32, static_shape(base_shape));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Pow", vec![Some(a), Some(b)], vec![y]));
    let base_values = (0..60).map(|i| (i % 11) as f32 - 5.0).collect::<Vec<_>>();
    let exponents = [0.0, 1.0, 2.0];
    let base = Tensor::from_f32(&base_shape, &base_values)?;
    let exponent = Tensor::from_f32(&exponent_shape, &exponents)?;
    let output = build(graph)?.run(&[("base", &base), ("exponent", &exponent)])?;
    assert_eq!(output[0].shape, base_shape);
    for (index, (actual, base)) in output[0]
        .to_vec_f32()
        .into_iter()
        .zip(base_values)
        .enumerate()
    {
        let expected = base.powf(exponents[index / 10 % 3]);
        anyhow::ensure!(
            (actual - expected).abs() < 1e-4,
            "broadcast Pow index {index}: expected {expected}, got {actual}"
        );
    }
    println!("PASS: strict FP32 Pow reads broadcast batch, width, and odd channels directly");
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_gather() -> anyhow::Result<()> {
    check_gather(strict_test_builder()?)
}

fn check_gather(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let mut metadata = Graph::new();
    metadata.set_opset_import(String::new(), 13);
    let shape = metadata.create_named_value("shape", DataType::Int64, static_shape([3]));
    let axes = metadata.create_named_value("axes", DataType::Int32, static_shape([2]));
    let extents = metadata.create_named_value("extents", DataType::Int64, static_shape([2]));
    metadata.add_input(shape);
    metadata.add_input(axes);
    metadata.add_output(extents);
    metadata.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(shape), Some(axes)],
        vec![extents],
    ));
    let mut session = build(metadata)?;
    let shape = Tensor::from_i64(&[3], &[i64::MAX, 7, i64::MIN])?;
    let indices = |indices: [i32; 2]| {
        let bytes: Vec<_> = indices.into_iter().flat_map(i32::to_le_bytes).collect();
        Tensor::from_raw(DataType::Int32, vec![2], &bytes)
    };
    let axes = indices([-1, 0])?;
    let result = session.run(&[("shape", &shape), ("axes", &axes)])?;
    let expected = Tensor::from_i64(&[2], &[i64::MIN, i64::MAX])?;
    anyhow::ensure!(
        result[0].as_bytes() == expected.as_bytes(),
        "strict metadata Gather changed the signed indices or INT64 payload"
    );
    let axes = indices([0, 3])?;
    let error = session
        .run(&[("shape", &shape), ("axes", &axes)])
        .unwrap_err();
    anyhow::ensure!(error.to_string().contains("out of range"), "{error}");

    let values = [
        i64::MIN,
        9_007_199_254_740_993,
        -2,
        i64::MAX,
        4,
        5,
        -6,
        7,
        8,
        9,
        10,
        -11,
    ];
    let data = Tensor::from_i64(&[2, 3, 2], &values)?;
    for (index_shape, indices, output_shape) in [
        (vec![2, 2], vec![-1, 0, 0, 1], vec![2, 2, 2, 2]),
        (vec![], vec![-2], vec![2, 2]),
        (vec![0], vec![], vec![2, 0, 2]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let x = graph.create_named_value("data", DataType::Int64, static_shape([2, 3, 2]));
        let ids = graph.create_named_value(
            "indices",
            DataType::Int64,
            static_shape(index_shape.iter().copied()),
        );
        let y = graph.create_named_value(
            "output",
            DataType::Int64,
            static_shape(output_shape.iter().copied()),
        );
        graph.add_input(x);
        graph.add_input(ids);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Gather", vec![Some(x), Some(ids)], vec![y]);
        node.attributes.insert("axis".into(), Attribute::Int(-2));
        graph.insert_node(node);

        let mut session = build(graph)?;
        let index_tensor = Tensor::from_i64(&index_shape, &indices)?;
        let result = session.run(&[("data", &data), ("indices", &index_tensor)])?;
        let mut expected = Vec::new();
        for batch in 0..2 {
            for &index in &indices {
                let start = batch * 6 + 2 * index.rem_euclid(3) as usize;
                expected.extend(
                    values[start..start + 2]
                        .iter()
                        .flat_map(|word| word.to_le_bytes()),
                );
            }
        }
        anyhow::ensure!(
            result[0].dtype == DataType::Int64
                && result[0].shape == output_shape
                && result[0].as_bytes() == expected,
            "strict Gather axis -2 changed the shape or INT64 bits for indices {index_shape:?}"
        );
        println!("PASS: strict INT64 Gather axis -2 with indices {index_shape:?}");

        if index_shape.is_empty() {
            let invalid = Tensor::from_i64(&[], &[-4])?;
            let error = session
                .run(&[("data", &data), ("indices", &invalid)])
                .unwrap_err();
            anyhow::ensure!(error.to_string().contains("index -4 is outside"), "{error}");
        }
    }
    Ok(())
}

fn check_gather_elements(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let data = Tensor::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.])?;
    for (axis, shape, dtype, indices, expected) in [
        (
            -1,
            [2, 2],
            DataType::Int64,
            vec![2, -3, -1, 0],
            vec![3., 1., 6., 4.],
        ),
        (
            0,
            [1, 3],
            DataType::Int32,
            vec![-1, 0, -1],
            vec![4., 2., 6.],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let x = graph.create_named_value(
            "data",
            DataType::Float32,
            vec![
                nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)),
                nxrt_ir::Dim::Static(3),
            ],
        );
        let ids = graph.create_named_value("indices", dtype, static_shape(shape));
        let y = graph.create_named_value("output", DataType::Float32, static_shape(shape));
        graph.add_input(x);
        graph.add_input(ids);
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "GatherElements",
            vec![Some(x), Some(ids)],
            vec![y],
        );
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        graph.insert_node(node);
        let index_data = |values: &[i64]| -> anyhow::Result<Tensor> {
            if dtype == DataType::Int64 {
                Ok(Tensor::from_i64(&shape, values)?)
            } else {
                let bytes: Vec<_> = values
                    .iter()
                    .flat_map(|&index| (index as i32).to_le_bytes())
                    .collect();
                Ok(Tensor::from_raw(DataType::Int32, shape.to_vec(), &bytes)?)
            }
        };
        let mut session = build(graph)?;
        let index = index_data(&indices)?;
        let actual = session.run(&[("data", &data), ("indices", &index)])?;
        anyhow::ensure!(
            actual[0].to_vec_f32() == expected,
            "strict GatherElements axis={axis} differs"
        );
        let mut invalid = indices;
        invalid[0] = 99;
        let index = index_data(&invalid)?;
        let error = session.run(&[("data", &data), ("indices", &index)]).err();
        anyhow::ensure!(
            error.is_some_and(|error| error.to_string().contains("outside")),
            "strict GatherElements did not reject an out-of-bounds index"
        );
        println!("PASS: strict FP32 GatherElements with {dtype:?} indices along axis {axis}");
    }
    let values = [i64::MIN, 9_007_199_254_740_993, -3, i64::MAX, -5, 6];
    let data = Tensor::from_i64(&[2, 3], &values)?;
    for (axis, shape, indices, order) in [
        (-1, [2, 3], [2, -3, 2, -1, 0, 1], [2, 0, 2, 5, 3, 4]),
        (0, [2, 3], [-1, 0, -1, 0, 1, 0], [3, 1, 5, 0, 4, 2]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let x = graph.create_named_value("x", DataType::Int64, static_shape([2, 3]));
        let ids = graph.create_named_value("ids", DataType::Int64, static_shape(shape));
        let y = graph.create_named_value("y", DataType::Int64, static_shape(shape));
        graph.add_input(x);
        graph.add_input(ids);
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "GatherElements",
            vec![Some(x), Some(ids)],
            vec![y],
        );
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        graph.insert_node(node);
        let indices = Tensor::from_i64(&shape, &indices)?;
        let result = build(graph)?.run(&[("x", &data), ("ids", &indices)])?;
        let expected = order.map(|i| values[i].to_le_bytes()).concat();
        anyhow::ensure!(
            result[0].shape == shape
                && result[0].dtype == DataType::Int64
                && result[0].as_bytes() == expected,
            "strict GatherElements changed INT64 words along axis {axis}"
        );
        println!("PASS: strict INT64 GatherElements preserves two-word elements along axis {axis}");
    }

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let shape = [2, 1, 2, 2];
    let dtype = DataType::Complex128;
    let data = graph.create_named_value("x", dtype, static_shape(shape));
    let indices = graph.create_named_value("ids", DataType::Int64, static_shape(shape));
    let output = graph.create_named_value("y", dtype, static_shape(shape));
    graph.add_input(data);
    graph.add_input(indices);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "GatherElements",
        vec![Some(data), Some(indices)],
        vec![output],
    );
    node.attributes.insert("axis".into(), Attribute::Int(0));
    graph.insert_node(node);
    let bytes: Vec<_> = (0..128).map(|i| (i * 73 + 123) as u8).collect();
    let data = Tensor::from_raw(dtype, shape.to_vec(), &bytes)?;
    let indices = Tensor::from_i64(&shape, &[-1, 0, 1, 0, 0, -1, 0, 1])?;
    let result = build(graph)?.run(&[("x", &data), ("ids", &indices)])?;
    let expected: Vec<_> = [4, 1, 6, 3, 0, 5, 2, 7]
        .into_iter()
        .flat_map(|i| bytes[16 * i..16 * (i + 1)].iter().copied())
        .collect();
    anyhow::ensure!(
        result[0].shape == shape && result[0].dtype == dtype && result[0].as_bytes() == expected,
        "strict rank-four GatherElements changed four-word Complex128 payloads"
    );
    println!("PASS: strict rank-four GatherElements preserves Complex128 payloads");

    Ok(())
}

fn check_window_pool(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let data = Tensor::from_f32(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.])?;
    for (op, include_pad, expected) in [
        ("MaxPool", false, [1., 3., 7., 9.]),
        ("AveragePool", false, [1., 2.5, 5.5, 7.]),
        ("AveragePool", true, [0.25, 1.25, 2.75, 7.]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, 3, 3]));
        let output = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 2, 2]));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
        node.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![2, 2]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 2]));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 1, 0, 0]));
        if op == "AveragePool" {
            node.attributes.insert(
                "count_include_pad".into(),
                Attribute::Int(i64::from(include_pad)),
            );
        }
        graph.insert_node(node);
        let result = build(graph)?.run(&[("x", &data)])?;
        let actual = result[0].to_vec_f32();
        anyhow::ensure!(
            actual == expected,
            "strict {op} include_pad={include_pad}: expected {expected:?}, got {actual:?}"
        );
        println!("PASS: strict FP32 {op} with asymmetric padding and include_pad={include_pad}");
    }
    Ok(())
}

fn check_split(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let x = Tensor::from_f32(&[2, 5], &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10.])?;
    let sizes = Tensor::from_i64(&[2], &[2, 3])?;
    for (opset, desired, expected) in [
        (
            12,
            vec![2, 3],
            vec![vec![1., 2., 6., 7.], vec![3., 4., 5., 8., 9., 10.]],
        ),
        (
            18,
            vec![2, 3],
            vec![vec![1., 2., 6., 7.], vec![3., 4., 5., 8., 9., 10.]],
        ),
        (
            18,
            vec![2, 2, 1],
            vec![vec![1., 2., 6., 7.], vec![3., 4., 8., 9.], vec![5., 10.]],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([2, 5]));
        graph.add_input(input);
        let mut inputs = vec![Some(input)];
        let mut feeds = vec![("x", &x)];
        let mut outputs = Vec::new();
        for (index, &length) in desired.iter().enumerate() {
            let output = graph.create_named_value(
                format!("out_{index}"),
                DataType::Float32,
                static_shape([2, length]),
            );
            graph.add_output(output);
            outputs.push(output);
        }
        if opset >= 13 && desired.len() == 2 {
            let split_sizes = graph.create_named_value("sizes", DataType::Int64, static_shape([2]));
            graph.add_input(split_sizes);
            inputs.push(Some(split_sizes));
            feeds.push(("sizes", &sizes));
        }
        let mut node = Node::new(NodeId(0), "Split", inputs, outputs);
        node.attributes.insert("axis".into(), Attribute::Int(-1));
        if opset < 13 {
            node.attributes
                .insert("split".into(), Attribute::Ints(vec![2, 3]));
        } else if desired.len() == 3 {
            node.attributes
                .insert("num_outputs".into(), Attribute::Int(3));
        }
        graph.insert_node(node);
        let result = build(graph)?.run(&feeds)?;
        let actual: Vec<_> = result.iter().map(Tensor::to_vec_f32).collect();
        anyhow::ensure!(
            actual == expected,
            "strict Split opset={opset} sizes={desired:?}: expected {expected:?}, got {actual:?}"
        );
        println!("PASS: strict FP32 Split opset={opset} sizes={desired:?}");
    }
    Ok(())
}

fn check_pad(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let data = Tensor::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.])?;
    let axes_value = Tensor::from_i64(&[1], &[-1])?;
    let fill_value = Tensor::from_f32(&[], &[9.])?;
    for (mode, pads, width, expected) in [
        (
            "constant",
            vec![-1, 2],
            4,
            vec![2., 3., 9., 9., 5., 6., 9., 9.],
        ),
        (
            "reflect",
            vec![0, 1, 0, 1],
            5,
            vec![2., 1., 2., 3., 2., 5., 4., 5., 6., 5.],
        ),
        (
            "edge",
            vec![0, 1, 0, 1],
            5,
            vec![1., 1., 2., 3., 3., 4., 4., 5., 6., 6.],
        ),
        (
            "wrap",
            vec![0, 4, 0, 2],
            9,
            vec![
                3., 1., 2., 3., 1., 2., 3., 1., 2., 6., 4., 5., 6., 4., 5., 6., 4., 5.,
            ],
        ),
    ] {
        let pads_value = Tensor::from_i64(&[pads.len()], &pads)?;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 19);
        let batch = Dim::Symbolic(graph.intern_symbol("batch"));
        let x = graph.create_named_value("data", DataType::Float32, vec![batch, Dim::Static(3)]);
        let pads = graph.create_named_value("pads", DataType::Int64, static_shape([pads.len()]));
        let y =
            graph.create_named_value("output", DataType::Float32, vec![batch, Dim::Static(width)]);
        let mut inputs = vec![Some(x), Some(pads)];
        graph.add_input(x);
        graph.add_input(pads);
        graph.add_output(y);
        let mut feeds = vec![("data", &data), ("pads", &pads_value)];
        if mode == "constant" {
            let value = graph.create_named_value("value", DataType::Float32, static_shape([]));
            let axes = graph.create_named_value("axes", DataType::Int64, static_shape([1]));
            graph.add_input(value);
            graph.add_input(axes);
            inputs.extend([Some(value), Some(axes)]);
            feeds.extend([("value", &fill_value), ("axes", &axes_value)]);
        }
        let mut node = Node::new(NodeId(0), "Pad", inputs, vec![y]);
        node.attributes
            .insert("mode".into(), Attribute::String(mode.into()));
        graph.insert_node(node);
        let result = build(graph)?.run(&feeds)?;
        let actual = result[0].to_vec_f32();
        anyhow::ensure!(
            actual == expected,
            "strict Pad mode={mode}: expected {expected:?}, got {actual:?}"
        );
        println!("PASS: strict FP32 Pad mode={mode}");
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 19);
    let length = Dim::Symbolic(graph.intern_symbol("length"));
    let padded = Dim::Symbolic(graph.intern_symbol("padded"));
    let x = graph.create_named_value("x", DataType::Float32, vec![length]);
    let pads = graph.create_named_value("pads", DataType::Int64, static_shape([2]));
    let fill = graph.create_named_value("fill", DataType::Float32, vec![]);
    let y = graph.create_named_value("y", DataType::Float32, vec![padded]);
    for input in [x, pads, fill] {
        graph.add_input(input);
    }
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Pad",
        vec![Some(x), Some(pads), Some(fill)],
        vec![y],
    ));
    let mut session = build(graph)?;
    for (xs, ends, expected) in [
        (&[][..], [1, 2], &[9., 9., 9.][..]),
        (&[4.][..], [-1, 2], &[9., 9.][..]),
        (&[][..], [0, 0], &[][..]),
    ] {
        let xs = Tensor::from_f32(&[xs.len()], xs)?;
        let ends = Tensor::from_i64(&[2], &ends)?;
        let y = session.run(&[("x", &xs), ("pads", &ends), ("fill", &fill_value)])?;
        anyhow::ensure!(
            y[0].to_vec_f32() == expected,
            "strict Pad changed empty or entirely cropped input"
        );
    }
    Ok(())
}

fn check_conv_transpose(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    let x = Tensor::from_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.])?;
    let w = Tensor::from_f32(&[1, 1, 2, 2], &[1.; 4])?;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, 2, 2]));
    let weight = graph.create_named_value("w", DataType::Float32, static_shape([1, 1, 2, 2]));
    let output = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 5, 5]));
    graph.add_input(input);
    graph.add_input(weight);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "ConvTranspose",
        vec![Some(input), Some(weight)],
        vec![output],
    );
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![2, 2]));
    node.attributes
        .insert("output_padding".into(), Attribute::Ints(vec![1, 1]));
    graph.insert_node(node);
    let actual = build(graph)?.run(&[("x", &x), ("w", &w)])?;
    let values = actual[0].to_vec_f32();
    let expected = [
        1., 1., 2., 2., 0., 1., 1., 2., 2., 0., 3., 3., 4., 4., 0., 3., 3., 4., 4., 0., 0., 0., 0.,
        0., 0.,
    ];
    anyhow::ensure!(
        values == expected,
        "strict ConvTranspose output_padding differs: {values:?}"
    );
    println!("PASS: strict FP32 ConvTranspose with runtime weights and output padding");
    Ok(())
}

fn trilu_graph(shape: &[usize], upper: Option<bool>, k: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 14);
    let data = graph.create_named_value(
        "data",
        DataType::Float32,
        static_shape(shape.iter().copied()),
    );
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        static_shape(shape.iter().copied()),
    );
    graph.add_input(data);
    let mut inputs = vec![Some(data)];
    if k {
        let diagonal = graph.create_named_value("k", DataType::Int64, static_shape([]));
        graph.add_input(diagonal);
        inputs.push(Some(diagonal));
    }
    let mut node = Node::new(NodeId(0), "Trilu", inputs, vec![output]);
    if let Some(upper) = upper {
        node.attributes
            .insert("upper".into(), Attribute::Int(i64::from(upper)));
    }
    graph.add_output(output);
    graph.insert_node(node);
    graph
}

fn check_trilu(build: impl Fn(Graph) -> anyhow::Result<InferenceSession>) -> anyhow::Result<()> {
    let shape = [2, 3, 5];
    let bits: Vec<u32> = [0x8000_0000, 0x7fc0_1234, 1, 0xff80_0000, 0x3f80_0000]
        .into_iter()
        .cycle()
        .take(shape.iter().product())
        .collect();
    let values: Vec<f32> = bits.iter().copied().map(f32::from_bits).collect();
    let data = Tensor::from_f32(&shape, &values)?;
    for upper in [true, false] {
        let mut session = build(trilu_graph(&shape, Some(upper), true))?;
        for diagonal in [i64::MIN, -3, -1, 0, 1, 4, 5, i64::MAX] {
            let k = Tensor::from_i64(&[], &[diagonal])?;
            let actual = session.run(&[("data", &data), ("k", &k)])?;
            let expected = bits.iter().enumerate().map(|(i, &value)| {
                let difference = (i % 5) as i64 - (i / 5 % 3) as i64;
                if (upper && difference >= diagonal) || (!upper && difference <= diagonal) {
                    value
                } else {
                    0
                }
            });
            anyhow::ensure!(
                actual[0]
                    .to_vec_f32()
                    .into_iter()
                    .map(f32::to_bits)
                    .eq(expected),
                "strict Trilu differs from bit-exact reference for upper={upper} k={diagonal}"
            );
        }
    }
    let actual = build(trilu_graph(&[2, 2], None, false))?
        .run(&[("data", &Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == [1., 2., 0., 4.],
        "default Trilu should keep upper triangle"
    );
    println!("PASS: strict FP32 Trilu preserves bits, batch axes and runtime INT64 diagonals");
    if std::env::var_os("NXRT_DRIFT_TRILU_BENCH").is_some() {
        let mask_shape = [1, 1, 128, 128];
        let input = Tensor::from_f32(&mask_shape, &vec![f32::NEG_INFINITY; 128 * 128])?;
        let diagonal = Tensor::from_i64(&[], &[1])?;
        let feeds = [("data", &input), ("k", &diagonal)];
        let mut session = build(trilu_graph(&mask_shape, None, true))?;
        let expected = (0..128).flat_map(|row| {
            (0..128).map(move |column| if column > row { f32::NEG_INFINITY } else { 0. })
        });
        let output = session.run(&feeds)?;
        anyhow::ensure!(
            output[0].to_vec_f32().into_iter().eq(expected),
            "causal mask parity"
        );
        const ITERATIONS: usize = 30;
        let start = std::time::Instant::now();
        for _ in 0..ITERATIONS {
            let _ = session.run(&feeds)?;
        }
        let microseconds = start.elapsed().as_secs_f64() * 1e6 / ITERATIONS as f64;
        println!(
            "Trilu causal mask 128×128: {microseconds:.2} µs mean end-to-end over {ITERATIONS} warm strict Session runs"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_numeric_cast() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").ok_or_else(|| {
            anyhow::anyhow!("Set NXRT_ML_DRIFT_TEST_PLUGIN to the nxrt Drift EP plugin library")
        })?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )?);

    let floats = [
        0.0,
        -0.0,
        1.0,
        -2.0,
        1.000_488_3,
        1.003_906_3,
        65_504.0,
        0.000_061_035_156,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.000_000_059_604_645,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::NAN,
        1.000_976_6,
        -0.000_061_035_156,
    ];
    let mut fp16_bits = floats.map(|x| half::f16::from_f32(x).to_bits());
    fp16_bits[14..].copy_from_slice(&[0x7c01, 0xfd55]);
    let integers = [
        0_i32,
        -1,
        16_777_217,
        i32::MIN,
        i32::MAX,
        42,
        -19,
        3,
        99,
        -42,
        16_777_219,
        4,
        -16_777_217,
        12,
        127,
        65_535,
    ];
    for (from, to) in [
        (DataType::Bool, DataType::Int64),
        (DataType::Int32, DataType::Int64),
        (DataType::Float32, DataType::Float32),
        (DataType::Float32, DataType::Float16),
        (DataType::Float32, DataType::BFloat16),
        (DataType::Float16, DataType::Float32),
        (DataType::BFloat16, DataType::Float32),
        (DataType::Int32, DataType::Float32),
    ] {
        for count in [0, 1, 3, 4, 5, 9, 16] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 18);
            let length = Dim::Symbolic(graph.intern_symbol("length"));
            let input = graph.create_named_value("input", from, vec![length]);
            let output = graph.create_named_value("output", to, vec![length]);
            graph.add_input(input);
            graph.add_output(output);
            let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
            cast.attributes
                .insert("to".into(), Attribute::Int(to as i64));
            graph.insert_node(cast);
            let bytes: Vec<_> = match from {
                DataType::Bool => (0..count).map(|i| u8::from(i % 3 != 0)).collect(),
                DataType::Float32 => floats[..count]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
                DataType::Float16 => fp16_bits[..count]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
                DataType::BFloat16 => floats[..count]
                    .iter()
                    .flat_map(|&x| half::bf16::from_f32(x).to_bits().to_le_bytes())
                    .collect(),
                DataType::Int32 => integers[..count]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            };
            let input = Tensor::from_raw(from, vec![count], &bytes)?;
            let mut oracle = InferenceSession::builder()
                .model_graph(graph.clone(), Arc::new(Default::default()))
                .execution_provider(cpu.clone())
                .build()?;
            let expected = oracle.run(&[("input", &input)])?;
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            anyhow::ensure!(
                session.graph().nodes().len() == 1
                    && session
                        .graph()
                        .nodes()
                        .values()
                        .all(|node| node.op_type == "NativePluginFused"),
                "Cast {from:?} to {to:?} was not claimed by the strict Drift plugin"
            );
            let actual = session.run(&[("input", &input)])?;
            anyhow::ensure!(
                actual[0].dtype == to
                    && actual[0].shape == [count]
                    && actual[0].as_bytes() == expected[0].as_bytes(),
                "Cast {from:?} to {to:?}, count {count}: expected {:?}, got {:?}",
                expected[0].as_bytes(),
                actual[0].as_bytes()
            );
        }
    }
    println!("PASS: strict numeric Cast matches CPU for empty, odd and aligned tensors");
    Ok(())
}

fn check_fused_binary_broadcast(
    op: &str,
    reference: fn(f32, f32) -> f32,
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    region_count: unsafe extern "C" fn() -> usize,
) -> anyhow::Result<()> {
    let right_data = [10.0, 20.0, 30.0];
    for (left_shape, left_data) in [
        (vec![2, 1], vec![1.0, 4.0]),
        (vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let left = graph.create_named_value(
            "left",
            DataType::Float32,
            static_shape(left_shape.iter().copied()),
        );
        let right = graph.create_named_value("right", DataType::Float32, static_shape([1, 3]));
        let binary = graph.create_named_value("binary", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 3]));
        graph.add_input(left);
        graph.add_input(right);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(left), Some(right)],
            vec![binary],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Mul",
            vec![Some(binary), Some(right)],
            vec![output],
        ));

        // SAFETY: the diagnostic symbol is backed by the live plugin library.
        let before = unsafe { region_count() };
        let mut session = build(graph)?;
        anyhow::ensure!(
            session.graph().nodes().len() == 1
                && session
                    .graph()
                    .nodes()
                    .values()
                    .all(|node| node.op_type == "NativePluginFused"),
            "{op} and Mul must compile into one strict Drift partition"
        );
        let a = Tensor::from_f32(&left_shape, &left_data)?;
        let b = Tensor::from_f32(&[1, 3], &right_data)?;
        let expected = (0..6)
            .map(|index| {
                let lhs = if left_shape[1] == 1 {
                    left_data[index / 3]
                } else {
                    left_data[index]
                };
                let rhs = right_data[index % 3];
                reference(lhs, rhs) * rhs
            })
            .collect::<Vec<_>>();
        for _ in 0..3 {
            let actual = session.run(&[("left", &a), ("right", &b)])?;
            anyhow::ensure!(
                actual[0].to_vec_f32() == expected,
                "strict Drift broadcast {op} differs from the reference for left shape {left_shape:?}"
            );
        }
        // SAFETY: the diagnostic symbol is backed by the live plugin library.
        anyhow::ensure!(
            unsafe { region_count() } == before + 1,
            "the {op} region must compile exactly once across repeated runs"
        );
    }
    println!("PASS: strict fused FP32 {op} broadcasts and compiles once per region");
    Ok(())
}

fn strict_test_builder() -> anyhow::Result<impl Fn(Graph) -> anyhow::Result<InferenceSession>> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the built Drift plugin")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let provider = strict_provider(&path, &device)?;
    Ok(move |graph| {
        InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .map_err(anyhow::Error::from)
    })
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_scalar_shape_replay() -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    check_range(&build)?;
    check_float_range(build)
}

#[test]
#[ignore = "requires a Drift backend with subgroup support and built plugin libraries"]
fn strict_symbolic_transposed_rhs_matmul() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let batch = Dim::Symbolic(graph.intern_symbol("batch"));
    let shape = |m, n| vec![batch, Dim::Static(m), Dim::Static(n)];
    let dtype = DataType::Float32;
    let left = graph.create_named_value("left", dtype, shape(1, 3));
    let right = graph.create_named_value("right", dtype, shape(2, 3));
    let transposed = graph.create_value(dtype, shape(3, 2));
    let output = graph.create_named_value("output", dtype, shape(1, 2));
    graph.set_inputs(vec![left, right]);
    graph.set_outputs(vec![output]);
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(right)], vec![transposed]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(transpose);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(left), Some(transposed)],
        vec![output],
    ));

    let mut session = strict_test_builder()?(graph)?;
    let nodes = session.graph().nodes();
    assert_eq!(nodes.len(), 1);
    assert_eq!(nodes.values().next().unwrap().op_type, "NativePluginFused");
    let left_values = [1., 2., 3., 4., 5., 6.];
    let right_values = [1., 2., 3., 4., 5., 6., 6., 5., 4., 3., 2., 1.];
    let expected = [14., 32., 73., 28.];
    for batch in [1, 2] {
        let left = Tensor::from_f32(&[batch, 1, 3], &left_values[..batch * 3])?;
        let right = Tensor::from_f32(&[batch, 2, 3], &right_values[..batch * 6])?;
        let actual = session.run(&[("left", &left), ("right", &right)])?;
        assert_eq!(actual[0].shape, [batch, 1, 2]);
        assert_eq!(actual[0].to_vec_f32(), expected[..batch * 2]);
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_matrix_admission() -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    check_grouped_matmul(&build)?;

    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let left = graph.create_named_value("left", dtype, static_shape([0, 2]));
        let right = graph.create_named_value("right", dtype, static_shape([2, 3]));
        let output = graph.create_named_value("output", dtype, static_shape([0, 3]));
        graph.set_inputs(vec![left, right]);
        graph.set_outputs(vec![output]);
        let mut matmul = Node::new(
            NodeId(0),
            "FusedMatMul",
            vec![Some(left), Some(right)],
            vec![output],
        );
        matmul.set_domain("com.microsoft");
        graph.insert_node(matmul);
        let left = Tensor::from_raw(dtype, vec![0, 2], &[])?;
        let right = Tensor::from_raw(dtype, vec![2, 3], &vec![0; dtype.storage_bytes(6)])?;
        let actual = build(graph)?.run(&[("left", &left), ("right", &right)])?;
        assert_eq!(actual[0].dtype, dtype);
        assert_eq!(actual[0].shape, [0, 3]);
        assert!(actual[0].as_bytes().is_empty());
    }
    check_fused_matmul(&build)?;
    check_symbolic_narrow_fused_matmul(&build)?;
    check_symbolic_scaled_matrix_layout(&build)?;
    check_empty_contraction_and_packed_view(build)
}

fn strict_provider(
    path: &std::path::Path,
    device: &str,
) -> anyhow::Result<Arc<PluginExecutionProvider>> {
    strict_provider_with_cpu(path, device, Arc::new(CpuExecutionProvider::new()?))
}

fn strict_provider_with_cpu(
    path: &std::path::Path,
    device: &str,
    cpu: Arc<CpuExecutionProvider>,
) -> anyhow::Result<Arc<PluginExecutionProvider>> {
    Ok(Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path.to_path_buf(),
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            device,
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu,
    )?))
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_tensor_scatter() -> anyhow::Result<()> {
    check_tensor_scatter(strict_test_builder()?)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_rotary_position_lowering() -> anyhow::Result<()> {
    check_rotary(strict_test_builder()?)
}

fn resident_projection_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 14);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 2]));
    let product = graph.create_named_value("product", DataType::Float32, static_shape([1, 2]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![output]);
    let data = [1_f32, 0., 0., 2.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    graph.set_initializer(
        w,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![2, 2], data).into()),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![product],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(product)],
        vec![output],
    ));
    graph
}

fn check_resident_projection_accounting(
    build: impl Fn(Graph) -> anyhow::Result<InferenceSession>,
    counters: impl Fn() -> (usize, usize, usize),
) -> anyhow::Result<()> {
    let before = counters();
    let mut session = build(resident_projection_graph())?;
    for value in [2.0, 5.0] {
        let feed = Tensor::from_f32(&[1, 2], &[value, 3.0])?;
        let outputs = session.run(&[("x", &feed)])?;
        assert_eq!(outputs[0].to_vec_f32(), [-value, -6.0]);
    }
    let after = counters();
    anyhow::ensure!(
        after == (before.0 + 1, before.1 + 2, before.2 + 1),
        "MatMul and Neg should compile once together and bind their immutable matrix once; \
         (compiled regions, operations, resident initializers) changed from {before:?} to {after:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_projection_accounting() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the built Drift plugin")?,
    );
    // SAFETY: the three symbols are part of the plugin's published diagnostics ABI.
    let library = unsafe { libloading::Library::new(path)? };
    let [regions, ops, weights] = unsafe {
        [
            library.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_compiled_regions")?,
            library.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_region_operations")?,
            library.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_resident_initializers")?,
        ]
    };
    check_resident_projection_accounting(strict_test_builder()?, || {
        // SAFETY: all diagnostics remain backed by the live library above.
        unsafe { (regions(), ops(), weights()) }
    })
}
#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_rms_admission() -> anyhow::Result<()> {
    check_packed_rms_normalization(strict_test_builder()?)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_cdist_and_inverse() -> anyhow::Result<()> {
    check_cdist_and_inverse(strict_test_builder()?)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_matrix_cpu_fallback() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the built Drift plugin")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    check_matrix_cpu_fallback(strict_test_builder()?, &path, &device)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_causal_conv_with_state() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the built Drift plugin")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let provider = strict_provider(&path, &device)?;
    check_causal_conv_with_state(|graph| {
        InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .map_err(anyhow::Error::from)
    })
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_causal_conv_with_empty_output_slot() -> anyhow::Result<()> {
    use nxrt_ep_api::abi::PluginExecutionPlan;

    anyhow::ensure!(
        std::env::var("NXRT_DRIFT_COMPILE_PARTITION").as_deref() == Ok("0"),
        "set NXRT_DRIFT_COMPILE_PARTITION=0 to exercise per-node ABI compilation"
    );
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the built Drift plugin")?,
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    graph.set_opset_import("com.microsoft", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 3, 5]));
    let weight = graph.create_named_value("weight", DataType::Float32, static_shape([3, 1, 3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 3, 5]));
    graph.set_inputs(vec![x, weight]);
    graph.add_output(y);
    let mut node = Node::new_with_output_slots(
        NodeId(0),
        "CausalConvWithState",
        vec![Some(x), Some(weight)],
        vec![Some(y), None],
    );
    node.set_domain("com.microsoft");
    let conv = graph.insert_node(node);

    // Session construction trims trailing empty outputs before calling the ABI.
    let (claims, plan) = PluginExecutionPlan::compile(
        &graph,
        None,
        path,
        None,
        Arc::new(CpuExecutionProvider::new()?),
    )
    .context("compile CausalConvWithState with an explicit empty output slot")?;
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].node_ids, [conv]);
    assert_eq!(claims[0].output_values, [y]);
    assert!(plan.kernel(0).is_some());
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_recurrent_admission() -> anyhow::Result<()> {
    check_linear_attention(strict_test_builder()?)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_session() -> anyhow::Result<()> {
    anyhow::ensure!(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY").is_some(),
        "Set NXRT_ML_DRIFT_BACKEND_LIBRARY to the native Drift backend library"
    );
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").ok_or_else(|| {
            anyhow::anyhow!("Set NXRT_ML_DRIFT_TEST_PLUGIN to the nxrt Drift EP plugin library")
        })?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let is_metal = device == "metal";
    // SAFETY: the diagnostics symbols use the plugin's published ABI.
    let diagnostics = unsafe { libloading::Library::new(&path)? };
    let region_count = unsafe {
        diagnostics.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_compiled_regions")?
    };
    let regions = unsafe {
        diagnostics.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_region_operations")?
    };
    let weights = unsafe {
        diagnostics.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_resident_initializers")?
    };
    let provider = strict_provider(&path, &device)?;
    let allocator = provider.shared_tensor_allocator()?;
    assert_eq!(allocator.is_some(), is_metal);
    if let Some(allocator) = allocator {
        let tensor = allocator.allocate(DataType::Float32, &[3])?;
        assert_eq!(tensor.byte_len(), 12);
        assert!(tensor.address().as_ptr().cast::<f32>().is_aligned());
        // The tensor pins the allocator and its library independently of this handle.
        drop(allocator);
        drop(tensor);
    }
    println!("PASS: shared tensor capability matches {device}");
    let build = |graph| {
        InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            // Exercise the fixture's authored schema, not its conversion to opset 29.
            .option("opset_conversion", "none")
            .build()
            .map_err(anyhow::Error::from)
    };

    if is_metal {
        let backend = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .map(PathBuf::from)
            .expect("backend path validated above");
        check_metal_shared_tensor_handoff(build, &backend)?;
        check_metal_shared_tensor_batch(build, &backend)?;
    }

    check_fused_binary_broadcast("Add", |a, b| a + b, build, *region_count)?;
    check_fused_binary_broadcast("Sub", |a, b| a - b, build, *region_count)?;

    for channels in [5, 16] {
        // SAFETY: diagnostic symbols remain backed by the live library.
        let before = unsafe { (region_count(), regions()) };
        let mut session = build(graph(channels, "Mul"))?;
        let nodes = &session.graph().nodes();
        anyhow::ensure!(
            nodes.len() == 1
                && nodes
                    .values()
                    .all(|node| node.op_type == "NativePluginFused"),
            "expected one compiled plugin partition, got {nodes:?}"
        );
        for iteration in 0..3 {
            let a: Vec<_> = (0..channels).map(|i| i as f32 - iteration as f32).collect();
            let b: Vec<_> = (0..channels)
                .map(|i| (2 * i + iteration + 1) as f32)
                .collect();
            let expected: Vec<_> = a.iter().zip(&b).map(|(a, b)| (a + b) * b).collect();
            let left = Tensor::from_f32(&[1, channels], &a)?;
            let right = Tensor::from_f32(&[1, channels], &b)?;
            let actual = session.run(&[("left", &left), ("right", &right)])?;
            anyhow::ensure!(
                actual[0].to_vec_f32() == expected,
                "incorrect ML Drift output"
            );
        }
        anyhow::ensure!(
            unsafe { (region_count(), regions()) } == (before.0 + 1, before.1 + 2),
            "expected two ONNX operations compiled together once across three runs"
        );
        println!("PASS: {channels} channels, 3 strict nxrt Session runs");
    }

    {
        // Distinct batches, pixels and channel slices expose a wrong packed stride
        // even when a one-row initializer happens to have contiguous storage.
        let shape = [2, 2, 3, 5];
        let mut model = Graph::new();
        model.set_opset_import(String::new(), 18);
        let input = model.create_named_value("input", DataType::Float32, static_shape(shape));
        let constant = model.create_named_value("constant", DataType::Float32, static_shape(shape));
        let sum = model.create_named_value("sum", DataType::Float32, static_shape(shape));
        let output = model.create_named_value("output", DataType::Float32, static_shape(shape));
        model.add_input(input);
        model.add_output(output);
        let data = (0..shape.iter().product::<usize>())
            .map(|index| index as f32)
            .collect::<Vec<_>>();
        model.set_initializer(
            constant,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    shape.to_vec(),
                    data.iter().flat_map(|value| value.to_le_bytes()).collect(),
                )
                .into(),
            ),
        );
        model.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(input), Some(constant)],
            vec![sum],
        ));
        model.insert_node(Node::new(NodeId(1), "Neg", vec![Some(sum)], vec![output]));
        let input = Tensor::from_f32(&shape, &vec![1.0; data.len()])?;
        let before = unsafe { weights() };
        let actual = build(model)?.run(&[("input", &input)])?;
        let expected = data
            .into_iter()
            .map(|value| -(value + 1.0))
            .collect::<Vec<_>>();
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_eq!(unsafe { weights() }, before + 1);
        println!(
            "PASS: packed FP32 initializer preserves batches, spatial rows, and channel tails"
        );
    }

    let mut matmul = Graph::new();
    matmul.set_opset_import(String::new(), 18);
    let batch = Dim::Symbolic(matmul.intern_symbol("batch"));
    let width = Dim::Symbolic(matmul.intern_symbol("width"));
    let left = matmul.create_named_value(
        "left",
        DataType::Float32,
        vec![batch, Dim::Static(2), Dim::Static(3)],
    );
    let right = matmul.create_named_value(
        "right",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Static(3), width],
    );
    let result = matmul.create_named_value(
        "result",
        DataType::Float32,
        vec![batch, Dim::Static(2), width],
    );
    matmul.add_input(left);
    matmul.add_input(right);
    matmul.add_output(result);
    matmul.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(left), Some(right)],
        vec![result],
    ));
    let reference = [22., 28., 49., 64., 76., 100., 103., 136.];
    let left = Tensor::from_f32(
        &[2, 2, 3],
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
    )?;
    let right = Tensor::from_f32(&[1, 3, 2], &[1., 2., 3., 4., 5., 6.])?;
    let mut session = build(matmul)?;
    let actual = session.run(&[("left", &left), ("right", &right)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == reference,
        "incorrect ML Drift batched MatMul output: {:?}",
        actual[0].to_vec_f32()
    );
    let right = Tensor::from_f32(&[1, 3, 1], &[1., 2., 3.])?;
    let actual = session.run(&[("left", &left), ("right", &right)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == [14., 32., 50., 68.],
        "strict shared-right MatMul changed results after resizing the right matrix"
    );
    let (batch, depth, width) = (3, 131, 5);
    for right_batch in [1, batch] {
        let mut matmul = Graph::new();
        matmul.set_opset_import(String::new(), 18);
        let left_shape = [batch, 1, depth];
        let right_shape = [right_batch, width, depth];
        let y_shape = [batch, 1, width];
        let left = matmul.create_named_value("left", DataType::Float32, static_shape(left_shape));
        let bank = matmul.create_named_value("right", DataType::Float32, static_shape(right_shape));
        let right =
            matmul.create_value(DataType::Float32, static_shape([right_batch, depth, width]));
        let result = matmul.create_named_value("result", DataType::Float32, static_shape(y_shape));
        matmul.add_input(left);
        matmul.add_input(bank);
        matmul.add_output(result);
        let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(bank)], vec![right]);
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
        matmul.insert_node(transpose);
        matmul.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(left), Some(right)],
            vec![result],
        ));
        let left_values: Vec<_> = (0..batch * depth).map(|i| (i % 11) as f32 - 5.0).collect();
        let right_values: Vec<_> = (0..right_batch * width * depth)
            .map(|i| (i % 19) as f32 - 9.0)
            .collect();
        let mut reference = Vec::new();
        for b in 0..batch {
            for column in 0..width {
                let start = (b % right_batch * width + column) * depth;
                reference.push(
                    left_values[b * depth..(b + 1) * depth]
                        .iter()
                        .zip(&right_values[start..start + depth])
                        .map(|(a, b)| a * b)
                        .sum::<f32>(),
                );
            }
        }
        let actual = build(matmul)?.run(&[
            ("left", &Tensor::from_f32(&left_shape, &left_values)?),
            ("right", &Tensor::from_f32(&right_shape, &right_values)?),
        ])?;
        assert_eq!(actual[0].shape, y_shape);
        assert_eq!(
            actual[0].to_vec_f32(),
            reference,
            "right batches={right_batch}"
        );
    }
    let mut multiple = graph(4, "Mul");
    let intermediate = multiple.node(NodeId(0)).outputs()[0].unwrap();
    multiple.add_output(intermediate);
    // SAFETY: the diagnostic symbol remains backed by the live plugin.
    let before = unsafe { regions() };
    let actual = build(multiple)?.run(&[
        ("left", &Tensor::from_f32(&[1, 4], &[1., 2., 3., 4.])?),
        ("right", &Tensor::from_f32(&[1, 4], &[2., 3., 4., 5.])?),
    ])?;
    anyhow::ensure!(actual[0].to_vec_f32() == [6., 15., 28., 45.]);
    anyhow::ensure!(actual[1].to_vec_f32() == [3., 5., 7., 9.]);
    anyhow::ensure!(
        unsafe { regions() } == before + 2,
        "expected one region with both the externally visible intermediate and final output"
    );
    println!("PASS: strict internal dependency with two ordered graph outputs");

    check_resident_projection_accounting(build, || {
        // SAFETY: diagnostic symbols remain backed by the live library.
        unsafe { (region_count(), regions(), weights()) }
    })?;
    println!("PASS: strict MatMul region reuses one resident weight with changing inputs");
    println!("PASS: strict batched MatMul with shared right matrix");

    // A projection initializer used by a separate tensor operation still needs
    // its ordinary buffer, even when the MatMul packs its own copy.
    let mut projection = resident_projection_graph();
    let w = projection.node(NodeId(0)).inputs()[1].unwrap();
    let product = projection.node(NodeId(0)).outputs()[0].unwrap();
    let shared = projection.create_named_value("shared", DataType::Float32, static_shape([2, 2]));
    projection.add_output(shared);
    projection.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(product), Some(w)],
        vec![shared],
    ));
    let mut session = build(projection)?;
    for value in [2.0, 5.0] {
        let input = Tensor::from_f32(&[1, 2], &[value, 3.0])?;
        let output = session.run(&[("x", &input)])?;
        assert_eq!(output[0].to_vec_f32(), [-value, -6.0]);
        assert_eq!(output[1].to_vec_f32(), [value + 1.0, 6.0, value, 8.0]);
    }
    println!("PASS: projection initializer retained when another node reads it");

    let mut gather = Graph::new();
    gather.set_opset_import(String::new(), 18);
    let data = gather.create_named_value("data", DataType::Float32, static_shape([3, 2]));
    let indices = gather.create_named_value("indices", DataType::Int64, static_shape([1, 3]));
    let result = gather.create_named_value("result", DataType::Float32, static_shape([1, 3, 2]));
    gather.add_input(data);
    gather.add_input(indices);
    gather.add_output(result);
    gather.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(data), Some(indices)],
        vec![result],
    ));
    let mut constant_gather = gather.clone();
    constant_gather.set_inputs(vec![indices]);
    let table = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    constant_gather.set_initializer(
        data,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Float32, vec![3, 2], table).into(),
        ),
    );
    let mut constant_gather = build(constant_gather)?;
    for (indices, expected) in [
        ([0, -1, 1], [1., 2., 5., 6., 3., 4.]),
        ([2, 0, -2], [5., 6., 1., 2., 3., 4.]),
    ] {
        let indices = Tensor::from_i64(&[1, 3], &indices)?;
        let actual = constant_gather.run(&[("indices", &indices)])?;
        anyhow::ensure!(actual[0].to_vec_f32() == expected);
    }
    println!("PASS: strict Gather reuses an immutable table for changing indices");
    let mut gather = build(gather)?;
    let data = Tensor::from_f32(&[3, 2], &[1., 2., 3., 4., 5., 6.])?;
    let indices = Tensor::from_i64(&[1, 3], &[0, -1, 1])?;
    let actual = gather.run(&[("data", &data), ("indices", &indices)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == [1., 2., 5., 6., 3., 4.],
        "incorrect ML Drift Gather output"
    );
    let changed_table = Tensor::from_f32(&[3, 2], &[6., 5., 4., 3., 2., 1.])?;
    let changed = gather.run(&[("data", &changed_table), ("indices", &indices)])?;
    anyhow::ensure!(changed[0].to_vec_f32() == [6., 5., 2., 1., 4., 3.]);
    let invalid = Tensor::from_i64(&[1, 3], &[0, i64::MAX, 1])?;
    match gather.run(&[("data", &data), ("indices", &invalid)]) {
        Ok(_) => anyhow::bail!("ML Drift accepted an out-of-range Gather index"),
        Err(error) => anyhow::ensure!(error.to_string().contains("Gather index"), "{error}"),
    }
    println!("PASS: strict Gather with signed indices and bounds checking");

    let mut broadcast = Graph::new();
    broadcast.set_opset_import(String::new(), 18);
    let numerator = broadcast.create_named_value("numerator", DataType::Float32, static_shape([3]));
    let denominator =
        broadcast.create_named_value("denominator", DataType::Float32, static_shape([2, 1]));
    let result = broadcast.create_named_value("result", DataType::Float32, static_shape([2, 3]));
    broadcast.add_input(numerator);
    broadcast.add_input(denominator);
    broadcast.add_output(result);
    broadcast.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(numerator), Some(denominator)],
        vec![result],
    ));
    let numerator = Tensor::from_f32(&[3], &[4., 8., 12.])?;
    let denominator = Tensor::from_f32(&[2, 1], &[2., 4.])?;
    let actual =
        build(broadcast)?.run(&[("numerator", &numerator), ("denominator", &denominator)])?;
    anyhow::ensure!(
        actual[0].shape == [2, 3] && actual[0].to_vec_f32() == [2., 4., 6., 1., 2., 3.],
        "incorrect ML Drift non-commutative broadcast output with shape {:?}: {:?}",
        actual[0].shape,
        actual[0].to_vec_f32()
    );
    println!("PASS: strict Div with two-sided broadcasting");

    for (op, axis, keepdims, last, shape, expected) in [
        ("ArgMax", -1, 0, 0, vec![2], vec![0, 1]),
        ("ArgMax", -1, 1, 1, vec![2, 1], vec![2, 3]),
        ("ArgMin", -1, 1, 1, vec![2, 1], vec![4, 4]),
        ("ArgMin", 0, 0, 0, vec![5], vec![1, 0, 1, 0, 0]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 14);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([2, 5]));
        let result = graph.create_named_value("y", DataType::Int64, static_shape(shape.clone()));
        graph.add_input(input);
        graph.add_output(result);
        let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![result]);
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        node.attributes
            .insert("keepdims".into(), Attribute::Int(keepdims));
        node.attributes
            .insert("select_last_index".into(), Attribute::Int(last));
        graph.insert_node(node);
        let input = Tensor::from_f32(&[2, 5], &[5., -2., 5., -3., -3., 0., 8., 0., 8., -1.])?;
        let actual = build(graph)?.run(&[("x", &input)])?;
        anyhow::ensure!(
            actual[0].shape == shape && actual[0].to_vec_i64() == expected,
            "incorrect ML Drift {op} axis {axis} keepdims={keepdims} last={last}"
        );
        println!("PASS: strict {op} axis {axis} keepdims={keepdims} last={last}");
    }

    for (axis, largest) in [(-1, true), (0, false)] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 14);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([3, 5]));
        let k = graph.create_named_value("k", DataType::Int64, static_shape([1]));
        let mut size = static_shape([3, 5]);
        size[if axis < 0 { 1 } else { 0 }] = nxrt_ir::Dim::Symbolic(graph.intern_symbol("k"));
        let values = graph.create_named_value("values", DataType::Float32, size.clone());
        let indices = graph.create_named_value("indices", DataType::Int64, size);
        graph.add_input(input);
        graph.add_input(k);
        graph.add_output(values);
        graph.add_output(indices);
        let mut node = Node::new(
            NodeId(0),
            "TopK",
            vec![Some(input), Some(k)],
            vec![values, indices],
        );
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        node.attributes
            .insert("largest".into(), Attribute::Int(i64::from(largest)));
        graph.insert_node(node);
        let mut session = build(graph)?;
        let input = Tensor::from_f32(
            &[3, 5],
            &[
                5., -2., 5., -3., 5., 0., 8., 0., 8., -1., 2., 4., 1., 3., 6.,
            ],
        )?;
        let cases = if largest {
            [
                (
                    2_i64,
                    vec![3, 2],
                    vec![5., 5., 8., 8., 6., 4.],
                    vec![0, 2, 1, 3, 4, 1],
                ),
                (1, vec![3, 1], vec![5., 8., 6.], vec![0, 1, 4]),
            ]
        } else {
            [
                (
                    2_i64,
                    vec![2, 5],
                    vec![0., -2., 0., -3., -1., 2., 4., 1., 3., 5.],
                    vec![1, 0, 1, 0, 1, 2, 2, 2, 2, 0],
                ),
                (
                    1,
                    vec![1, 5],
                    vec![0., -2., 0., -3., -1.],
                    vec![1, 0, 1, 0, 1],
                ),
            ]
        };
        for (count, shape, values, indices) in cases {
            let k = Tensor::from_raw(DataType::Int64, vec![1], &count.to_le_bytes())?;
            let actual = session.run(&[("x", &input), ("k", &k)])?;
            anyhow::ensure!(
                actual[0].shape == shape
                    && actual[1].shape == shape
                    && actual[0].to_vec_f32() == values
                    && actual[1].to_vec_i64() == indices,
                "incorrect ML Drift TopK axis {axis} K={count}: {:?}, {:?}",
                actual[0].to_vec_f32(),
                actual[1].to_vec_i64()
            );
        }
        println!("PASS: strict FP32 TopK axis {axis} with runtime K and INT64 indices");
    }

    let mut prelu = Graph::new();
    prelu.set_opset_import(String::new(), 14);
    let x = prelu.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let slope = prelu.create_named_value("slope", DataType::Float32, static_shape([3]));
    let y = prelu.create_named_value("y", DataType::Float32, static_shape([2, 3]));
    prelu.add_input(x);
    prelu.add_input(slope);
    prelu.add_output(y);
    prelu.insert_node(Node::new(
        NodeId(0),
        "PRelu",
        vec![Some(x), Some(slope)],
        vec![y],
    ));
    let x = Tensor::from_f32(&[2, 3], &[-4., -6., 8., 4., -8., -12.])?;
    let slope = Tensor::from_f32(&[3], &[0.25, 0.5, 0.125])?;
    let actual = build(prelu)?.run(&[("x", &x), ("slope", &slope)])?[0].to_vec_f32();
    anyhow::ensure!(
        actual == [-1., -3., 8., 4., -4., -1.5],
        "incorrect ML Drift PRelu result: {actual:?}"
    );
    println!("PASS: strict PRelu with runtime broadcast slope");

    for (op, opset, shape, attribute, values, expected) in [
        (
            "Transpose",
            14,
            [3, 2],
            None,
            [1., 2., 3., 4., 5., 6.],
            vec![1., 4., 2., 5., 3., 6.],
        ),
        (
            "Softmax",
            14,
            [2, 3],
            None,
            [1., 1., 1., 3., 3., 3.],
            vec![1. / 3.; 6],
        ),
        (
            "LogSoftmax",
            14,
            [2, 3],
            None,
            [1000., 0., -1000., 500., 500., 500.],
            vec![0., -1000., -2000., -3_f32.ln(), -3_f32.ln(), -3_f32.ln()],
        ),
        (
            "LogSoftmax",
            14,
            [2, 3],
            Some(("axis", Attribute::Int(0))),
            [1000., 2000., 3000., 1000., 2000., 3000.],
            vec![-2_f32.ln(); 6],
        ),
        (
            "LogSoftmax",
            11,
            [2, 3],
            Some(("axis", Attribute::Int(0))),
            [1000.; 6],
            vec![-6_f32.ln(); 6],
        ),
        (
            "Hardmax",
            14,
            [2, 3],
            None,
            [4., 4., -1., 0., 5., 5.],
            vec![1., 0., 0., 0., 1., 0.],
        ),
        (
            "Hardmax",
            14,
            [2, 3],
            Some(("axis", Attribute::Int(0))),
            [3., 2., -1., 3., 3., -2.],
            vec![1., 0., 1., 0., 1., 0.],
        ),
        (
            "ReduceMean",
            14,
            [2, 1],
            Some(("axes", Attribute::Ints(vec![-1]))),
            [1., 2., 3., 4., 5., 6.],
            vec![2., 5.],
        ),
    ] {
        let mut layout = Graph::new();
        layout.set_opset_import(String::new(), opset);
        let source = layout.create_named_value("input", DataType::Float32, static_shape([2, 3]));
        let result = layout.create_named_value("result", DataType::Float32, static_shape(shape));
        layout.add_input(source);
        layout.add_output(result);
        let mut node = Node::new(NodeId(0), op, vec![Some(source)], vec![result]);
        if let Some((name, value)) = attribute {
            node.attributes.insert(name.into(), value);
        }
        layout.insert_node(node);
        let input = Tensor::from_f32(&[2, 3], &values)?;
        let actual = build(layout)?.run(&[("input", &input)])?[0].to_vec_f32();
        anyhow::ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 1e-6),
            "incorrect ML Drift {op} result: got {actual:?}, expected {expected:?}"
        );
        println!("PASS: strict {op}");
    }

    for expose_power in [false, true] {
        let mut model = Graph::new();
        model.set_opset_import(String::new(), 14);
        let source = model.create_named_value("base", DataType::Float32, static_shape([2, 2]));
        let exponent = model.create_named_value("exponent", DataType::Float32, static_shape([]));
        let ids = model.create_named_value("ids", DataType::Int64, static_shape([2]));
        let powers = model.create_named_value("powers", DataType::Float32, static_shape([2, 2]));
        let converted = model.create_named_value("converted", DataType::Float32, static_shape([2]));
        let mean = model.create_named_value("mean", DataType::Float32, static_shape([2, 1]));
        let root = model.create_named_value("root", DataType::Float32, static_shape([2, 1]));
        for input in [source, exponent, ids] {
            model.add_input(input);
        }
        model.add_output(root);
        model.add_output(converted);
        if expose_power {
            model.add_output(powers);
        }
        model.insert_node(Node::new(
            NodeId(0),
            "Pow",
            vec![Some(source), Some(exponent)],
            vec![powers],
        ));
        let mut cast = Node::new(NodeId(1), "Cast", vec![Some(ids)], vec![converted]);
        cast.attributes.insert("to".into(), Attribute::Int(1));
        model.insert_node(cast);
        let mut reduce = Node::new(NodeId(2), "ReduceMean", vec![Some(powers)], vec![mean]);
        reduce
            .attributes
            .insert("axes".into(), Attribute::Ints(vec![-1]));
        model.insert_node(reduce);
        model.insert_node(Node::new(NodeId(3), "Sqrt", vec![Some(mean)], vec![root]));
        let base = Tensor::from_f32(&[2, 2], &[1., 3., 5., 7.])?;
        let exponent = Tensor::from_f32(&[], &[2.])?;
        let ids = Tensor::from_i64(&[2], &[i64::MIN, 16_777_217])?;
        let before = unsafe { (region_count(), regions()) };
        let outputs =
            build(model)?.run(&[("base", &base), ("exponent", &exponent), ("ids", &ids)])?;
        let delta = if expose_power { 2 } else { 3 };
        anyhow::ensure!(
            unsafe { (region_count(), regions()) } == (before.0 + 1, before.1 + delta),
            "strict FP32 region absorbed an exposed Pow or left a private Pow separate (exposed={expose_power})"
        );
        anyhow::ensure!(
            outputs[0].shape == [2, 1]
                && outputs[0]
                    .to_vec_f32()
                    .iter()
                    .zip([5.0f32.sqrt(), 37.0f32.sqrt()])
                    .all(|(actual, expected)| (actual - expected).abs() < 5e-6)
                && outputs[1].to_vec_f32() == [i64::MIN as f32, 16_777_217i64 as f32]
                && (!expose_power
                    || (outputs[2].shape == [2, 2]
                        && outputs[2]
                            .to_vec_f32()
                            .iter()
                            .zip([1., 9., 25., 49.])
                            .all(|(actual, expected)| (actual - expected).abs() < 2e-5))),
            "strict FP32 Pow and ReduceMean produced incorrect outputs (exposed={expose_power})"
        );
    }
    println!(
        "PASS: strict FP32 Pow crosses an independent Cast into its reduction region when private"
    );

    for len in [3, 4096, 4097] {
        let mut unsqueeze = Graph::new();
        unsqueeze.set_opset_import(String::new(), 14);
        let data = unsqueeze.create_named_value("data", DataType::Int64, static_shape([len]));
        let axes = unsqueeze.create_named_value("axes", DataType::Int64, static_shape([1]));
        let output =
            unsqueeze.create_named_value("output", DataType::Int64, static_shape([len, 1]));
        unsqueeze.add_input(data);
        unsqueeze.add_output(output);
        unsqueeze.set_initializer(
            axes,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (-1i64).to_le_bytes().to_vec(),
                )
                .into(),
            ),
        );
        unsqueeze.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(data), Some(axes)],
            vec![output],
        ));
        let values: Vec<_> = [i64::MIN, 0x7fc0_0001_ffff_ffff, i64::MAX]
            .into_iter()
            .cycle()
            .take(len)
            .collect();
        let data = Tensor::from_i64(&[len], &values)?;
        let actual = build(unsqueeze)?.run(&[("data", &data)])?;
        anyhow::ensure!(
            actual[0].shape == [len, 1] && actual[0].to_vec_i64() == values,
            "incorrect ML Drift INT64 Unsqueeze bits"
        );
    }
    println!("PASS: strict INT64 Unsqueeze preserves all bits");

    let mut unsqueeze_f32 = Graph::new();
    unsqueeze_f32.set_opset_import(String::new(), 14);
    let data = unsqueeze_f32.create_named_value("data", DataType::Float32, static_shape([2, 2]));
    let axes = unsqueeze_f32.create_named_value("axes", DataType::Int64, static_shape([1]));
    let output =
        unsqueeze_f32.create_named_value("output", DataType::Float32, static_shape([2, 1, 2]));
    unsqueeze_f32.add_input(data);
    unsqueeze_f32.add_output(output);
    unsqueeze_f32.set_initializer(
        axes,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Int64, vec![1], 1i64.to_le_bytes().to_vec())
                .into(),
        ),
    );
    unsqueeze_f32.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(data), Some(axes)],
        vec![output],
    ));
    let data = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let actual = build(unsqueeze_f32)?.run(&[("data", &data)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == [1., 2., 3., 4.],
        "incorrect strict FP32 Unsqueeze"
    );
    println!("PASS: strict FP32 Unsqueeze");

    for empty_past in [false, true] {
        let mut concat = Graph::new();
        concat.set_opset_import(String::new(), 14);
        let past_tokens = usize::from(!empty_past);
        let past = concat.create_named_value(
            "past",
            DataType::Float32,
            static_shape([1, 2, past_tokens, 2]),
        );
        let current =
            concat.create_named_value("current", DataType::Float32, static_shape([1, 2, 1, 2]));
        let output = concat.create_named_value(
            "output",
            DataType::Float32,
            static_shape([1, 2, past_tokens + 1, 2]),
        );
        concat.add_input(past);
        concat.add_input(current);
        concat.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "Concat",
            vec![Some(past), Some(current)],
            vec![output],
        );
        node.attributes
            .insert("axis".into(), nxrt_ir::Attribute::Int(-2));
        concat.insert_node(node);
        let past_values: &[f32] = if empty_past { &[] } else { &[1., 2., 3., 4.] };
        let past = Tensor::from_f32(&[1, 2, past_tokens, 2], past_values)?;
        let current = Tensor::from_f32(&[1, 2, 1, 2], &[5., 6., 7., 8.])?;
        let actual = build(concat)?.run(&[("past", &past), ("current", &current)])?;
        let expected: &[f32] = if empty_past {
            &[5., 6., 7., 8.]
        } else {
            &[1., 2., 5., 6., 3., 4., 7., 8.]
        };
        anyhow::ensure!(
            actual[0].to_vec_f32() == expected,
            "incorrect strict Concat with past length {past_tokens}"
        );
    }
    println!("PASS: strict FP32 KV Concat for empty and populated past");

    let mut concat = Graph::new();
    concat.set_opset_import(String::new(), 14);
    let mut ports = Vec::new();
    let parts = [
        ("left", Tensor::from_f32(&[1, 2], &[1., 2.])?),
        ("empty", Tensor::from_f32(&[0, 2], &[])?),
        ("middle", Tensor::from_f32(&[1, 2], &[3., 4.])?),
        ("right", Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?),
    ];
    for (name, part) in &parts {
        let port =
            concat.create_named_value(*name, DataType::Float32, static_shape([part.shape[0], 2]));
        concat.add_input(port);
        ports.push(Some(port));
    }
    let output = concat.create_named_value("output", DataType::Float32, static_shape([4, 2]));
    concat.add_output(output);
    let mut node = Node::new(NodeId(0), "Concat", ports, vec![output]);
    node.attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(0));
    concat.insert_node(node);
    let feeds = parts.each_ref().map(|(name, part)| (*name, part));
    let actual = build(concat)?.run(&feeds)?;
    anyhow::ensure!(
        actual[0].shape == [4, 2] && actual[0].to_vec_f32() == [1., 2., 3., 4., 5., 6., 7., 8.],
        "incorrect strict variadic FP32 Concat with an empty middle input"
    );
    println!("PASS: strict variadic FP32 Concat with an empty middle input");

    let mut index_concat = Graph::new();
    index_concat.set_opset_import(String::new(), 14);
    let width = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0));
    let result_width = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(1));
    let left = index_concat.create_named_value(
        "left",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(2), width],
    );
    let right = index_concat.create_named_value("right", DataType::Int64, static_shape([2, 1]));
    let joined = index_concat.create_named_value(
        "joined",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(2), result_width],
    );
    index_concat.add_input(left);
    index_concat.add_input(right);
    index_concat.add_output(joined);
    let mut node = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(left), Some(right)],
        vec![joined],
    );
    node.attributes.insert("axis".into(), Attribute::Int(-1));
    index_concat.insert_node(node);
    let mut session = build(index_concat)?;
    anyhow::ensure!(
        session
            .graph()
            .nodes()
            .values()
            .all(|node| node.op_type == "NativePluginFused"),
        "dynamic INT64 Concat was not placed in Drift"
    );
    let rhs = Tensor::from_i64(&[2, 1], &[i64::MAX, i64::MIN])?;
    for columns in [1, 3, 0, 1] {
        let values = [i64::MIN, 9_007_199_254_740_993, -17, 23, 65_537, -3];
        let left = Tensor::from_i64(&[2, columns], &values[..columns * 2])?;
        let actual = session.run(&[("left", &left), ("right", &rhs)])?;
        let expected = values[..columns]
            .iter()
            .copied()
            .chain([i64::MAX])
            .chain(values[columns..columns * 2].iter().copied())
            .chain([i64::MIN])
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>();
        anyhow::ensure!(
            actual[0].shape == [2, columns + 1] && actual[0].as_bytes() == expected,
            "INT64 Concat changed exact words for width {columns}"
        );
    }
    println!("PASS: Drift INT64 Concat with dynamic odd and empty channel dimensions");

    let mut reshape = Graph::new();
    reshape.set_opset_import(String::new(), 14);
    let rows = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0));
    let data = reshape.create_named_value(
        "data",
        DataType::Float32,
        vec![rows, nxrt_ir::Dim::Static(3)],
    );
    let target = reshape.create_named_value("target", DataType::Int64, static_shape([3]));
    let output = reshape.create_named_value(
        "output",
        DataType::Float32,
        vec![rows, nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Static(3)],
    );
    reshape.add_input(data);
    reshape.add_input(target);
    reshape.add_output(output);
    reshape.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(data), Some(target)],
        vec![output],
    ));
    let values = [
        f32::from_bits(0x7fc0_1337),
        -0.0,
        3.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        6.0,
    ];
    let data = Tensor::from_f32(&[2, 3], &values)?;
    let target = Tensor::from_i64(&[3], &[0, 1, -1])?;
    let actual = build(reshape)?.run(&[("data", &data), ("target", &target)])?;
    anyhow::ensure!(
        actual[0]
            .to_vec_f32()
            .iter()
            .map(|value| value.to_bits())
            .eq(values.map(f32::to_bits)),
        "incorrect strict FP32 Reshape bits"
    );
    println!("PASS: strict FP32 Reshape preserves bits with dynamic target shape");

    // The runtime shape operand keeps Reshape out of a static shader region,
    // so the routed executor can transfer the first Neg's intermediate.
    let mut view_chain = Graph::new();
    view_chain.set_opset_import(String::new(), 14);
    let x = view_chain.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let target = view_chain.create_named_value("target", DataType::Int64, static_shape([2]));
    let first = view_chain.create_value(DataType::Float32, static_shape([2, 3]));
    let view = view_chain.create_value(DataType::Float32, static_shape([3, 2]));
    let result = view_chain.create_named_value("result", DataType::Float32, static_shape([3, 2]));
    view_chain.add_input(x);
    view_chain.add_input(target);
    view_chain.add_output(result);
    for (op, inputs, output) in [
        ("Neg", vec![Some(x)], first),
        ("Reshape", vec![Some(first), Some(target)], view),
        ("Neg", vec![Some(view)], result),
    ] {
        view_chain.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
    }
    let mut session = build(view_chain)?;
    anyhow::ensure!(
        session.graph().nodes().len() == 1
            && session
                .graph()
                .nodes()
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
        "routed layout regression requires one partition containing all three operators"
    );
    let x = Tensor::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.])?;
    let target = Tensor::from_i64(&[2], &[3, 2])?;
    let result = session.run(&[("x", &x), ("target", &target)])?;
    anyhow::ensure!(
        result[0].shape == [3, 2] && result[0].to_vec_f32() == [1., 2., 3., 4., 5., 6.],
        "routed internal Reshape changed the forwarded data"
    );
    println!("PASS: routed Neg → Reshape → Neg preserves data in one Drift partition");

    let mut dynamic_add = Graph::new();
    dynamic_add.set_opset_import(String::new(), 14);
    let shape = vec![
        nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)),
        nxrt_ir::Dim::Static(3),
    ];
    let left = dynamic_add.create_named_value("left", DataType::Float32, shape.clone());
    let right = dynamic_add.create_named_value("right", DataType::Float32, static_shape([3]));
    let sum = dynamic_add.create_named_value("sum", DataType::Float32, shape);
    dynamic_add.add_input(left);
    dynamic_add.add_input(right);
    dynamic_add.add_output(sum);
    dynamic_add.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(left), Some(right)],
        vec![sum],
    ));
    let mut session = build(dynamic_add)?;
    anyhow::ensure!(
        session
            .graph()
            .nodes()
            .values()
            .all(|node| node.op_type == "NativePluginFused"),
        "dynamic Add must execute in Drift"
    );
    let right = Tensor::from_f32(&[3], &[10., 20., 30.])?;
    for rows in [1, 2, 0, 1] {
        let left = Tensor::from_f32(&[rows, 3], &vec![1.; rows * 3])?;
        let output = session.run(&[("left", &left), ("right", &right)])?;
        anyhow::ensure!(
            output[0].shape == [rows, 3] && output[0].to_vec_f32() == [11., 21., 31.].repeat(rows),
            "dynamic Drift Add differs at {rows} rows"
        );
    }
    println!("PASS: Drift FP32 Add rebinds dynamic broadcast shapes including empty batches");

    let mut softmax_graph = Graph::new();
    softmax_graph.set_opset_import(String::new(), 18);
    let shape = vec![
        nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)),
        nxrt_ir::Dim::Static(3),
    ];
    let x = softmax_graph.create_named_value("x", DataType::Float32, shape.clone());
    let y = softmax_graph.create_named_value("y", DataType::Float32, shape);
    softmax_graph.add_input(x);
    softmax_graph.add_output(y);
    softmax_graph.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
    let mut session = build(softmax_graph)?;
    anyhow::ensure!(
        session
            .graph()
            .nodes()
            .values()
            .all(|node| node.op_type == "NativePluginFused"),
        "dynamic Softmax must execute in Drift"
    );
    let sum = 1.0 + 1.0f32.exp() + 2.0f32.exp();
    let expected = [1.0 / sum, 1.0f32.exp() / sum, 2.0f32.exp() / sum];
    for rows in [1, 2, 0, 1] {
        let input = Tensor::from_f32(&[rows, 3], &[0., 1., 2.].repeat(rows))?;
        let output = session.run(&[("x", &input)])?;
        anyhow::ensure!(
            output[0].shape == [rows, 3]
                && output[0]
                    .to_vec_f32()
                    .iter()
                    .zip(expected.iter().cycle())
                    .all(|(a, b)| (a - b).abs() < 1e-6),
            "dynamic Softmax gave wrong values for {rows} rows"
        );
    }
    println!("PASS: Drift Softmax specializes dynamic rows and empty batches");

    for (op, reference) in [
        ("Add", i64::wrapping_add as fn(i64, i64) -> i64),
        ("Sub", i64::wrapping_sub),
        ("Mul", i64::wrapping_mul),
        ("Div", |left, right| {
            if right == 0 {
                0
            } else {
                left.wrapping_div(right)
            }
        }),
        ("Min", i64::min),
        ("Max", i64::max),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let shape = vec![
            nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)),
            nxrt_ir::Dim::Static(3),
        ];
        let x = graph.create_named_value("x", DataType::Int64, shape.clone());
        let y = graph.create_named_value("y", DataType::Int64, static_shape([3]));
        let output = graph.create_named_value("out", DataType::Int64, shape);
        graph.add_input(x);
        graph.add_input(y);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            vec![Some(x), Some(y)],
            vec![output],
        ));
        let mut session = build(graph)?;
        anyhow::ensure!(
            session
                .graph()
                .nodes()
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
            "dynamic INT64 {op} was not placed in Drift"
        );
        let values = [i64::MIN, i64::MAX, 0xffff_ffff, -17, 4_294_967_297, 3].repeat(11);
        for rhs in [[-33_333_339i64, 2, 0xffff_fffd], [-1, 0, 1_i64 << 40]] {
            let y = Tensor::from_i64(&[3], &rhs)?;
            for rows in [2, 1, 0, 22, 2] {
                let x = Tensor::from_i64(&[rows, 3], &values[..rows * 3])?;
                let output = session.run(&[("x", &x), ("y", &y)])?;
                let expected = values[..rows * 3]
                    .iter()
                    .zip(rhs.iter().cycle())
                    .flat_map(|(&x, &y)| reference(x, y).to_le_bytes())
                    .collect::<Vec<_>>();
                anyhow::ensure!(
                    output[0].shape == [rows, 3] && output[0].as_bytes() == expected,
                    "dynamic INT64 {op} gave the wrong words for {rows} rows"
                );
            }
        }
        println!("PASS: Drift INT64 {op} preserves exact broadcast arithmetic");
    }

    let mut cast = Graph::new();
    cast.set_opset_import(String::new(), 14);
    let mut values = vec![0, 1, -1, i64::MIN, i64::MAX, 16_777_217, 16_777_219];
    for shift in 1..=39 {
        let halfway = (8_388_608_i64 << shift) + (1 << (shift - 1));
        values.extend([halfway - 1, halfway, halfway + 1, -halfway]);
    }
    let shape = [values.len()];
    let data = cast.create_named_value("data", DataType::Int64, static_shape(shape));
    let output = cast.create_named_value("output", DataType::Float32, static_shape(shape));
    cast.add_input(data);
    cast.add_output(output);
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(data)], vec![output]);
    node.attributes
        .insert("to".into(), nxrt_ir::Attribute::Int(1));
    cast.insert_node(node);
    let data = Tensor::from_i64(&shape, &values)?;
    let actual = build(cast)?.run(&[("data", &data)])?;
    anyhow::ensure!(
        actual[0]
            .to_vec_f32()
            .iter()
            .map(|value| value.to_bits())
            .eq(values.into_iter().map(|value| (value as f32).to_bits())),
        "strict INT64 Cast disagrees with round-to-nearest-even reference"
    );
    let mut cast_view = Graph::new();
    cast_view.set_opset_import(String::new(), 14);
    let data = cast_view.create_named_value("data", DataType::Int64, static_shape([3]));
    let axes = cast_view.create_named_value("axes", DataType::Int64, static_shape([1]));
    let view = cast_view.create_named_value("view", DataType::Int64, static_shape([3, 1]));
    let output = cast_view.create_named_value("output", DataType::Float32, static_shape([3, 1]));
    cast_view.add_input(data);
    cast_view.add_output(output);
    cast_view.set_initializer(
        axes,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Int64, vec![1], vec![255; 8]).into(),
        ),
    );
    cast_view.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(data), Some(axes)],
        vec![view],
    ));
    let mut cast = Node::new(NodeId(1), "Cast", vec![Some(view)], vec![output]);
    cast.attributes
        .insert("to".into(), nxrt_ir::Attribute::Int(1));
    cast_view.insert_node(cast);
    let integers = [i64::MIN, 16_777_217, i64::MAX];
    let data = Tensor::from_i64(&[3], &integers)?;
    let outputs = build(cast_view)?.run(&[("data", &data)])?;
    anyhow::ensure!(
        outputs[0].shape == [3, 1] && outputs[0].to_vec_f32() == integers.map(|x| x as f32)
    );
    println!("PASS: strict INT64 view followed by Cast uses the declared output geometry");
    println!("PASS: strict INT64 to FP32 Cast, including ties and extrema");

    let mut rotary = Graph::new();
    rotary.set_opset_import(String::new(), 14);
    let positions = rotary.create_named_value("positions", DataType::Int64, static_shape([2, 3]));
    let axes = rotary.create_named_value("axes", DataType::Int64, static_shape([1]));
    let expanded = rotary.create_named_value("expanded", DataType::Int64, static_shape([2, 1, 3]));
    let converted =
        rotary.create_named_value("converted", DataType::Float32, static_shape([2, 1, 3]));
    let rotary_weights =
        rotary.create_named_value("weights", DataType::Float32, static_shape([2, 2, 1]));
    let output = rotary.create_named_value("output", DataType::Float32, static_shape([2, 2, 3]));
    rotary.add_input(positions);
    rotary.add_input(rotary_weights);
    rotary.add_output(output);
    rotary.set_initializer(
        axes,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Int64, vec![1], 1_i64.to_le_bytes().to_vec())
                .into(),
        ),
    );
    rotary.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(positions), Some(axes)],
        vec![expanded],
    ));
    let mut cast = Node::new(NodeId(1), "Cast", vec![Some(expanded)], vec![converted]);
    cast.attributes
        .insert("to".into(), nxrt_ir::Attribute::Int(1));
    rotary.insert_node(cast);
    rotary.insert_node(Node::new(
        NodeId(2),
        "MatMul",
        vec![Some(rotary_weights), Some(converted)],
        vec![output],
    ));
    let positions = [
        i64::MIN,
        16_777_217,
        16_777_219,
        i64::MAX,
        -16_777_217,
        -16_777_219,
    ];
    let raw = Tensor::from_i64(&[2, 3], &positions)?;
    let rotary_weights = Tensor::from_f32(&[2, 2, 1], &[1.0, -1.0, 1.0, -1.0])?;
    let expected: Vec<_> = positions
        .chunks_exact(3)
        .flat_map(|batch| {
            [1.0, -1.0].into_iter().flat_map(move |weight| {
                batch
                    .iter()
                    .map(move |&position| (position as f32 * weight).to_bits())
            })
        })
        .collect();
    let before = unsafe { region_count() };
    let result =
        build(rotary.clone())?.run(&[("positions", &raw), ("weights", &rotary_weights)])?;
    anyhow::ensure!(
        unsafe { region_count() } > before,
        "INT64 CastView feeding MatMul was not compiled as a Drift region"
    );
    anyhow::ensure!(
        result[0].shape == [2, 2, 3]
            && result[0]
                .to_vec_f32()
                .into_iter()
                .map(f32::to_bits)
                .eq(expected),
        "strict INT64 CastView MatMul changed shape or FP32 rounding"
    );
    rotary.add_output(converted);
    let result = build(rotary)?.run(&[("positions", &raw), ("weights", &rotary_weights)])?;
    anyhow::ensure!(
        result[1].shape == [2, 1, 3]
            && result[1]
                .to_vec_f32()
                .into_iter()
                .map(f32::to_bits)
                .eq(positions.map(|position| (position as f32).to_bits())),
        "shared INT64 CastView output was lost or rounded incorrectly"
    );
    println!("PASS: strict typed INT64 CastView MatMul region and exposed CastView control");

    let mut mask = Graph::new();
    mask.set_opset_import(String::new(), 14);
    let ids = mask.create_named_value("ids", DataType::Int64, static_shape([2, 3]));
    let axes = mask.create_named_value("axes", DataType::Int64, static_shape([2]));
    let expand = mask.create_named_value("expand", DataType::Int64, static_shape([2, 1, 1, 3]));
    let converted =
        mask.create_named_value("converted", DataType::Float32, static_shape([2, 1, 1, 3]));
    let base = mask.create_named_value("base", DataType::Float32, static_shape([2, 1, 2, 3]));
    let added = mask.create_named_value("added", DataType::Float32, static_shape([2, 1, 2, 3]));
    let condition =
        mask.create_named_value("condition", DataType::Bool, static_shape([2, 1, 2, 3]));
    let output = mask.create_named_value("output", DataType::Float32, static_shape([2, 1, 2, 3]));
    let zero = mask.create_named_value("zero", DataType::Float32, static_shape([]));
    let masked = mask.create_named_value("masked", DataType::Float32, static_shape([]));
    for input in [ids, base, zero, masked] {
        mask.add_input(input);
    }
    mask.add_output(output);
    mask.set_initializer(
        axes,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [1_i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    mask.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(ids), Some(axes)],
        vec![expand],
    ));
    let mut cast = Node::new(NodeId(1), "Cast", vec![Some(expand)], vec![converted]);
    cast.attributes.insert("to".into(), Attribute::Int(1));
    mask.insert_node(cast);
    mask.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(base), Some(converted)],
        vec![added],
    ));
    mask.insert_node(Node::new(
        NodeId(3),
        "Equal",
        vec![Some(added), Some(zero)],
        vec![condition],
    ));
    mask.insert_node(Node::new(
        NodeId(4),
        "Where",
        vec![Some(condition), Some(masked), Some(base)],
        vec![output],
    ));
    let ids = Tensor::from_i64(
        &[2, 3],
        &[16_777_217, 16_777_219, 0, -16_777_217, -16_777_219, 1],
    )?;
    let bases = [
        -16_777_216.,
        -16_777_220.,
        0.,
        3.,
        4.,
        5.,
        16_777_216.,
        16_777_220.,
        -1.,
        6.,
        7.,
        8.,
    ];
    let base = Tensor::from_f32(&[2, 1, 2, 3], &bases)?;
    let zero = Tensor::from_f32(&[], &[0.0])?;
    let masked = Tensor::from_f32(&[], &[-99.0])?;
    let before = unsafe { (region_count(), regions()) };
    let result = build(mask)?.run(&[
        ("ids", &ids),
        ("base", &base),
        ("zero", &zero),
        ("masked", &masked),
    ])?;
    anyhow::ensure!(
        unsafe { (region_count(), regions()) } == (before.0 + 1, before.1 + 2)
            && result[0].shape == [2, 1, 2, 3]
            && result[0].to_vec_f32()
                == [-99., -99., -99., 3., 4., 5., -99., -99., -99., 6., 7., 8.],
        "strict INT64 CastView Add/Equal/Where changed broadcasting or rounding"
    );
    println!(
        "PASS: strict broadcast INT64 CastView Add/Equal/Where preserves batch and exact FP32 rounding"
    );

    for (input_shape, target_shape, result_shape) in [
        (&[2, 1][..], &[3, 1, 2][..], &[3, 2, 2][..]),
        (
            &[1, 1, 1, 2, 1][..],
            &[1, 1, 3, 1, 2][..],
            &[1, 1, 3, 2, 2][..],
        ),
    ] {
        let mut expand = Graph::new();
        expand.set_opset_import(String::new(), 14);
        let data = expand.create_named_value(
            "data",
            DataType::Float32,
            static_shape(input_shape.iter().copied()),
        );
        let target = expand.create_named_value(
            "target",
            DataType::Int64,
            static_shape([target_shape.len()]),
        );
        let output = expand.create_named_value(
            "output",
            DataType::Float32,
            static_shape(result_shape.iter().copied()),
        );
        expand.add_input(data);
        expand.add_input(target);
        expand.add_output(output);
        expand.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(data), Some(target)],
            vec![output],
        ));
        let data = Tensor::from_f32(input_shape, &[1., 2.])?;
        let target = Tensor::from_i64(&[target_shape.len()], target_shape)?;
        let actual = build(expand)?.run(&[("data", &data), ("target", &target)])?;
        anyhow::ensure!(
            actual[0].to_vec_f32() == [1., 1., 2., 2.].repeat(3),
            "incorrect strict FP32 Expand with target {target_shape:?}"
        );
    }
    println!("PASS: strict FP32 Expand with multidirectional and rank-five broadcasting");

    let mut selection = Graph::new();
    selection.set_opset_import(String::new(), 14);
    let left = selection.create_named_value("left", DataType::Float32, static_shape([2, 2]));
    let right = selection.create_named_value("right", DataType::Float32, static_shape([2]));
    let x = selection.create_named_value("x", DataType::Float32, static_shape([]));
    let cond = selection.create_named_value("cond", DataType::Bool, static_shape([2, 2]));
    let output = selection.create_named_value("output", DataType::Float32, static_shape([2, 2]));
    let mask = selection.create_named_value("mask", DataType::Float32, static_shape([2, 2]));
    selection.add_input(left);
    selection.add_input(right);
    selection.add_input(x);
    selection.add_output(output);
    selection.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(left), Some(right)],
        vec![cond],
    ));
    selection.insert_node(Node::new(
        NodeId(1),
        "Where",
        vec![Some(cond), Some(x), Some(left)],
        vec![output],
    ));
    let fused_selection = selection.clone();
    selection.add_output(mask);
    let mut cast = Node::new(NodeId(2), "Cast", vec![Some(cond)], vec![mask]);
    cast.attributes
        .insert("to".into(), nxrt_ir::Attribute::Int(1));
    selection.insert_node(cast);
    let left = Tensor::from_f32(&[2, 2], &[-0.0, 3.0, 4.0, f32::NAN])?;
    let right = Tensor::from_f32(&[2], &[0.0, f32::NAN])?;
    let x = Tensor::from_f32(&[], &[-9.0])?;
    let actual = build(selection)?.run(&[("left", &left), ("right", &right), ("x", &x)])?;
    anyhow::ensure!(
        actual[1].to_vec_f32() == [1., 0., 0., 0.],
        "strict BOOL to FP32 Cast mismatch"
    );
    let actual = actual[0].to_vec_f32();
    anyhow::ensure!(
        actual[..3] == [-9., 3., 4.] && actual[3].is_nan(),
        "strict FP32 Equal/Where selection mismatch"
    );
    let fused = build(fused_selection)?.run(&[("left", &left), ("right", &right), ("x", &x)])?;
    let fused = fused[0].to_vec_f32();
    anyhow::ensure!(
        fused[..3] == actual[..3] && fused[3].is_nan(),
        "strict fused FP32 Equal/Where selection mismatch"
    );
    println!("PASS: strict broadcast FP32 Equal/Where with fused and shared predicates");

    let mut index_select = Graph::new();
    index_select.set_opset_import(String::new(), 18);
    let rows = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0));
    let shape = vec![rows, nxrt_ir::Dim::Static(3)];
    let x = index_select.create_named_value("x", DataType::Int64, shape.clone());
    let rhs = index_select.create_named_value("rhs", DataType::Int64, static_shape([3]));
    let mask = index_select.create_value(DataType::Bool, shape.clone());
    let output = index_select.create_named_value("out", DataType::Int64, shape);
    index_select.add_input(x);
    index_select.add_input(rhs);
    index_select.add_output(output);
    index_select.insert_node(Node::new(
        NodeId(0),
        "Less",
        vec![Some(x), Some(rhs)],
        vec![mask],
    ));
    index_select.insert_node(Node::new(
        NodeId(0),
        "Where",
        vec![Some(mask), Some(x), Some(rhs)],
        vec![output],
    ));
    let mut session = build(index_select)?;
    anyhow::ensure!(
        session.graph().nodes().len() == 1
            && session
                .graph()
                .nodes()
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
        "dynamic INT64 Less and Where must share the Drift partition"
    );
    let values = [
        i64::MAX,
        -1,
        (1_i64 << 32) + 2,
        i64::MIN,
        -4,
        (1_i64 << 32) + 1,
    ]
    .repeat(11);
    let rhs = [i64::MIN, -3, (1_i64 << 32) + 1];
    let bound = Tensor::from_i64(&[3], &rhs)?;
    for rows in [1, 2, 0, 22, 2] {
        let source = Tensor::from_i64(&[rows, 3], &values[..rows * 3])?;
        let result = session.run(&[("x", &source), ("rhs", &bound)])?;
        let expected = values[..rows * 3]
            .iter()
            .zip(rhs.iter().cycle())
            .flat_map(|(&x, &y)| x.min(y).to_le_bytes())
            .collect::<Vec<_>>();
        anyhow::ensure!(
            result[0].shape == [rows, 3] && result[0].as_bytes() == expected,
            "dynamic INT64 Less and Where differ for {rows} rows"
        );
    }
    println!("PASS: Drift INT64 Less and Where preserve exact signed comparisons and odd widths");

    // SAFETY: the region diagnostic remains backed by the live library.
    check_stable_unary(build)?;
    check_log_cum_sum_exp(build)?;
    check_grouped_matmul(build)?;
    check_unary_math(build, || unsafe { region_count() })?;
    let mut squeeze = Graph::new();
    squeeze.set_opset_import(String::new(), 13);
    let input = squeeze.create_named_value("data", DataType::Float32, static_shape([1, 2, 1, 5]));
    let axes = squeeze.create_named_value("axes", DataType::Int64, static_shape([2]));
    let output = squeeze.create_named_value("output", DataType::Float32, static_shape([2, 5]));
    squeeze.add_input(input);
    squeeze.add_input(axes);
    squeeze.add_output(output);
    squeeze.insert_node(Node::new(
        NodeId(0),
        "Squeeze",
        vec![Some(input), Some(axes)],
        vec![output],
    ));
    let values: Vec<f32> = (0..10).map(|value| value as f32).collect();
    let data = Tensor::from_f32(&[1, 2, 1, 5], &values)?;
    let axes = Tensor::from_i64(&[2], &[0, -2])?;
    let result = build(squeeze)?.run(&[("data", &data), ("axes", &axes)])?;
    anyhow::ensure!(
        result[0].to_vec_f32() == values,
        "strict Squeeze changed tensor values"
    );
    println!("PASS: strict FP32 Squeeze with runtime negative axes");

    for (op, output_shape, axis) in [
        ("Flatten", vec![2, 5], Some(-1)),
        ("Squeeze", vec![2, 5], None),
        ("Identity", vec![1, 2, 1, 5], None),
    ] {
        let mut view = Graph::new();
        view.set_opset_import(String::new(), 18);
        let input = view.create_named_value("data", DataType::Float32, static_shape([1, 2, 1, 5]));
        let output =
            view.create_named_value("output", DataType::Float32, static_shape(output_shape));
        view.add_input(input);
        view.add_output(output);
        let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
        if let Some(axis) = axis {
            node.attributes.insert("axis".into(), Attribute::Int(axis));
        }
        view.insert_node(node);
        let result = build(view)
            .map_err(|error| anyhow::anyhow!("strict {op} Session: {error:#}"))?
            .run(&[("data", &data)])?;
        anyhow::ensure!(
            result[0].to_vec_f32() == values,
            "strict {op} changed tensor values"
        );
        println!("PASS: strict FP32 {op} with one input");
    }

    check_predicates(build)?;
    check_bitwise(build)?;
    check_float_mod(build)?;
    check_cast_like(build)?;
    check_bit_cast(build)?;
    check_reverse_sequence(build)?;
    check_lp_pool(build)?;
    check_center_crop_pad(build)?;
    check_group_normalization(build)?;
    check_high_rank_transpose(build)?;
    check_eye_like(build)?;
    check_shape_metadata(build)?;
    check_dropout(build)?;
    check_compress(build)?;
    check_scatter_elements(build)?;
    check_scatter_nd(build)?;
    check_scatter_words(build)?;
    check_tensor_scatter(build)?;
    check_reductions(build)?;
    check_gemm(build)?;
    check_fused_matmul(build)?;
    check_variadic(build)?;
    check_normalization(build)?;
    check_packed_layer_normalization(build)?;
    check_packed_rms_normalization(build)?;
    check_packed_instance_normalization(build)?;
    check_packed_group_normalization(build)?;
    check_skip_normalization(build)?;
    check_lp_normalization(build)?;
    check_packed_lp_normalization(build)?;
    check_packed_softmax(build)?;
    check_mean_variance_normalization(build)?;
    check_lrn(build)?;
    check_dequantize(build)?;
    check_quantize(build)?;
    check_dynamic_quantize(build)?;
    check_matmul_integer(build)?;
    check_packed_ssm(build)?;
    check_gated_delta_prefill(build)?;
    check_linear_attention(build)?;
    check_causal_conv_with_state(build)?;
    check_gather_block_quantized(build)?;
    check_resident_gather_block_quantized(build, || unsafe { weights() })?;
    check_quantized_conv(build)?;
    check_qlinear_matmul(build)?;
    check_matmul_nbits(build)?;
    check_block_fp8_matmul(build)?;
    check_block_fp4_matmul(build)?;
    check_rotary(build)?;
    check_mrotary(build)?;
    check_mrotary_packed(build)?;
    check_attention(build)?;
    check_multi_head_attention(build)?;
    check_packed_attention(build)?;
    check_paged_attention_binding(build)?;
    check_cdist_and_inverse(build)?;
    check_matrix_cpu_fallback(build, &path, &device)?;
    check_sum_to_shape(build)?;
    check_attention_vjp(build)?;
    check_sum_to_shape_model_bytes(&path, &device)?;
    check_verified_onnax_attention_model_bytes(&path, &device)?;
    check_verified_onnax_causal_dv(&path, &device)?;
    check_verified_onnax_centered_pullback(&path, &device)?;
    check_verified_onnax_masked_implicit(&path, &device)?;
    check_verified_onnax_opset_range(&path, &device)?;
    check_paged_latent_attention_binding(build)?;
    check_paged_attention_options(build)?;
    check_external_attention(build)?;
    check_group_query_attention(build)?;
    check_gated_operations(build)?;
    check_linear_attention_gate(build)?;
    check_global_pooling(build)?;
    check_channel_normalization(build)?;
    check_clip(build)?;
    check_cumsum(build)?;
    check_cumprod(build)?;
    check_attr_activations(build)?;
    check_shrink_and_bias_gelu(build)?;
    let mut tile = Graph::new();
    tile.set_opset_import(String::new(), 18);
    let source = tile.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let repeat = tile.create_named_value("repeat", DataType::Int64, static_shape([2]));
    let output = tile.create_named_value("y", DataType::Float32, static_shape([64, 192]));
    tile.add_input(source);
    tile.add_input(repeat);
    tile.add_output(output);
    tile.insert_node(Node::new(
        NodeId(0),
        "Tile",
        vec![Some(source), Some(repeat)],
        vec![output],
    ));
    let data = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let repeats = Tensor::from_i64(&[2], &[32, 96])?;
    let actual = build(tile)?.run(&[("x", &data), ("repeat", &repeats)])?;
    // Exceed the small-output host layout limit to exercise Metal Tile.
    let mut expected = [1., 2.].repeat(96);
    expected.extend([3., 4.].repeat(96));
    let expected = expected.repeat(32);
    anyhow::ensure!(
        actual[0].to_vec_f32() == expected,
        "strict Tile did not repeat both dimensions"
    );
    println!("PASS: strict FP32 Tile repeats two nonsingleton axes");

    check_conv2d(build)?;
    check_space_depth(build)?;
    check_top_k_payloads(&path, &device)?;
    check_range(build)?;
    check_float_range(build)?;
    check_one_hot(build)?;
    check_signal_windows(build)?;
    check_stft(build)?;
    check_dft(build)?;
    check_det(build)?;
    check_det_fp16(build)?;
    check_einsum(build)?;
    check_tfidf(build)?;
    check_ml_preprocess(build)?;
    check_ml_features(build)?;
    check_label_encoder(build)?;
    check_one_hot_encoder(build)?;
    check_packed_codecs(build)?;
    check_qmoe(build, || unsafe { weights() })?;
    check_linear_regressor(build)?;
    check_linear_classifier(build)?;
    check_elementary_contrib(build)?;
    check_narrow_add(build)?;
    check_svm_regressor(build)?;
    check_svm_classifier(build)?;
    check_control_flow(build)?;
    check_structural_values(build)?;
    check_classification_losses(build)?;
    check_gated_recurrence(build)?;
    check_rnn(build)?;
    check_random_generation(build)?;
    check_gpu_sampling(build)?;
    check_unique(build)?;
    check_non_max_suppression(build)?;
    check_nonzero(build)?;
    check_image_decoder(build)?;
    check_max_unpool(build)?;
    check_max_roi_pool(build)?;
    check_roi_align(build)?;
    check_resize(build)?;
    check_narrow_resize(build)?;
    check_grid_sample(build)?;
    check_deform_conv(build)?;
    check_deform_conv_packed16(build)?;
    check_col2im(build)?;
    check_affine_grid(build)?;
    check_mel_weight_matrix(build)?;
    check_upsample(build)?;
    check_trigonometry(build)?;
    check_pow(build)?;
    check_gather(build)?;
    check_gather_elements(build)?;
    check_window_pool(build)?;
    let mut gather_nd = Graph::new();
    gather_nd.set_opset_import(String::new(), 18);
    let x = gather_nd.create_named_value("data", DataType::Float32, static_shape([2, 2, 3, 2]));
    let count = Dim::Symbolic(gather_nd.intern_symbol("index_count"));
    let ids = gather_nd.create_named_value(
        "indices",
        DataType::Int64,
        vec![Dim::Static(2), count, Dim::Static(2)],
    );
    let y = gather_nd.create_named_value(
        "output",
        DataType::Float32,
        vec![Dim::Static(2), count, Dim::Static(2)],
    );
    gather_nd.add_input(x);
    gather_nd.add_input(ids);
    gather_nd.add_output(y);
    let mut node = Node::new(NodeId(0), "GatherND", vec![Some(x), Some(ids)], vec![y]);
    node.attributes
        .insert("batch_dims".into(), Attribute::Int(1));
    gather_nd.insert_node(node);
    let values: Vec<_> = (1..=24).map(|value| value as f32).collect();
    let data = Tensor::from_f32(&[2, 2, 3, 2], &values)?;
    let indices = Tensor::from_i64(&[2, 2, 2], &[0, 1, -1, -1, 1, 0, 0, -1])?;
    let mut session = build(gather_nd)?;
    let result = session.run(&[("data", &data), ("indices", &indices)])?;
    anyhow::ensure!(
        result[0].to_vec_f32() == [3., 4., 11., 12., 19., 20., 17., 18.],
        "strict GatherND changed batch, tuple or slice order"
    );
    let indices = Tensor::from_i64(&[2, 1, 2], &[0, 1, 1, 0])?;
    let result = session.run(&[("data", &data), ("indices", &indices)])?;
    anyhow::ensure!(
        result[0].to_vec_f32() == [3., 4., 19., 20.],
        "strict GatherND with a changed tuple count differs"
    );
    println!("PASS: strict FP32 GatherND with batch dimensions and negative tuple indices");
    let mut gather_int = Graph::new();
    gather_int.set_opset_import(String::new(), 29);
    let x = gather_int.create_named_value("data", DataType::Int64, static_shape([2, 2]));
    let ids = gather_int.create_named_value("indices", DataType::Int32, static_shape([5, 1]));
    let y = gather_int.create_named_value("output", DataType::Int64, static_shape([5, 2]));
    gather_int.add_input(x);
    gather_int.add_input(ids);
    gather_int.add_output(y);
    gather_int.insert_node(Node::new(
        NodeId(0),
        "GatherND",
        vec![Some(x), Some(ids)],
        vec![y],
    ));
    let values = [i64::MIN, 9_007_199_254_740_993, -2, i64::MAX];
    let data = Tensor::from_i64(&[2, 2], &values)?;
    let indices = Tensor::from_raw(
        DataType::Int32,
        vec![5, 1],
        &[-1i32, 0, 1, 0, 0].map(i32::to_le_bytes).concat(),
    )?;
    let result = build(gather_int)?.run(&[("data", &data), ("indices", &indices)])?;
    let expected: Vec<_> = [1, 0, 1, 0, 0]
        .into_iter()
        .flat_map(|row| {
            values[row * 2..row * 2 + 2]
                .iter()
                .flat_map(|value| value.to_le_bytes())
        })
        .collect();
    anyhow::ensure!(
        result[0].dtype == DataType::Int64
            && result[0].shape == [5, 2]
            && result[0].as_bytes() == expected,
        "strict GatherND-29 changed raw INT64 words"
    );
    println!("PASS: strict GatherND-29 preserves INT64 values with repeated INT32 tuple indices");

    check_split(build)?;
    check_pad(build)?;
    check_conv_transpose(build)?;
    check_trilu(build)?;

    let mut slice = Graph::new();
    slice.set_opset_import(String::new(), 14);
    let rows = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0));
    let data = slice.create_named_value(
        "data",
        DataType::Float32,
        vec![rows, nxrt_ir::Dim::Static(5)],
    );
    let bounds: Vec<_> = ["starts", "ends", "axes", "steps"]
        .into_iter()
        .map(|name| slice.create_named_value(name, DataType::Int64, static_shape([1])))
        .collect();
    let output = slice.create_named_value(
        "output",
        DataType::Float32,
        vec![rows, nxrt_ir::Dim::Static(3)],
    );
    slice.add_input(data);
    for &input in &bounds {
        slice.add_input(input);
    }
    slice.add_output(output);
    slice.insert_node(Node::new(
        NodeId(0),
        "Slice",
        std::iter::once(Some(data))
            .chain(bounds.into_iter().map(Some))
            .collect(),
        vec![output],
    ));
    let mut slice = build(slice)?;
    let data = Tensor::from_f32(&[2, 5], &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10.])?;
    let axis = Tensor::from_i64(&[1], &[-1])?;
    for (start, end, step, expected) in [
        (0, i64::MAX, 2, [1., 3., 5., 6., 8., 10.]),
        (-1, i64::MIN, -2, [5., 3., 1., 10., 8., 6.]),
        (0, i64::MAX, 2, [1., 3., 5., 6., 8., 10.]),
    ] {
        let start = Tensor::from_i64(&[1], &[start])?;
        let end = Tensor::from_i64(&[1], &[end])?;
        let step = Tensor::from_i64(&[1], &[step])?;
        let actual = slice.run(&[
            ("data", &data),
            ("starts", &start),
            ("ends", &end),
            ("axes", &axis),
            ("steps", &step),
        ])?;
        anyhow::ensure!(
            actual[0].to_vec_f32() == expected,
            "strict ML Drift Slice with runtime bounds produced {:?}, expected {expected:?}",
            actual[0].to_vec_f32()
        );
    }
    println!(
        "PASS: strict FP32 Slice specializes different runtime bounds with the same output shape"
    );

    {
        let mut index_slice = Graph::new();
        index_slice.set_opset_import(String::new(), 14);
        let rows = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0));
        let data = index_slice.create_named_value(
            "data",
            DataType::Int64,
            vec![rows, nxrt_ir::Dim::Static(5)],
        );
        let bounds: Vec<_> = ["starts", "ends", "axes", "steps"]
            .into_iter()
            .map(|name| index_slice.create_named_value(name, DataType::Int64, static_shape([1])))
            .collect();
        let output = index_slice.create_named_value(
            "output",
            DataType::Int64,
            vec![rows, nxrt_ir::Dim::Static(3)],
        );
        index_slice.add_input(data);
        for &input in &bounds {
            index_slice.add_input(input);
        }
        index_slice.add_output(output);
        index_slice.insert_node(Node::new(
            NodeId(0),
            "Slice",
            std::iter::once(Some(data))
                .chain(bounds.into_iter().map(Some))
                .collect(),
            vec![output],
        ));
        let mut session = build(index_slice)?;
        anyhow::ensure!(
            session
                .graph()
                .nodes()
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
            "dynamic INT64 Slice was not placed in Drift"
        );
        let values = [
            i64::MIN,
            2,
            i64::MAX,
            -4,
            9_007_199_254_740_993,
            6,
            -7,
            8,
            9,
            -10,
        ];
        let data = Tensor::from_i64(&[2, 5], &values)?;
        let axis = Tensor::from_i64(&[1], &[-1])?;
        for (start, end, step, columns) in
            [(0, i64::MAX, 2, [0, 2, 4]), (-1, i64::MIN, -2, [4, 2, 0])]
        {
            let start = Tensor::from_i64(&[1], &[start])?;
            let end = Tensor::from_i64(&[1], &[end])?;
            let step = Tensor::from_i64(&[1], &[step])?;
            let result = session.run(&[
                ("data", &data),
                ("starts", &start),
                ("ends", &end),
                ("axes", &axis),
                ("steps", &step),
            ])?;
            let expected = [0, 5]
                .into_iter()
                .flat_map(|row| {
                    columns
                        .into_iter()
                        .flat_map(move |column| values[row + column].to_le_bytes())
                })
                .collect::<Vec<_>>();
            anyhow::ensure!(
                result[0].shape == [2, 3] && result[0].as_bytes() == expected,
                "dynamic INT64 Slice changed words with runtime steps"
            );
        }
        println!("PASS: Drift INT64 Slice preserves exact words in forward and reverse order");
    }

    let mut fill = Graph::new();
    fill.set_opset_import(String::new(), 14);
    let shape = fill.create_named_value("shape", DataType::Int64, static_shape([2]));
    let output = fill.create_named_value("output", DataType::Float32, static_shape([2, 3]));
    fill.add_input(shape);
    fill.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "ConstantOfShape",
        vec![Some(shape)],
        vec![output],
    );
    node.attributes.insert(
        "value".into(),
        nxrt_ir::Attribute::Tensor(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![1],
            (-f32::MAX).to_le_bytes().to_vec(),
        )),
    );
    fill.insert_node(node);
    let shape = Tensor::from_i64(&[2], &[2, 3])?;
    let actual = build(fill)?.run(&[("shape", &shape)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == [-f32::MAX; 6],
        "strict FP32 ConstantOfShape values differ"
    );
    println!("PASS: strict FP32 ConstantOfShape fills a runtime shape");

    let mut integer_fill = Graph::new();
    integer_fill.set_opset_import(String::new(), 18);
    let shape = integer_fill.create_named_value("shape", DataType::Int64, static_shape([2]));
    let width = nxrt_ir::Dim::Symbolic(integer_fill.intern_symbol("width"));
    let output = integer_fill.create_named_value(
        "output",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(2), width],
    );
    integer_fill.add_input(shape);
    integer_fill.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "ConstantOfShape",
        vec![Some(shape)],
        vec![output],
    );
    let value = i64::MIN + 123;
    node.attributes.insert(
        "value".into(),
        Attribute::Tensor(nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![1],
            value.to_le_bytes().to_vec(),
        )),
    );
    integer_fill.insert_node(node);
    let mut session = build(integer_fill)?;
    anyhow::ensure!(
        session
            .graph()
            .nodes()
            .values()
            .all(|node| node.op_type == "NativePluginFused"),
        "INT64 ConstantOfShape must execute in Drift"
    );
    for columns in [3, 65_537, 0] {
        let shape = Tensor::from_i64(&[2], &[2, columns as i64])?;
        let output = session.run(&[("shape", &shape)])?;
        anyhow::ensure!(
            output[0].shape == [2, columns]
                && output[0]
                    .as_bytes()
                    .chunks_exact(8)
                    .all(|word| word == value.to_le_bytes()),
            "INT64 ConstantOfShape changed value bits at width {columns}"
        );
    }
    println!(
        "PASS: Drift INT64 ConstantOfShape preserves exact small, device-sized and empty fills"
    );

    let mut index_expand = Graph::new();
    index_expand.set_opset_import(String::new(), 18);
    let rows = nxrt_ir::Dim::Symbolic(index_expand.intern_symbol("rows"));
    let x =
        index_expand.create_named_value("x", DataType::Int64, vec![rows, nxrt_ir::Dim::Static(1)]);
    let shape = index_expand.create_named_value("shape", DataType::Int64, static_shape([2]));
    let output = index_expand.create_named_value(
        "output",
        DataType::Int64,
        vec![rows, nxrt_ir::Dim::Static(3)],
    );
    index_expand.add_input(x);
    index_expand.add_input(shape);
    index_expand.add_output(output);
    index_expand.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(x), Some(shape)],
        vec![output],
    ));
    let mut session = build(index_expand)?;
    anyhow::ensure!(
        session
            .graph()
            .nodes()
            .values()
            .all(|node| node.op_type == "NativePluginFused"),
        "INT64 Expand must execute in Drift"
    );
    let numbers = [i64::MIN, i64::MAX];
    for rows in [1, 2, 0, 1] {
        let x = Tensor::from_i64(&[rows, 1], &numbers[..rows])?;
        let shape = Tensor::from_i64(&[2], &[rows as i64, 3])?;
        let output = session.run(&[("x", &x), ("shape", &shape)])?;
        let expected: Vec<_> = numbers[..rows]
            .iter()
            .flat_map(|number| [*number; 3])
            .collect();
        anyhow::ensure!(
            output[0].shape == [rows, 3] && output[0].to_vec_i64() == expected,
            "INT64 Expand changed words for {rows} rows"
        );
    }
    println!("PASS: Drift INT64 Expand preserves repeated words in dynamic batches");

    let left = Tensor::from_f32(&[1, 5], &[1., 2., 3., 4., 5.])?;
    let right = Tensor::from_f32(&[1, 5], &[-3., 2., 7., -1., 8.])?;
    let actual = build(graph(5, "Sub"))?.run(&[("left", &left), ("right", &right)])?;
    anyhow::ensure!(
        actual[0].to_vec_f32() == left.to_vec_f32(),
        "strict Sub produced an incorrect value"
    );
    println!("PASS: strict FP32 subtraction inside a region");

    let mut unsupported = graph(5, "Mod");
    unsupported
        .node_mut(NodeId(1))
        .attributes_mut()
        .insert("fmod".into(), Attribute::Int(0));
    match build(unsupported) {
        Ok(_) => {
            anyhow::bail!("strict ML Drift unexpectedly admitted an pre-opset-28 FP32 floor Mod")
        }
        Err(error) => anyhow::ensure!(
            error.to_string().contains("CPU fallback is disabled"),
            "pre-opset-28 FP32 floor Mod produced an unexpected error: {error:#}"
        ),
    }
    println!("PASS: pre-opset-28 FP32 floor Mod was rejected with CPU fallback disabled");
    Ok(())
}

#[test]
#[ignore = "requires the Drift plugin and NXRT_DRIFT_COMPILE_PARTITION=1"]
fn strict_whole_partition() -> anyhow::Result<()> {
    anyhow::ensure!(std::env::var("NXRT_DRIFT_COMPILE_PARTITION").as_deref() == Ok("1"));
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
            .context("set NXRT_ML_DRIFT_TEST_PLUGIN to the built nxrt Drift EP")?,
    );
    let provider = PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path,
            Some("ml_drift:metal".to_string()),
            "ml_drift",
            "metal",
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?;
    let provider = Arc::new(provider);
    let mut dynamic = graph(4, "Mul");
    for mut value in dynamic.values_mut() {
        value.set_dim(0, Dim::Symbolic(nxrt_ir::SymbolId(0)));
    }
    let shape = dynamic.create_value(DataType::Int64, static_shape([2]));
    let output = dynamic.create_value(
        DataType::Float32,
        dynamic.value(dynamic.outputs()[0]).shape().to_vec(),
    );
    dynamic.insert_node(Node::new(
        NodeId(2),
        "Shape",
        vec![Some(dynamic.inputs()[0])],
        vec![shape],
    ));
    dynamic.insert_node(Node::new(
        NodeId(3),
        "Reshape",
        vec![Some(dynamic.outputs()[0]), Some(shape)],
        vec![output],
    ));
    dynamic.set_outputs(vec![output]);
    let mut session = InferenceSession::builder()
        .model_graph(dynamic, Arc::new(Default::default()))
        .execution_provider(provider.clone())
        .build()?;
    assert_eq!(
        session.graph().nodes().len(),
        1,
        "whole graph must have exactly one partition"
    );
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(
        nxrt_session::plugin_interop::plugin_shape_graph(node)
            .unwrap()
            .nodes()
            .len(),
        4
    );
    let a = Tensor::from_f32(&[1, 4], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[1, 4], &[2., 3., 4., 5.])?;
    let output = session.run(&[("left", &a), ("right", &b)])?;
    assert_eq!(output[0].to_vec_f32(), [6., 15., 28., 45.]);
    let a = Tensor::from_f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.])?;
    let b = Tensor::from_f32(&[2, 4], &[2., 3., 4., 5., 1., 1., 1., 1.])?;
    for _ in 0..2 {
        let output = session.run(&[("left", &a), ("right", &b)])?;
        assert_eq!(output[0].to_vec_f32(), [6., 15., 28., 45., 6., 7., 8., 9.]);
    }
    // One-row GEMV reads the original [N,K] weights. Both K and N exercise
    // a partial four-value slice, and exporting the transpose keeps it live.
    for export_transpose in [false, true] {
        let mut model = Graph::new();
        model.set_opset_import(String::new(), 18);
        let left = model.create_named_value("left", DataType::Float32, static_shape([1, 5]));
        let right = model.create_named_value("right", DataType::Float32, static_shape([3, 5]));
        let view = model.create_value(DataType::Float32, static_shape([5, 3]));
        let result = model.create_value(DataType::Float32, static_shape([1, 3]));
        model.add_input(left);
        model.add_input(right);
        model.add_output(result);
        if export_transpose {
            model.add_output(view);
        }
        model.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(right)],
            vec![view],
        ));
        model.insert_node(Node::new(
            NodeId(1),
            "MatMul",
            vec![Some(left), Some(view)],
            vec![result],
        ));
        let mut session = InferenceSession::builder()
            .model_graph(model, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        assert_eq!(session.graph().nodes().len(), 1);
        let a = Tensor::from_f32(&[1, 5], &[1., 2., 3., 4., 5.])?;
        let b = Tensor::from_f32(
            &[3, 5],
            &[1., 2., 3., 4., 5., 5., 4., 3., 2., 1., 1., -1., 1., -1., 1.],
        )?;
        let outputs = session.run(&[("left", &a), ("right", &b)])?;
        assert_eq!(outputs[0].to_vec_f32(), [55., 35., 3.]);
        if export_transpose {
            assert_eq!(
                outputs[1].to_vec_f32(),
                [1., 5., 1., 2., 4., -1., 3., 3., 1., 4., 2., -1., 5., 1., 1.]
            );
        }
    }
    // Exercise the short-row packed Q8_0 projection and the adjacent
    // column-parallel path with a tail K block and a partial output vector.
    let mut packed = Graph::new();
    packed.set_opset_import(String::new(), 29);
    let (depth, columns) = (1056, 6);
    let rows = packed.intern_symbol("packed_rows");
    let x = packed.create_named_value(
        "x",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(depth)],
    );
    let weights = packed.create_named_value(
        "weights",
        DataType::Uint8,
        static_shape([columns * depth / 32 * 34]),
    );
    let decoded = packed.create_value(DataType::Float32, static_shape([columns, depth]));
    let rhs = packed.create_value(DataType::Float32, static_shape([depth, columns]));
    let output = packed.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(columns)],
    );
    packed.add_input(x);
    packed.add_input(weights);
    packed.add_output(output);
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(weights)],
        vec![decoded],
    );
    decode
        .attributes
        .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
    decode.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![columns as i64, depth as i64]),
    );
    packed.insert_node(decode);
    packed.insert_node(Node::new(
        NodeId(0),
        "Transpose",
        vec![Some(decoded)],
        vec![rhs],
    ));
    packed.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(rhs)],
        vec![output],
    ));
    let mut packed_session = InferenceSession::builder()
        .model_graph(packed, Arc::new(Default::default()))
        .execution_provider(provider.clone())
        .build()?;
    assert_eq!(packed_session.graph().nodes().len(), 1);
    let mut bytes = Vec::new();
    for column in 0..columns {
        for _ in 0..depth / 32 {
            bytes.extend_from_slice(&half::f16::ONE.to_bits().to_le_bytes());
            bytes.extend(std::iter::repeat_n((column as i8 - 2) as u8, 32));
        }
    }
    let weights = Tensor::from_raw(DataType::Uint8, vec![bytes.len()], &bytes)?;
    for rows in [1, 4, 8, 9, 4] {
        let input: Vec<_> = (1..=rows)
            .flat_map(|r| std::iter::repeat_n(r as f32, depth))
            .collect();
        let expected: Vec<_> = (1..=rows)
            .flat_map(|r| (0..columns).map(move |c| (r * depth) as f32 * (c as f32 - 2.0)))
            .collect();
        let outputs = packed_session.run(&[
            ("x", &Tensor::from_f32(&[rows, depth], &input)?),
            ("weights", &weights),
        ])?;
        assert_eq!(
            outputs[0].to_vec_f32(),
            expected,
            "packed projection with {rows} rows"
        );
    }
    let mut model = Graph::new();
    model.set_opset_import(String::new(), 18);
    let x = model.create_named_value("x", DataType::Float32, static_shape([1, 5]));
    let weights = model.create_named_value("w", DataType::Float32, static_shape([4, 5]));
    let gate_weights = model.create_named_value("g", DataType::Float32, static_shape([1, 5]));
    let w = model.create_value(DataType::Float32, static_shape([5, 4]));
    let g = model.create_value(DataType::Float32, static_shape([5, 1]));
    let wide = model.create_value(DataType::Float32, static_shape([1, 4]));
    let dot = model.create_value(DataType::Float32, static_shape([1, 1]));
    let sigmoid = model.create_value(DataType::Float32, static_shape([1, 1]));
    for value in [x, weights, gate_weights] {
        model.add_input(value);
    }
    model.add_output(wide);
    model.add_output(sigmoid);
    for (id, op, inputs, output) in [
        (0, "Transpose", vec![weights], w),
        (1, "MatMul", vec![x, w], wide),
        (2, "Transpose", vec![gate_weights], g),
        (3, "MatMul", vec![x, g], dot),
        (4, "Sigmoid", vec![dot], sigmoid),
    ] {
        model.insert_node(Node::new(
            NodeId(id),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        ));
    }
    let mut session = InferenceSession::builder()
        .model_graph(model, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    assert_eq!(session.graph().nodes().len(), 1);
    let outputs = session.run(&[
        ("x", &Tensor::from_f32(&[1, 5], &[1., 2., 3., 4., 5.])?),
        (
            "w",
            &Tensor::from_f32(
                &[4, 5],
                &[
                    1., 2., 3., 4., 5., 5., 4., 3., 2., 1., 1., 1., 1., 1., 1., -1., -1., -1., -1.,
                    -1.,
                ],
            )?,
        ),
        ("g", &Tensor::from_f32(&[1, 5], &[2., -1., 0., 0., 0.])?),
    ])?;
    assert_eq!(outputs[0].to_vec_f32(), [55., 35., 15., -15.]);
    assert_eq!(outputs[1].to_vec_f32(), [0.5]);
    Ok(())
}

#[test]
#[ignore = "requires a built Drift Metal plugin and backend"]
fn half_conv3d_reduction_and_swish_metal() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("select the Drift Metal plugin")?,
    );
    let provider = Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            path,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);

    let to_half_bytes = |dtype: DataType, vals: &[f32]| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = match dtype {
                DataType::BFloat16 => half::bf16::from_f32(v).to_bits(),
                DataType::Float16 => half::f16::from_f32(v).to_bits(),
                _ => unreachable!(),
            };
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        bytes
    };
    let roundtrip = |dtype: DataType, v: f32| -> f32 {
        match dtype {
            DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
            DataType::Float16 => half::f16::from_f32(v).to_f32(),
            _ => unreachable!(),
        }
    };

    // 1. 5D ReduceL2 (axes=[1], S=48 >= 32 -> coalesced 1-pass shader) + Swish.
    {
        let (c, t, h, w) = (32usize, 3usize, 8usize, 8usize);
        let spatial = t * h * w;
        let x_vals: Vec<f32> = (0..(c * spatial))
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, c, t, h, w]));
        let axes = g.create_named_value("axes", DataType::Int64, static_shape([1]));
        let r = g.create_named_value("r", DataType::Float32, static_shape([1, 1, t, h, w]));
        let s = g.create_named_value("s", DataType::Float32, static_shape([1, c, t, h, w]));
        g.add_input(x);
        g.add_output(r);
        g.add_output(s);
        g.set_initializer(
            axes,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                1i64.to_le_bytes().to_vec(),
            ))),
        );
        g.insert_node(Node::new(
            NodeId(0),
            "ReduceL2",
            vec![Some(x), Some(axes)],
            vec![r],
        ));
        g.insert_node(Node::new(NodeId(1), "Swish", vec![Some(x)], vec![s]));
        let mut session = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let out = session.run(&[("x", &Tensor::from_f32(&[1, c, t, h, w], &x_vals)?)])?;
        let r_got = out[0].to_vec_f32();
        let s_got = out[1].to_vec_f32();
        assert_eq!(r_got.len(), spatial);
        assert_eq!(s_got.len(), c * spatial);
        for p in 0..spatial {
            let mut sum_sq = 0.0f32;
            for ch in 0..c {
                let v = x_vals[ch * spatial + p];
                sum_sq += v * v;
            }
            let expected = sum_sq.sqrt();
            assert!(
                (r_got[p] - expected).abs() < 1e-4,
                "ReduceL2 mismatch at {p}: got {} expected {expected}",
                r_got[p]
            );
        }
        for (i, &v) in x_vals.iter().enumerate() {
            let expected = v / (1.0 + (-v).exp());
            assert!(
                (s_got[i] - expected).abs() < 1e-4,
                "Swish mismatch at {i}: got {} expected {expected}",
                s_got[i]
            );
        }
    }

    // 2. BF16 & FP16 HalfConv3d (pl=0, sw=1, dw=1, ow=64 -> x_tiles=2, kw=3 -> native half/bf16 simdgroup MMA).
    for dtype in [DataType::BFloat16, DataType::Float16] {
        let (oc, ic, kd, kh, kw) = (64usize, 64usize, 3usize, 3usize, 3usize);
        let (id, ih, iw) = (3usize, 4usize, 66usize);
        let (od, oh, ow) = (1usize, 2usize, 64usize);
        let x_vals: Vec<f32> = (0..(ic * id * ih * iw))
            .map(|i| (((i * 29 + 7) % 61) as f32 - 30.0) * 0.05)
            .collect();
        let w_raw: Vec<f32> = (0..(oc * ic * kd * kh * kw))
            .map(|i| (((i * 19 + 5) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let w_bytes = to_half_bytes(dtype, &w_raw);
        let b_vals: Vec<f32> = (0..oc).map(|i| (i as f32 - 32.0) * 0.02).collect();

        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, ic, id, ih, iw]));
        let w_half = g.create_named_value("w_h", dtype, static_shape([oc, ic, kd, kh, kw]));
        let w_f32 = g.create_value(DataType::Float32, static_shape([oc, ic, kd, kh, kw]));
        let bias = g.create_named_value("b", DataType::Float32, static_shape([oc]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, oc, od, oh, ow]));
        g.add_input(x);
        g.add_output(y);
        g.set_initializer(
            w_half,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                dtype,
                vec![oc, ic, kd, kh, kw],
                w_bytes,
            ))),
        );
        g.set_initializer(
            bias,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![oc],
                b_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ))),
        );
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(w_half)], vec![w_f32]);
        cast.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx() as i64),
        );
        g.insert_node(cast);
        let mut conv = Node::new(
            NodeId(1),
            "Conv",
            vec![Some(x), Some(w_f32), Some(bias)],
            vec![y],
        );
        conv.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 0, 0, 0, 0, 0]));
        g.insert_node(conv);
        let mut session = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let out = session.run(&[("x", &Tensor::from_f32(&[1, ic, id, ih, iw], &x_vals)?)])?;
        let got = out[0].to_vec_f32();
        let mut max_err = 0.0f32;
        for o in 0..oc {
            for d in 0..od {
                for h in 0..oh {
                    for w_i in 0..ow {
                        let mut acc = b_vals[o];
                        for c in 0..ic {
                            for fd in 0..kd {
                                for fh in 0..kh {
                                    for fw in 0..kw {
                                        let xv = x_vals
                                            [((c * id + d + fd) * ih + h + fh) * iw + w_i + fw];
                                        let wv = roundtrip(
                                            dtype,
                                            w_raw[(((o * ic + c) * kd + fd) * kh + fh) * kw + fw],
                                        );
                                        acc += xv * wv;
                                    }
                                }
                            }
                        }
                        let got_v = got[((o * od + d) * oh + h) * ow + w_i];
                        max_err = max_err.max((got_v - acc).abs());
                    }
                }
            }
        }
        let tol = if dtype == DataType::BFloat16 {
            0.2
        } else {
            0.05
        };
        assert!(
            max_err < tol,
            "HalfConv3d ({dtype:?}) max_err={max_err} >= {tol}"
        );
    }

    // 3. Large finite FP32 activation (>65504) with FP16 weights must stay finite (not overflow to inf).
    {
        let (oc, ic, kd, kh, kw) = (4usize, 4usize, 1usize, 1usize, 3usize);
        let (id, ih, iw) = (1usize, 1usize, 34usize);
        let (od, oh, ow) = (1usize, 1usize, 32usize);
        let x_vals = vec![70_000.0f32; ic * id * ih * iw];
        let mut w_raw = vec![0.0f32; oc * ic * kd * kh * kw];
        w_raw[0] = 1.0;
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, ic, id, ih, iw]));
        let wh = g.create_named_value("w_h", DataType::Float16, static_shape([oc, ic, kd, kh, kw]));
        let wf = g.create_value(DataType::Float32, static_shape([oc, ic, kd, kh, kw]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, oc, od, oh, ow]));
        g.add_input(x);
        g.add_output(y);
        g.set_initializer(
            wh,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float16,
                vec![oc, ic, kd, kh, kw],
                to_half_bytes(DataType::Float16, &w_raw),
            ))),
        );
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(wh)], vec![wf]);
        cast.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx() as i64),
        );
        g.insert_node(cast);
        let mut conv = Node::new(NodeId(1), "Conv", vec![Some(x), Some(wf)], vec![y]);
        conv.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 0, 0, 0, 0, 0]));
        g.insert_node(conv);
        let mut session = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let out = session.run(&[("x", &Tensor::from_f32(&[1, ic, id, ih, iw], &x_vals)?)])?;
        let got = out[0].to_vec_f32();
        assert!(
            got[0].is_finite() && (got[0] - 70_000.0).abs() < 1.0,
            "FP16-weight HalfConv3d must keep finite FP32 activation 70000.0, got {}",
            got[0]
        );
    }

    // 4. Whole-graph 1D Conv (dilated k=7 + bias, pointwise k=1 + optional None bias)
    //    and 1D ConvTranspose (Oobleck stride=4, k=8 + bias) in ONE single Metal partition.
    {
        let (ic, mid, oc, l0) = (4usize, 6usize, 3usize, 8usize);
        let l1 = (l0 - 1) * 4 - 2 * 2 + 8; // stride=4, pad=2, k=8 -> 32
        let x_vals: Vec<f32> = (0..(ic * l0))
            .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let w_ct: Vec<f32> = (0..(ic * mid * 8))
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let b_ct: Vec<f32> = (0..mid).map(|i| (i as f32 - 2.0) * 0.03).collect();
        let w_c1: Vec<f32> = (0..(mid * mid * 7))
            .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.03)
            .collect();
        let b_c1: Vec<f32> = (0..mid).map(|i| (i as f32 - 1.0) * 0.02).collect();
        let w_c2: Vec<f32> = (0..(oc * mid))
            .map(|i| (((i * 11 + 2) % 29) as f32 - 14.0) * 0.05)
            .collect();

        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, ic, l0]));
        let wct = g.create_named_value("w_ct", DataType::Float32, static_shape([ic, mid, 8]));
        let bct = g.create_named_value("b_ct", DataType::Float32, static_shape([mid]));
        let h1 = g.create_value(DataType::Float32, static_shape([1, mid, l1]));
        let wc1 = g.create_named_value("w_c1", DataType::Float32, static_shape([mid, mid, 7]));
        let bc1 = g.create_named_value("b_c1", DataType::Float32, static_shape([mid]));
        let h2 = g.create_value(DataType::Float32, static_shape([1, mid, l1]));
        let wc2 = g.create_named_value("w_c2", DataType::Float32, static_shape([oc, mid, 1]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, oc, l1]));
        g.add_input(x);
        g.add_output(y);
        for (id, shape, vals) in [
            (wct, vec![ic, mid, 8], &w_ct),
            (bct, vec![mid], &b_ct),
            (wc1, vec![mid, mid, 7], &w_c1),
            (bc1, vec![mid], &b_c1),
            (wc2, vec![oc, mid, 1], &w_c2),
        ] {
            g.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    shape,
                    f32_bytes(vals),
                ))),
            );
        }
        let mut ct = Node::new(
            NodeId(0),
            "ConvTranspose",
            vec![Some(x), Some(wct), Some(bct)],
            vec![h1],
        );
        ct.attributes
            .insert("strides".into(), Attribute::Ints(vec![4]));
        ct.attributes
            .insert("pads".into(), Attribute::Ints(vec![2, 2]));
        g.insert_node(ct);
        let mut c1 = Node::new(
            NodeId(1),
            "Conv",
            vec![Some(h1), Some(wc1), Some(bc1)],
            vec![h2],
        );
        c1.attributes
            .insert("dilations".into(), Attribute::Ints(vec![3]));
        c1.attributes
            .insert("pads".into(), Attribute::Ints(vec![9, 9]));
        g.insert_node(c1);
        // Pointwise Conv with explicit `None` optional bias slot.
        g.insert_node(Node::new(
            NodeId(2),
            "Conv",
            vec![Some(h2), Some(wc2), None],
            vec![y],
        ));

        let mut cpu_sess = InferenceSession::builder()
            .model_graph(g.clone(), Arc::new(Default::default()))
            .execution_provider(Arc::new(CpuExecutionProvider::new()?))
            .build()?;
        let mut gpu_sess = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        assert_eq!(
            gpu_sess.graph().nodes().len(),
            1,
            "1D ConvTranspose + dilated Conv1d + pointwise Conv1d must compile into one whole-graph Drift partition"
        );
        let x_t = Tensor::from_f32(&[1, ic, l0], &x_vals)?;
        let cpu_t = &cpu_sess.run(&[("x", &x_t)])?[0];
        let gpu_t = &gpu_sess.run(&[("x", &x_t)])?[0];
        assert_eq!(cpu_t.shape, gpu_t.shape);
        let cpu_out = cpu_t.to_vec_f32();
        let gpu_out = gpu_t.to_vec_f32();
        assert_eq!(cpu_out.len(), gpu_out.len());
        for (i, (&c, &g)) in cpu_out.iter().zip(&gpu_out).enumerate() {
            assert!(
                g.is_finite() && (c - g).abs() < 1e-4,
                "whole-graph ConvTranspose1d + Conv1d mismatch at {i}: cpu={c}, gpu={g}"
            );
        }
    }

    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn strict_int64_mask_cast() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let words = [0i64, 1, -1, 1i64 << 32, i64::MIN, i64::MAX, 0];
    let dims = static_shape([1, words.len()]);
    let input = graph.create_named_value("input", DataType::Int64, dims.clone());
    let mask = graph.create_named_value("mask", DataType::Bool, dims.clone());
    // Include a compute consumer so default whole-partition placement admits the graph.
    let casted = graph.create_named_value("casted", DataType::Float32, dims.clone());
    let matrix = graph.create_named_value(
        "matrix",
        DataType::Float32,
        static_shape([words.len(), words.len()]),
    );
    graph.add_input(matrix);
    let output = graph.create_named_value("output", DataType::Float32, dims);
    graph.add_input(input);
    graph.add_output(output);
    for (src, dst, to) in [
        (input, mask, DataType::Bool),
        (mask, casted, DataType::Float32),
    ] {
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(src)], vec![dst]);
        cast.attributes
            .insert("to".into(), Attribute::Int(to as i64));
        graph.insert_node(cast);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(casted), Some(matrix)],
        vec![output],
    ));
    let mut eye = vec![0f32; words.len() * words.len()];
    for i in 0..words.len() {
        eye[i * (words.len() + 1)] = 1.;
    }
    let identity = Tensor::from_f32(&[words.len(), words.len()], &eye)?;
    let mut session = strict_test_builder()?(graph)?;
    let data = Tensor::from_i64(&[1, words.len()], &words)?;
    assert_eq!(
        session.run(&[("input", &data), ("matrix", &identity)])?[0].to_vec_f32(),
        [0., 1., 1., 1., 1., 1., 0.]
    );
    Ok(())
}
