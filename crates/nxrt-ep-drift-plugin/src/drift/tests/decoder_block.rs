//! Compare the same decoder-block graph across primitive execution boundaries.
use std::time::Instant;

use super::metal_device;
use crate::drift::{
    Buffer, Device, Dispatch, Result,
    builder::{Executable, Scalar, Tensor},
    call, entry,
};

type Shape = [i32; 4];

#[derive(Clone, Copy)]
enum Op {
    MatMul,
    ConcatRows,
    TransposeMatrix,
    Add,
    Mul,
    Sigmoid,
    Softmax,
}

impl Op {
    fn node(
        self,
        id: usize,
        inputs: Vec<nxrt_ir::ValueId>,
        output: nxrt_ir::ValueId,
    ) -> nxrt_ir::Node {
        use nxrt_ir::{Attribute, Node, NodeId};
        let (name, attribute) = match self {
            Self::MatMul => ("MatMul", None),
            Self::ConcatRows => ("Concat", Some(("axis", Attribute::Int(2)))),
            Self::TransposeMatrix => (
                "Transpose",
                Some(("perm", Attribute::Ints(vec![0, 1, 3, 2]))),
            ),
            Self::Add => ("Add", None),
            Self::Mul => ("Mul", None),
            Self::Sigmoid => ("Sigmoid", None),
            Self::Softmax => ("Softmax", None),
        };
        let mut node = Node::new(
            NodeId(id as u32),
            name,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        );
        if let Some((key, value)) = attribute {
            node.attributes.insert(key.into(), value);
        }
        node
    }
}

fn ir() -> nxrt_ir::Graph {
    let mut graph = nxrt_ir::Graph::new();
    graph.set_opset_import(String::new(), 18);
    graph
}

fn value(graph: &mut nxrt_ir::Graph, index: usize, shape: Shape) -> nxrt_ir::ValueId {
    graph.create_named_value(
        format!("block_value_{index}"),
        nxrt_ir::DataType::Float32,
        nxrt_ir::static_shape(shape.map(|dim| dim as usize)),
    )
}

struct Step {
    op: Op,
    inputs: &'static [usize],
    shape: Shape,
}

fn block(width: i32, history: i32) -> (Vec<Shape>, Vec<Step>) {
    use Op::*;
    let token = [1, 1, 1, width];
    let projection = [1, 1, width, width];
    let past = [1, 1, history, width];
    let present = [1, 1, history + 1, width];
    let scores = [1, 1, 1, history + 1];
    let inputs = vec![
        token, projection, projection, projection, past, past, [1; 4], projection, projection,
        projection, projection,
    ];
    let steps = [
        (MatMul, &[0, 1][..], token),        // 11 query
        (MatMul, &[0, 2][..], token),        // 12 current key
        (MatMul, &[0, 3][..], token),        // 13 current value
        (ConcatRows, &[4, 12][..], present), // 14 present key
        (ConcatRows, &[5, 13][..], present), // 15 present value
        (TransposeMatrix, &[14][..], [1, 1, width, history + 1]),
        (MatMul, &[11, 16][..], scores),
        (Mul, &[17, 6][..], scores),
        (Softmax, &[18][..], scores),
        (MatMul, &[19, 15][..], token),
        (MatMul, &[20, 7][..], token),
        (Add, &[0, 21][..], token),    // 22 attention residual
        (MatMul, &[22, 8][..], token), // 23 gate
        (Sigmoid, &[23][..], token),
        (Mul, &[23, 24][..], token),   // 25 SiLU
        (MatMul, &[22, 9][..], token), // 26 up projection
        (Mul, &[25, 26][..], token),
        (MatMul, &[27, 10][..], token),
        (Add, &[22, 28][..], token), // 29 block output
    ]
    .into_iter()
    .map(|(op, inputs, shape)| Step { op, inputs, shape })
    .collect();
    (inputs, steps)
}

fn host_run(
    executable: &Executable,
    values: &mut [Vec<f32>],
    input: &[usize],
    output: &[usize],
) -> Result<()> {
    assert_eq!(input.len(), executable.inputs.len());
    assert_eq!(output.len(), executable.outputs.len());
    let ptr = values.as_mut_ptr();
    let ins: Vec<_> = input
        .iter()
        .zip(&executable.inputs)
        .map(|(&i, tensor)| {
            assert_eq!(values[i].len() * 4, tensor.bytes);
            values[i].as_ptr().cast()
        })
        .collect();
    let outs: Vec<_> = output
        .iter()
        .enumerate()
        .zip(&executable.outputs)
        .map(|((index, &i), tensor)| {
            assert!(i < values.len() && !input.contains(&i) && !output[..index].contains(&i));
            assert_eq!(values[i].len() * 4, tensor.bytes);
            // SAFETY: the index is in bounds and each output is distinct from every other port.
            unsafe { (*ptr.add(i)).as_mut_ptr().cast() }
        })
        .collect();
    let run = entry(executable.device.table().run_host, "run_host")?;
    call("execute decoder block probe", |error| {
        // SAFETY: each live, disjoint output and live input covers its validated port.
        unsafe {
            run(
                executable.handle.ptr(),
                ins.as_ptr(),
                outs.as_ptr(),
                error.data,
                error.capacity,
            )
        }
    })
}

fn shared(device: &Device, values: &[f32]) -> Result<Buffer<'static>> {
    let bytes = super::f32_bytes(values);
    let mut buffer = device.allocate(bytes.len(), true)?;
    buffer.host_bytes()?.copy_from_slice(&bytes);
    Ok(buffer)
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_decoder_block_graph_boundary() -> anyhow::Result<()> {
    let device = metal_device()?;
    let width = 128;
    let history = 64;
    let (inputs, steps) = block(width, history);
    let shapes: Vec<_> = inputs
        .iter()
        .copied()
        .chain(steps.iter().map(|step| step.shape))
        .collect();
    let tensors = shapes
        .iter()
        .map(|&shape| Tensor::new(shape, Scalar::F32))
        .collect::<Result<Vec<_>>>()?;
    let results = [29, 14, 15];
    let input_ids: Vec<_> = (0..inputs.len()).collect();
    let mut graph = ir();
    let ids = shapes
        .iter()
        .enumerate()
        .map(|(index, &shape)| value(&mut graph, index, shape))
        .collect::<Vec<_>>();
    for &index in &input_ids {
        graph.add_input(ids[index]);
    }
    for &index in &results {
        graph.add_output(ids[index]);
    }
    let mut serial = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        let output = inputs.len() + index;
        graph.insert_node(step.op.node(
            index,
            step.inputs.iter().map(|&i| ids[i]).collect(),
            ids[output],
        ));
        let mut one = ir();
        let ordered_inputs = step
            .inputs
            .iter()
            .map(|&i| {
                let id = value(&mut one, i, shapes[i]);
                one.add_input(id);
                id
            })
            .collect();
        let result = value(&mut one, output, shapes[output]);
        one.add_output(result);
        one.insert_node(step.op.node(0, ordered_inputs, result));
        serial.push(crate::drift::graph::compile(&device, &one)?);
    }
    let whole = crate::drift::graph::compile(&device, &graph)?;
    let mut values: Vec<Vec<f32>> = tensors
        .iter()
        .enumerate()
        .map(|(i, tensor)| {
            if i == 6 {
                return vec![1. / (width as f32).sqrt()];
            }
            (0..tensor.bytes / 4)
                .map(|j| {
                    if i < inputs.len() {
                        (((i * 17 + j * 37) % 251) as f32 - 125.) / 1024.
                    } else {
                        0.
                    }
                })
                .collect()
        })
        .collect();
    let mut expected = Vec::new();
    let iterations = 12;
    for mode in ["serial", "whole"] {
        let mut samples = Vec::new();
        for iteration in 0..=iterations {
            eprintln!("decoder-block-probe mode={mode} sample={iteration}");
            let start = Instant::now();
            if mode == "serial" {
                for (index, (step, executable)) in steps.iter().zip(&serial).enumerate() {
                    host_run(
                        executable,
                        &mut values,
                        step.inputs,
                        &[inputs.len() + index],
                    )?;
                }
            } else {
                host_run(&whole, &mut values, &input_ids, &results)?;
            }
            if iteration > 0 {
                samples.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        samples.sort_by(f64::total_cmp);
        let traffic = if mode == "serial" {
            steps
                .iter()
                .map(|step| {
                    step.inputs.iter().map(|&i| tensors[i].bytes).sum::<usize>()
                        + step
                            .shape
                            .into_iter()
                            .map(|dim| dim as usize)
                            .product::<usize>()
                            * 4
                })
                .sum()
        } else {
            input_ids
                .iter()
                .chain(&results)
                .map(|&i| tensors[i].bytes)
                .sum::<usize>()
        };
        println!(
            "decoder-block mode={mode} calls={} logical_port_bytes={traffic} median_ms={:.6}",
            if mode == "serial" { steps.len() } else { 1 },
            (samples[5] + samples[6]) * 0.5
        );
        if mode == "serial" {
            expected = results.map(|i| values[i].clone()).to_vec();
        }
    }

    // Bind the same compiled graph to shared device allocations. The two
    // present-cache buffers are published at the graph boundary, alongside Y.
    let resident_inputs = input_ids
        .iter()
        .map(|&i| shared(&device, &values[i]))
        .collect::<Result<Vec<_>>>()?;
    let input_spans = resident_inputs
        .iter()
        .zip(&input_ids)
        .map(|(buffer, &i)| buffer.span(0..tensors[i].bytes))
        .collect::<Result<Vec<_>>>()?;
    let mut resident_outputs = results
        .iter()
        .map(|&i| device.allocate(tensors[i].bytes, true))
        .collect::<Result<Vec<_>>>()?;
    let output_spans = resident_outputs
        .iter()
        .zip(&results)
        .map(|(buffer, &i)| buffer.span(0..tensors[i].bytes))
        .collect::<Result<Vec<_>>>()?;
    eprintln!("decoder-block-probe mode=resident sample=1");
    let start = Instant::now();
    device.execute(&[Dispatch {
        executable: &whole,
        inputs: &input_spans,
        outputs: &output_spans,
    }])?;
    println!(
        "decoder-block mode=resident calls=1 elapsed_ms={:.6}",
        start.elapsed().as_secs_f64() * 1000.
    );
    for ((slot, expected), output) in results
        .into_iter()
        .zip(&expected)
        .zip(&mut resident_outputs)
    {
        let resident: Vec<_> = output
            .host_bytes()?
            .chunks_exact(4)
            .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
            .collect();
        let tolerance = if slot == results[0] { 1e-5 } else { 0. };
        for (label, actual) in [("whole", &values[slot]), ("resident", &resident)] {
            let max = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(
                actual.iter().all(|v| v.is_finite())
                    && expected.iter().all(|v| v.is_finite())
                    && max <= tolerance,
                "{label} output {slot} differs from serial by {max}"
            );
            println!("decoder-block parity mode={label} output={slot} max_abs={max}");
        }
    }
    use nxrt_ep_api::{
        DevicePtr, DevicePtrMut, ExecutionProvider, GraphKernelScope, TensorBodyOutputStorage,
        TensorBodyRequest, TensorMut, TensorView,
    };
    use nxrt_ir::{DataType, DeviceId};
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let provider =
        crate::DriftProvider::new(crate::Backend::load(std::path::Path::new(&path))?, None)?;
    let body_nodes = graph.topological_order()?;
    let kernel = provider.get_tensor_body_kernel(TensorBodyRequest {
        initializer_resolver: None,
        execution_resources: None,
        output_storage: TensorBodyOutputStorage::CallerProvided,
        scope: GraphKernelScope::Unscoped,
        graph: &graph,
        nodes: &body_nodes,
        inputs: graph.inputs(),
        outputs: graph.outputs(),
    })?;
    let dims: Vec<_> = shapes
        .iter()
        .map(|shape| shape.map(|n| n as usize))
        .collect();
    let strides: Vec<_> = dims
        .iter()
        .map(|&[_, h, w, c]| [h * w * c, w * c, c, 1].map(|n| n as i64))
        .collect();
    let views: Vec<_> = input_ids
        .iter()
        .map(|&i| {
            TensorView::new(
                DevicePtr(values[i].as_ptr().cast()),
                DataType::Float32,
                &dims[i],
                &strides[i],
                DeviceId::cpu(),
            )
        })
        .collect();
    let mut body_results = results.map(|i| vec![0_f32; values[i].len()]);
    let mut mut_views: Vec<_> = results
        .iter()
        .zip(&mut body_results)
        .map(|(&i, data)| {
            TensorMut::new(
                DevicePtrMut(data.as_mut_ptr().cast()),
                DataType::Float32,
                &dims[i],
                &strides[i],
                DeviceId::cpu(),
            )
        })
        .collect();
    eprintln!("decoder-block-probe mode=provider-tensor-body sample=1");
    kernel.execute(&views, &mut mut_views)?;
    for (actual, expected) in body_results.iter().zip(&expected) {
        assert_eq!(actual, expected);
    }
    println!("decoder-block parity mode=provider-tensor-body output_and_kv=exact");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend and a GGUF member with a named Q8_0 weight"]
fn whole_graph_original_gguf_q8_projection() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    use std::io::{Read, Seek, SeekFrom};

    let device = metal_device()?;
    let members = std::env::var_os("NXRT_DRIFT_TEST_GGUF_MEMBERS").ok_or_else(|| {
        anyhow::anyhow!("set NXRT_DRIFT_TEST_GGUF_MEMBERS to the complete original GGUF group")
    })?;
    let paths: Vec<_> = std::env::split_paths(&members).collect();
    let mut files = paths
        .iter()
        .map(std::fs::File::open)
        .collect::<std::io::Result<Vec<_>>>()?;
    anyhow::ensure!((1..=64).contains(&files.len()), "provide 1–64 GGUF members");
    let headers = files
        .iter_mut()
        .map(|source| {
            let file_len = source.metadata()?.len();
            let mut header = Vec::new();
            source.take(16 * 1024 * 1024).read_to_end(&mut header)?;
            Ok((header, file_len))
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    let index = nxrt_loader::gguf_group_index(
        headers
            .iter()
            .map(|(prefix, file_len)| nxrt_loader::GgufMemberHeader {
                prefix,
                file_len: *file_len,
            })
            .collect(),
    )?;
    let requested = std::env::var("NXRT_DRIFT_TEST_GGUF_TENSOR").ok();
    let (name, tensor) = index
        .index
        .tensors
        .iter()
        .find(|(name, value)| {
            value.packed_format == Some("gguf:q8_0")
                && matches!(value.decoded_shape.as_deref(), Some([_, _]))
                && requested.as_ref().map_or_else(
                    || name.contains(".attn_") && name.ends_with(".weight"),
                    |wanted| *name == wanted,
                )
        })
        .ok_or_else(|| anyhow::anyhow!("the GGUF group has no matching Q8_0 attention matrix"))?;
    let [columns, depth] = tensor.decoded_shape.as_deref().unwrap() else {
        unreachable!()
    };
    let (columns, depth) = (*columns, *depth);
    let mut weight_bytes = vec![0; tensor.storage.bytes];
    let source = &mut files[index.tensor_sources[name]];
    source.seek(SeekFrom::Start(tensor.storage.offset as u64))?;
    source.read_exact(&mut weight_bytes)?;

    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let activation =
        graph.create_named_value("activation", DataType::Float32, static_shape([1, 1, depth]));
    let norm = std::env::var("NXRT_DRIFT_TEST_GGUF_NORM")
        .ok()
        .map(|name| load_gguf_projection_norm(&index, &mut files, &name, depth))
        .transpose()?;
    let normalized = if let Some((width, epsilon, scale)) = &norm {
        gguf_grouped_norm(&mut graph, activation, *width, *epsilon, scale)?
    } else {
        activation
    };
    let weights =
        graph.create_named_value(name, DataType::Uint8, static_shape([weight_bytes.len()]));
    let addend =
        graph.create_named_value("addend", DataType::Float32, static_shape([1, 1, columns]));
    let decoded =
        graph.create_named_value("decoded", DataType::Float32, static_shape([columns, depth]));
    let transposed = graph.create_named_value(
        "transposed",
        DataType::Float32,
        static_shape([depth, columns]),
    );
    let projected = graph.create_named_value(
        "projection",
        DataType::Float32,
        static_shape([1, 1, columns]),
    );
    let output =
        graph.create_named_value("output", DataType::Float32, static_shape([1, 1, columns]));
    graph.add_input(activation);
    graph.add_input(weights);
    let up = std::env::var("NXRT_DRIFT_TEST_GGUF_UP").ok();
    if up.is_some() {
        anyhow::ensure!(
            norm.is_some(),
            "the stream mixer requires the GGUF normalization scale"
        );
    } else if norm.is_some() {
        graph.add_output(projected);
    } else {
        graph.add_input(addend);
        graph.add_output(output);
    }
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
    graph.insert_node(decode);
    graph.insert_node(Node::new(
        NodeId(1),
        "Transpose",
        vec![Some(decoded)],
        vec![transposed],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "MatMul",
        vec![Some(normalized), Some(transposed)],
        vec![projected],
    ));
    if norm.is_none() {
        graph.insert_node(Node::new(
            NodeId(3),
            "Add",
            vec![Some(projected), Some(addend)],
            vec![output],
        ));
    }

    let mixer = if let Some(up) = up {
        let tensor = index
            .index
            .tensors
            .get(&up)
            .ok_or_else(|| anyhow::anyhow!("GGUF has no projection {up}"))?;
        let Some([channels, lowrank]) = tensor.decoded_shape.as_deref() else {
            anyhow::bail!("GGUF stream up must be a matrix");
        };
        let width = norm.as_ref().unwrap().0;
        let streams = depth / width;
        anyhow::ensure!(
            tensor.packed_format == Some("gguf:q8_0")
                && *channels == depth
                && *lowrank + streams == columns,
            "GGUF stream projection dimensions disagree"
        );
        add_gguf_mixer(
            &mut graph,
            normalized,
            projected,
            &up,
            tensor.storage.bytes,
            streams,
            width,
            *lowrank,
        );
        Some((
            up,
            *lowrank,
            streams,
            width,
            tensor.storage.offset,
            tensor.storage.bytes,
        ))
    } else {
        None
    };

    // Compile the source graph so the test exercises the production rewrite.
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let x: Vec<f32> = (0..depth)
        .map(|i| ((i * 37 % 131) as f32 - 65.) / 512.)
        .collect();
    let b: Vec<f32> = (0..columns)
        .map(|i| {
            if norm.is_some() {
                0.
            } else {
                (i % 11) as f32 / 32.
            }
        })
        .collect();
    let x_buffer = shared(&device, &x)?;
    let path = &paths[index.tensor_sources[name]];
    let mut store = nxrt_loader::WeightStore::new();
    store.map_external(path)?;
    let weight = nxrt_ir::WeightRef::External {
        path: path.clone(),
        offset: tensor.storage.offset,
        length: weight_bytes.len(),
        dtype: DataType::Uint8,
        dims: vec![weight_bytes.len()],
    };
    let (mapping, offset, length) = store
        .external_mmap_provenance(&weight)
        .ok_or_else(|| anyhow::anyhow!("could not certify the GGUF mapping for {name}"))?;
    let backing = store
        .mmap_full_bytes(mapping)
        .ok_or_else(|| anyhow::anyhow!("GGUF file mapping for {name} expired"))?;
    let mapped_weight = &backing[offset..offset + length];
    let (weights_buffer, weight_range) = crate::drift::graph::import_input(
        &device,
        backing,
        mapped_weight.as_ptr(),
        mapped_weight.len(),
    )?;
    let bias_buffer = shared(&device, &b)?;
    let mapped_up = mixer
        .as_ref()
        .map(|(name, _, _, _, offset, bytes)| -> anyhow::Result<_> {
            let path = &paths[index.tensor_sources[name]];
            let mut owner = nxrt_loader::WeightStore::new();
            owner.map_external(path)?;
            let weight = nxrt_ir::WeightRef::External {
                path: path.clone(),
                offset: *offset,
                length: *bytes,
                dtype: DataType::Uint8,
                dims: vec![*bytes],
            };
            let (mapping, _, _) = owner
                .external_mmap_provenance(&weight)
                .ok_or_else(|| anyhow::anyhow!("could not certify stream up mapping"))?;
            Ok((owner, mapping, *offset..*offset + *bytes))
        })
        .transpose()?;
    let imported_up = mapped_up
        .as_ref()
        .map(|(owner, mapping, range)| -> anyhow::Result<_> {
            let backing = owner
                .mmap_full_bytes(*mapping)
                .ok_or_else(|| anyhow::anyhow!("stream up mapping expired"))?;
            let bytes = &backing[range.clone()];
            let (buffer, span) =
                crate::drift::graph::import_input(&device, backing, bytes.as_ptr(), bytes.len())?;
            Ok((buffer, span, bytes))
        })
        .transpose()?;
    let mut y_buffer = device.allocate(mixer.as_ref().map_or(columns, |m| m.3) * 4, true)?;
    let mut injection = mixer
        .as_ref()
        .map(|m| device.allocate(m.2 * 4, true))
        .transpose()?;
    eprintln!(
        "gguf-q8-graph {name} [{columns},{depth}] packed_bytes={}",
        weight_bytes.len()
    );
    let mut inputs = vec![
        x_buffer.span(0..depth * 4)?,
        weights_buffer.span(weight_range)?,
    ];
    if norm.is_none() {
        inputs.push(bias_buffer.span(0..columns * 4)?);
    }
    if let Some((buffer, span, _)) = &imported_up {
        inputs.push(buffer.span(span.clone())?);
    }
    let mut outputs = vec![y_buffer.span(0..mixer.as_ref().map_or(columns, |m| m.3) * 4)?];
    if let (Some(buffer), Some(m)) = (&injection, &mixer) {
        outputs.push(buffer.span(0..m.2 * 4)?);
    }
    let start = Instant::now();
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &inputs,
        outputs: &outputs,
    }])?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut reference_input = x;
    if let Some((width, epsilon, scale)) = norm {
        for (group, scale) in reference_input
            .chunks_exact_mut(width)
            .zip(scale.chunks_exact(width))
        {
            let rms = (group.iter().map(|x| x * x).sum::<f32>() / width as f32 + epsilon).sqrt();
            for (value, scale) in group.iter_mut().zip(scale) {
                *value = *value / rms * scale;
            }
        }
    }
    let down = q8_reference(&weight_bytes, &reference_input);
    let max_abs =
        if let (Some((_, lowrank, streams, width, _, _)), Some((_, _, up)), Some(injection)) =
            (mixer, imported_up, injection.as_mut())
        {
            let (down, inject) = down.split_at(lowrank);
            let sigmoid = |x: f32| 1. / (1. + (-x).exp());
            let activated: Vec<_> = down
                .iter()
                .map(|v| {
                    let v = v / streams as f32;
                    v * sigmoid(v)
                })
                .collect();
            let up = q8_reference(up, &activated);
            let mut mixed = vec![0.; width];
            for (gate, activation) in up
                .chunks_exact(width)
                .zip(reference_input.chunks_exact(width))
            {
                for ((sum, &gate), &activation) in mixed.iter_mut().zip(gate).zip(activation) {
                    *sum += sigmoid(gate) * activation / streams as f32;
                }
            }
            let inject: Vec<_> = inject
                .iter()
                .map(|v| 2. * sigmoid(v / streams as f32))
                .collect();
            let mixed_error = max_abs_difference(y_buffer.host_bytes()?, &mixed);
            let injection_error = max_abs_difference(injection.host_bytes()?, &inject);
            eprintln!(
                "stream mixer mixed_max_abs={mixed_error:.8} injection_max_abs={injection_error:.8}"
            );
            mixed_error.max(injection_error)
        } else {
            let expected: Vec<_> = down
                .into_iter()
                .zip(b)
                .map(|(dot, bias)| dot + bias)
                .collect();
            max_abs_difference(y_buffer.host_bytes()?, &expected)
        };
    anyhow::ensure!(
        max_abs <= 2e-4,
        "Q8_0 graph disagrees with scalar GGUF dot products by {max_abs}"
    );
    println!(
        "gguf-q8-graph result tensor={name} rows={columns} depth={depth} elapsed_ms={wall_ms:.6} max_abs={max_abs:.8}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_decoder_cache_feeds_next_whole_graph_dispatch() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let width = 16usize;
    let window = 4usize;
    let mut graph = ir();
    let query = graph.create_named_value("query", DataType::Float32, static_shape([1, width]));
    let token = [1, 1, 1, width as i32];
    let cache = [1, 1, window as i32, width as i32];
    let remaining = [1, 1, window as i32 - 1, width as i32];
    let past_key = value(&mut graph, 1, cache);
    let past_value = value(&mut graph, 2, cache);
    let key = value(&mut graph, 3, token);
    let val = value(&mut graph, 4, token);
    let output = value(&mut graph, 5, token);
    let present_key = value(&mut graph, 6, cache);
    let present_value = value(&mut graph, 7, cache);
    let reshaped_query = value(&mut graph, 8, token);
    let prefix_key = value(&mut graph, 9, remaining);
    let prefix_value = value(&mut graph, 10, remaining);
    let transposed = value(&mut graph, 11, [1, 1, width as i32, window as i32]);
    let scores = value(&mut graph, 12, [1, 1, 1, window as i32]);
    let prob = value(&mut graph, 13, [1, 1, 1, window as i32]);
    for id in [query, past_key, past_value, key, val] {
        graph.add_input(id);
    }
    for id in [output, present_key, present_value] {
        graph.add_output(id);
    }
    let parameter = |graph: &mut nxrt_ir::Graph, name, values: &[i64]| {
        let id = graph.create_named_value(name, DataType::Int64, static_shape([values.len()]));
        let bytes = values.iter().flat_map(|p| p.to_le_bytes()).collect();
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
    let shape = parameter(&mut graph, "reshape_shape", &[1, 1, -1, width as i64]);
    let starts = parameter(&mut graph, "slice_starts", &[1]);
    let ends = parameter(&mut graph, "slice_ends", &[i64::MAX]);
    let axes = parameter(&mut graph, "slice_axes", &[-2]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(query), Some(shape)],
        vec![reshaped_query],
    ));
    for (index, (past, prefix, new, present)) in [
        (past_key, prefix_key, key, present_key),
        (past_value, prefix_value, val, present_value),
    ]
    .into_iter()
    .enumerate()
    {
        let slice = Node::new(
            NodeId(1 + index as u32 * 2),
            "Slice",
            vec![Some(past), Some(starts), Some(ends), Some(axes), None],
            vec![prefix],
        );
        graph.insert_node(slice);
        graph.insert_node(Op::ConcatRows.node(2 + index * 2, vec![prefix, new], present));
    }
    graph.insert_node(Op::TransposeMatrix.node(5, vec![present_key], transposed));
    graph.insert_node(Op::MatMul.node(6, vec![reshaped_query, transposed], scores));
    graph.insert_node(Op::Softmax.node(7, vec![scores], prob));
    graph.insert_node(Op::MatMul.node(8, vec![prob, present_value], output));
    assert!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Slice")
            .all(|n| !n.attributes.contains_key("axis"))
    );
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let make = |seed: usize, len: usize| {
        (0..len)
            .map(|i| ((seed + i * 17) % 61) as f32 / 64.)
            .collect::<Vec<_>>()
    };
    let initial_k = make(7, width * window);
    let initial_v = make(13, width * window);
    let past_k = shared(&device, &initial_k)?;
    let past_v = shared(&device, &initial_v)?;
    let mut states = (0..2)
        .map(|_| {
            [width, width * window, width * window]
                .map(|n| device.allocate(n * 4, true))
                .into_iter()
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut reference = vec![
        vec![0.; width],
        initial_k,
        initial_v,
        vec![0.; width],
        vec![0.; width],
        vec![0.; width],
        vec![0.; width * window],
        vec![0.; width * window],
    ];
    let mut expected_states = Vec::new();
    for iteration in 0..2 {
        let q = make(2 + iteration, width);
        let k = make(21 + iteration, width);
        let v = make(41 + iteration, width);
        reference[0].copy_from_slice(&q);
        reference[3].copy_from_slice(&k);
        reference[4].copy_from_slice(&v);
        let (next_q, next_k, next_v) = (
            shared(&device, &q)?,
            shared(&device, &k)?,
            shared(&device, &v)?,
        );
        let (previous_k, previous_v) = if iteration == 0 {
            (&past_k, &past_v)
        } else {
            (&states[iteration - 1][1], &states[iteration - 1][2])
        };
        eprintln!("decoder-resident-cache step={iteration}");
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                next_q.span(0..width * 4)?,
                previous_k.span(0..width * window * 4)?,
                previous_v.span(0..width * window * 4)?,
                next_k.span(0..width * 4)?,
                next_v.span(0..width * 4)?,
            ],
            outputs: &[
                states[iteration][0].span(0..width * 4)?,
                states[iteration][1].span(0..width * window * 4)?,
                states[iteration][2].span(0..width * window * 4)?,
            ],
        }])?;
        eprintln!("decoder-host-reference step={iteration}");
        host_run(&executable, &mut reference, &[0, 1, 2, 3, 4], &[5, 6, 7])?;
        assert_eq!(
            &reference[6][..width * (window - 1)],
            &reference[1][width..]
        );
        assert_eq!(&reference[6][width * (window - 1)..], k);
        assert_eq!(
            &reference[7][..width * (window - 1)],
            &reference[2][width..]
        );
        assert_eq!(&reference[7][width * (window - 1)..], v);
        expected_states.push([5, 6, 7].map(|slot| super::f32_bytes(&reference[slot])));
        (reference[1], reference[6]) = (
            std::mem::take(&mut reference[6]),
            std::mem::take(&mut reference[1]),
        );
        (reference[2], reference[7]) = (
            std::mem::take(&mut reference[7]),
            std::mem::take(&mut reference[2]),
        );
    }
    // Check both steps only after the second dispatch has consumed the first
    // cache directly from the device-owned buffer allocations.
    for (step, (actual, expected)) in states.iter_mut().zip(expected_states).enumerate() {
        for (buffer, bytes) in actual.iter_mut().zip(expected) {
            assert_eq!(buffer.host_bytes()?, bytes.as_slice(), "decode step {step}");
        }
    }
    println!("decoder-resident-cache result steps=2 output_and_kv=exact");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_onnx_attention() -> anyhow::Result<()> {
    check_whole_graph_onnx_attention(3)?;
    check_whole_graph_onnx_attention(0)
}

fn check_whole_graph_onnx_attention(past: i32) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Node, NodeId};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let (batch, heads, kv_heads, queries, depth, vd) = (2, 4, 2, 2, 8, 4);
    let total = past + queries;
    let shapes: [Shape; 10] = [
        [batch, heads, queries, depth],
        [batch, kv_heads, queries, depth],
        [batch, kv_heads, queries, vd],
        [1, 1, queries, total],
        [batch, kv_heads, past, depth],
        [batch, kv_heads, past, vd],
        [batch, heads, queries, vd],
        [batch, kv_heads, total, depth],
        [batch, kv_heads, total, vd],
        [batch, heads, queries, vd],
    ];
    let ids = shapes
        .iter()
        .enumerate()
        .map(|(i, &shape)| value(&mut graph, i, shape))
        .collect::<Vec<_>>();
    for &id in &ids[..6] {
        graph.add_input(id);
    }
    for slot in [9, 7, 8] {
        graph.add_output(ids[slot]);
    }
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        ids[..6].iter().copied().map(Some).collect(),
        ids[6..9].to_vec(),
    );
    node.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    graph.insert_node(node);
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(ids[6])],
        vec![ids[9]],
    ));
    // Include a consumer after Attention so Y and both cache tensors share a graph.
    let mut values: Vec<Vec<f32>> = shapes
        .iter()
        .enumerate()
        .map(|(slot, shape)| {
            let len = shape.iter().product::<i32>() as usize;
            (0..len)
                .map(|i| (((slot * 19 + i * 11) % 73) as f32 - 36.) / 64.)
                .collect()
        })
        .collect();
    values[3].fill(0.);
    values[3][1] = -0.75;
    values[3][total as usize..].fill(f32::NEG_INFINITY);
    let executable = crate::drift::graph::compile(&device, &graph)?;
    eprintln!("decoder-block-probe mode=onnx-grouped-attention sample=1");
    let inputs = if past == 0 {
        &[0, 1, 2, 3][..]
    } else {
        &[0, 1, 2, 3, 4, 5][..]
    };
    host_run(&executable, &mut values, inputs, &[9, 7, 8])?;

    let (batch, heads, kv_heads, queries, past, depth, vd, total) = (
        batch as usize,
        heads as usize,
        kv_heads as usize,
        queries as usize,
        past as usize,
        depth as usize,
        vd as usize,
        total as usize,
    );
    for b in 0..batch {
        for h in 0..kv_heads {
            let group = b * kv_heads + h;
            for (current, prior, updated, width) in [(1, 4, 7, depth), (2, 5, 8, vd)] {
                let base = group * total * width;
                assert_eq!(
                    &values[updated][base..base + past * width],
                    &values[prior][group * past * width..(group + 1) * past * width]
                );
                assert_eq!(
                    &values[updated][base + past * width..base + total * width],
                    &values[current][group * queries * width..(group + 1) * queries * width]
                );
            }
        }
        for h in 0..heads {
            let group = b * kv_heads + h / (heads / kv_heads);
            let query_head = b * heads + h;
            for q in 0..queries {
                let query = &values[0]
                    [(query_head * queries + q) * depth..(query_head * queries + q + 1) * depth];
                let logits: Vec<_> = (0..total)
                    .map(|k| {
                        if k > past + q {
                            return f32::NEG_INFINITY;
                        }
                        let key = &values[7]
                            [(group * total + k) * depth..(group * total + k + 1) * depth];
                        query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>()
                            / (depth as f32).sqrt()
                            + values[3][q * total + k]
                    })
                    .collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<_> = logits
                    .iter()
                    .map(|&score| {
                        if max.is_finite() {
                            (score - max).exp()
                        } else {
                            0.
                        }
                    })
                    .collect();
                let sum = exp.iter().sum::<f32>();
                for channel in 0..vd {
                    let want = if sum > 0. {
                        -exp.iter()
                            .enumerate()
                            .map(|(k, weight)| {
                                weight * values[8][(group * total + k) * vd + channel]
                            })
                            .sum::<f32>()
                            / sum
                    } else {
                        0.
                    };
                    let actual = values[9][(query_head * queries + q) * vd + channel];
                    assert!(
                        (actual - want).abs() <= 1e-5,
                        "batch {b}, head {h}, query {q}, channel {channel}: {actual} vs {want}"
                    );
                }
            }
        }
    }
    println!("whole-graph ONNX Attention matches masked GQA reference and exact K/V update");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_rms_before_projection() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Node, NodeId};
    let device = metal_device()?;
    for (axis, channels) in [(-1, 4), (-2, 4), (-1, 67), (-1, 260)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 23);
        let shapes = [
            [1, 1, 2, channels],
            [1, 1, 1, channels],
            [1, 1, channels, 2],
            [1, 1, 2, channels],
            [1, 1, 2, 2],
        ];
        let ids: Vec<_> = shapes
            .into_iter()
            .enumerate()
            .map(|(i, shape)| value(&mut graph, i, shape))
            .collect();
        for &id in &ids[..3] {
            graph.add_input(id);
        }
        graph.add_output(ids[4]);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(ids[0]), Some(ids[1])],
            vec![ids[3]],
        );
        rms.attributes.insert("axis".into(), Attribute::Int(axis));
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(0.25));
        graph.insert_node(rms);
        let shape = graph.create_value(nxrt_ir::DataType::Int64, nxrt_ir::static_shape([4]));
        let reshaped = value(&mut graph, 5, [1, 1, 2, channels]);
        graph.insert_node(Node::new(
            NodeId(1),
            "Shape",
            vec![Some(ids[0])],
            vec![shape],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "Reshape",
            vec![Some(ids[3]), Some(shape)],
            vec![reshaped],
        ));
        graph.insert_node(Op::MatMul.node(3, vec![reshaped, ids[2]], ids[4]));
        let exe = crate::drift::graph::compile(&device, &graph)?;
        let channels = channels as usize;
        let mut values = vec![
            (0..2 * channels)
                .map(|i| ((i * 13) % 19) as f32 / 4. - 2.0)
                .collect(),
            (0..channels)
                .map(|i| ((i * 7) % 11) as f32 / 8. - 0.25)
                .collect(),
            (0..2 * channels)
                .map(|i| ((i * 3) % 17) as f32 / 32. - 0.25)
                .collect(),
            vec![0.; 2 * channels],
            vec![0.; 4],
        ];
        host_run(&exe, &mut values, &[0, 1, 2], &[4])?;
        for row in 0..2 {
            let group = if axis == -1 {
                &values[0][row * channels..(row + 1) * channels]
            } else {
                &values[0][..]
            };
            let rms = (group.iter().map(|x| x * x).sum::<f32>() / group.len() as f32 + 0.25).sqrt();
            for col in 0..2 {
                let want = (0..channels)
                    .map(|i| {
                        values[0][row * channels + i] / rms * values[1][i] * values[2][i * 2 + col]
                    })
                    .sum::<f32>();
                assert!(
                    (values[4][row * 2 + col] - want).abs() < 1e-5,
                    "RMS axis {axis}, row {row}, col {col}"
                );
            }
        }
    }
    println!("RMSNormalization and projection share an executable and agree with the reference");
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_swish_reduce_and_flatten() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let x = value(&mut graph, 0, [1, 1, 2, 4]);
    let gate = value(&mut graph, 1, [1, 1, 2, 4]);
    let axes = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            (-2_i64).to_le_bytes().to_vec(),
        ))),
    );
    let mean = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
    let y = graph.create_value(DataType::Float32, static_shape([1, 4]));
    graph.add_input(x);
    graph.add_output(y);
    let mut swish = Node::new(NodeId(0), "Swish", vec![Some(x)], vec![gate]);
    swish
        .attributes
        .insert("alpha".into(), Attribute::Float(0.5));
    graph.insert_node(swish);
    let mut reduce = Node::new(
        NodeId(1),
        "ReduceMean",
        vec![Some(gate), Some(axes)],
        vec![mean],
    );
    reduce
        .attributes
        .insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(reduce);
    let mut flatten = Node::new(NodeId(2), "Flatten", vec![Some(mean)], vec![y]);
    flatten.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(flatten);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![-2., 1., 3., -4., 7., -1., 3., 0.5], vec![0.; 4]];
    host_run(&executable, &mut values, &[0], &[1])?;
    let swish = |x: f32| x / (1. + (-0.5 * x).exp());
    for (col, &actual) in values[1].iter().enumerate() {
        let expected = (swish(values[0][col]) + swish(values[0][4 + col])) * 0.5;
        assert!(
            (actual - expected).abs() < 1e-5,
            "column {col}: {actual} vs {expected}"
        );
    }
    Ok(())
}

fn load_gguf_projection_norm(
    index: &nxrt_loader::GgufGroupIndex<'_>,
    files: &mut [std::fs::File],
    name: &str,
    depth: usize,
) -> anyhow::Result<(usize, f32, Vec<f32>)> {
    use nxrt_loader::GgufMetadataValue::{Float32, Float64, String, Uint32};
    use std::io::{Read, Seek, SeekFrom};

    let meta = &index.index.metadata;
    let Some(String(arch)) = meta.get("general.architecture") else {
        anyhow::bail!("GGUF has no general.architecture");
    };
    let Some(Uint32(width)) = meta.get(format!("{arch}.embedding_length").as_str()) else {
        anyhow::bail!("GGUF has no unsigned {arch}.embedding_length");
    };
    let width = *width as usize;
    anyhow::ensure!(
        width > 0 && depth.is_multiple_of(width),
        "invalid grouped RMS width {width} for {depth} channels"
    );
    let epsilon = match meta.get(format!("{arch}.attention.layer_norm_rms_epsilon").as_str()) {
        Some(Float32(epsilon)) => *epsilon,
        Some(Float64(epsilon)) => *epsilon as f32,
        _ => anyhow::bail!("GGUF has no {arch}.attention.layer_norm_rms_epsilon"),
    };
    let storage = &index
        .index
        .tensors
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("GGUF has no RMS scale {name}"))?
        .storage;
    anyhow::ensure!(
        storage.dtype == nxrt_ir::DataType::Float32 && storage.shape == [depth],
        "GGUF RMS scale {name} must have {depth} FP32 entries"
    );
    let file = &mut files[index.tensor_sources[name]];
    let mut bytes = vec![0; storage.bytes];
    file.seek(SeekFrom::Start(storage.offset as u64))?;
    file.read_exact(&mut bytes)?;
    let scale = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    Ok((width, epsilon, scale))
}

fn gguf_grouped_norm(
    graph: &mut nxrt_ir::Graph,
    input: nxrt_ir::ValueId,
    width: usize,
    epsilon: f32,
    scale: &[f32],
) -> anyhow::Result<nxrt_ir::ValueId> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let depth = scale.len();
    let groups = depth / width;
    let mut initializer = |dtype, shape: Vec<usize>, bytes| {
        let value = graph.create_value(dtype, static_shape(shape.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, bytes))),
        );
        value
    };
    let scale = initializer(
        DataType::Float32,
        vec![depth],
        scale.iter().flat_map(|n| n.to_le_bytes()).collect(),
    );
    let mut shape = |dims: &[i64]| {
        initializer(
            DataType::Int64,
            vec![dims.len()],
            dims.iter().flat_map(|n| n.to_le_bytes()).collect(),
        )
    };
    let input_shape = shape(&[0, 0, groups as i64, width as i64]);
    let scale_shape = shape(&[groups as i64, width as i64]);
    let flat = shape(&[0, 0, depth as i64]);
    let grouped = graph.create_value(DataType::Float32, static_shape([1, 1, groups, width]));
    let grouped_scale = graph.create_value(DataType::Float32, static_shape([groups, width]));
    let normalized = graph.create_value(DataType::Float32, static_shape([1, 1, groups, width]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 1, depth]));
    graph.insert_node(Node::new(
        NodeId(20),
        "Reshape",
        vec![Some(input), Some(input_shape)],
        vec![grouped],
    ));
    graph.insert_node(Node::new(
        NodeId(21),
        "Reshape",
        vec![Some(scale), Some(scale_shape)],
        vec![grouped_scale],
    ));
    let mut rms = Node::new(
        NodeId(22),
        "RMSNormalization",
        vec![Some(grouped), Some(grouped_scale)],
        vec![normalized],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(epsilon));
    graph.insert_node(rms);
    graph.insert_node(Node::new(
        NodeId(23),
        "Reshape",
        vec![Some(normalized), Some(flat)],
        vec![output],
    ));
    Ok(output)
}

fn q8_reference(bytes: &[u8], input: &[f32]) -> Vec<f32> {
    bytes
        .chunks_exact(input.len() / 32 * 34)
        .map(|row| {
            row.chunks_exact(34)
                .zip(input.chunks_exact(32))
                .map(|(block, input)| {
                    let scale =
                        half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                    scale
                        * block[2..]
                            .iter()
                            .zip(input)
                            .map(|(&q, x)| (q as i8 as f32) * x)
                            .sum::<f32>()
                })
                .sum()
        })
        .collect()
}

fn max_abs_difference(actual: &[u8], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len() * 4);
    actual
        .chunks_exact(4)
        .zip(expected)
        .map(|(actual, &expected)| {
            let actual = f32::from_ne_bytes(actual.try_into().unwrap());
            assert!(actual.is_finite() && expected.is_finite());
            (actual - expected).abs()
        })
        .fold(0., f32::max)
}

#[allow(clippy::too_many_arguments)]
fn add_gguf_mixer(
    graph: &mut nxrt_ir::Graph,
    normalized: nxrt_ir::ValueId,
    projected: nxrt_ir::ValueId,
    up_name: &str,
    up_bytes: usize,
    streams: usize,
    width: usize,
    lowrank: usize,
) {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let depth = width * streams;
    let weights = graph.create_named_value(up_name, DataType::Uint8, static_shape([up_bytes]));
    graph.add_input(weights);
    let mut id = 40;
    let mut emit = |op: &str,
                    inputs: &[nxrt_ir::ValueId],
                    dims: &[usize],
                    attributes: &[(&str, Attribute)]| {
        let output = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
        let mut node = Node::new(
            NodeId(id),
            op,
            inputs.iter().copied().map(Some).collect(),
            vec![output],
        );
        id += 1;
        node.attributes
            .extend(attributes.iter().map(|(k, v)| (k.to_string(), v.clone())));
        graph.insert_node(node);
        output
    };
    let decoded = emit(
        "DequantizePacked",
        &[weights],
        &[depth, lowrank],
        &[
            ("format", Attribute::String(b"gguf:q8_0".to_vec())),
            ("shape", Attribute::Ints(vec![depth as i64, lowrank as i64])),
        ],
    );
    let transposed = emit("Transpose", &[decoded], &[lowrank, depth], &[]);

    let mut initializer = |dtype, shape: Vec<usize>, data| {
        let value = graph.create_value(dtype, static_shape(shape.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, data))),
        );
        value
    };
    let divisor = initializer(
        DataType::Float32,
        vec![],
        (streams as f32).to_le_bytes().to_vec(),
    );
    let two = initializer(DataType::Float32, vec![], 2_f32.to_le_bytes().to_vec());
    let mut vector = |ints: &[i64]| {
        initializer(
            DataType::Int64,
            vec![ints.len()],
            ints.iter().flat_map(|i| i.to_le_bytes()).collect(),
        )
    };
    let zero = vector(&[0]);
    let middle = vector(&[lowrank as i64]);
    let end = vector(&[(lowrank + streams) as i64]);
    let last = vector(&[-1]);
    let reduce_axis = vector(&[-2]);
    let grouped_shape = vector(&[0, 0, streams as i64, width as i64]);

    let mut emit = |op: &str,
                    inputs: &[nxrt_ir::ValueId],
                    dims: &[usize],
                    attributes: &[(&str, Attribute)]| {
        let output = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
        let mut node = Node::new(
            NodeId(id),
            op,
            inputs.iter().copied().map(Some).collect(),
            vec![output],
        );
        id += 1;
        node.attributes
            .extend(attributes.iter().map(|(k, v)| (k.to_string(), v.clone())));
        graph.insert_node(node);
        output
    };
    let narrow = [1, 1, lowrank];
    let full = [1, 1, depth];
    let inject = [1, 1, streams];
    let down = emit("Slice", &[projected, zero, middle, last], &narrow, &[]);
    let down = emit("Div", &[down, divisor], &narrow, &[]);
    let down = emit("Swish", &[down], &narrow, &[]);
    let up = emit("MatMul", &[down, transposed], &full, &[]);
    let gate = emit("Sigmoid", &[up], &full, &[]);
    let product = emit("Mul", &[gate, normalized], &full, &[]);
    let shaped = emit(
        "Reshape",
        &[product, grouped_shape],
        &[1, 1, streams, width],
        &[],
    );
    let mixed = emit(
        "ReduceMean",
        &[shaped, reduce_axis],
        &[1, 1, width],
        &[("keepdims", Attribute::Int(0))],
    );
    let injection = emit("Slice", &[projected, middle, end, last], &inject, &[]);
    let injection = emit("Div", &[injection, divisor], &inject, &[]);
    let injection = emit("Sigmoid", &[injection], &inject, &[]);
    let injection = emit("Mul", &[injection, two], &inject, &[]);
    graph.add_output(mixed);
    graph.add_output(injection);
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_half_projection() -> anyhow::Result<()> {
    for dtype in [nxrt_ir::DataType::Float16, nxrt_ir::DataType::BFloat16] {
        check_whole_graph_half_projection(dtype)?;
    }
    Ok(())
}

fn check_whole_graph_half_projection(dtype: nxrt_ir::DataType) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let (depth, columns) = (2048, 12);
    let weights: Vec<_> = (0..columns * depth)
        .map(|i| ((i * 11 % 37) as f32 - 18.) / 16.)
        .collect();
    let weight_bytes: Vec<_> = weights
        .iter()
        .flat_map(|&v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits().to_le_bytes()
            } else {
                half::bf16::from_f32(v).to_bits().to_le_bytes()
            }
        })
        .collect();
    let mut weight_buffer = device.allocate(weight_bytes.len(), true)?;
    weight_buffer.host_bytes()?.copy_from_slice(&weight_bytes);

    for rows in [1, 2, 3, 4, 17] {
        let mut graph = ir();
        let x = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
        let w = graph.create_value(dtype, static_shape([columns, depth]));
        let cast = graph.create_value(DataType::Float32, static_shape([columns, depth]));
        let rhs = graph.create_value(DataType::Float32, static_shape([depth, columns]));
        let projection = graph.create_value(DataType::Float32, static_shape([1, rows, columns]));
        let y = graph.create_value(DataType::Float32, static_shape([1, rows, columns]));
        graph.add_input(x);
        graph.add_input(w);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(w)], vec![cast]);
        node.attributes.insert("to".into(), Attribute::Int(1));
        graph.insert_node(node);
        graph.insert_node(Node::new(
            NodeId(1),
            "Transpose",
            vec![Some(cast)],
            vec![rhs],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "MatMul",
            vec![Some(x), Some(rhs)],
            vec![projection],
        ));
        graph.insert_node(Node::new(NodeId(3), "Neg", vec![Some(projection)], vec![y]));
        let executable = crate::drift::graph::compile(&device, &graph)?;

        let input: Vec<_> = (0..rows * depth)
            .map(|i| ((i * 13 % 23) as f32 - 11.) / 64.)
            .collect();
        let x_buffer = shared(&device, &input)?;
        let mut output = device.allocate(rows * columns * 4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                x_buffer.span(0..input.len() * 4)?,
                weight_buffer.span(0..weight_bytes.len())?,
            ],
            outputs: &[output.span(0..rows * columns * 4)?],
        }])?;
        let expected: Vec<_> = input
            .chunks_exact(depth)
            .flat_map(|x| {
                weights
                    .chunks_exact(depth)
                    .map(move |row| -x.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
            })
            .collect();
        assert!(
            max_abs_difference(output.host_bytes()?, &expected) < 1e-5,
            "{dtype:?} projection differs for {rows} input rows"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_expand_and_bidirectional_broadcast() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    let a = graph.create_value(DataType::Float32, static_shape([1, 2, 1]));
    let b = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
    let target = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_initializer(
        target,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![3],
            [1_i64, 2, 4]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    let expanded = graph.create_value(DataType::Float32, static_shape([1, 2, 4]));
    let difference = graph.create_value(DataType::Float32, static_shape([1, 2, 4]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 2, 4]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(b), Some(target)],
        vec![expanded],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Sub",
        vec![Some(a), Some(b)],
        vec![difference],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Mul",
        vec![Some(difference), Some(expanded)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![6., 12.], vec![1., 2., 4., 8.], vec![0.; 8]];
    host_run(&executable, &mut values, &[0, 1], &[2])?;
    assert_eq!(values[2], [5., 8., 8., -16., 11., 20., 32., 32.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_omits_unused_boundaries() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let a = graph.create_value(DataType::Float32, static_shape([4]));
    let unused = graph.create_value(DataType::Float32, static_shape([4]));
    let b = graph.create_value(DataType::Float32, static_shape([4]));
    let output = graph.create_value(DataType::Float32, static_shape([4]));
    for input in [a, unused, b] {
        graph.add_input(input);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![output],
    ));

    let executable = crate::drift::graph::compile(&device, &graph)?;
    assert_eq!(executable.inputs.len(), 2);
    let kernel = crate::drift::graph::prepare(device.0.api.clone(), &graph)?;
    let values = [[1.0_f32; 4], [100.0; 4], [2.0; 4]];
    let inputs = values
        .iter()
        .map(|data| {
            TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Float32,
                &[4],
                &[1],
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let mut data = [0.0_f32; 4];
    let output = TensorMut::new(
        DevicePtrMut(data.as_mut_ptr().cast()),
        DataType::Float32,
        &[4],
        &[1],
        DeviceId::cpu(),
    );
    kernel.execute(&inputs, &mut [output])?;
    assert_eq!(data, [3.0; 4]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_index_arithmetic() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let scalar = graph.create_value(DataType::Int64, static_shape([]));
    let quotient = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let difference = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 4]));
    let output = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let joined = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let reversed = graph.create_value(DataType::Int64, static_shape([1, 2]));
    let contiguous = graph.create_value(DataType::Int64, static_shape([1, 2]));
    let mut scalar_vector = |value: i64| {
        let id = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                value.to_le_bytes().to_vec(),
            ))),
        );
        id
    };
    let axis = scalar_vector(-1);
    let start = scalar_vector(3);
    let end = scalar_vector(i64::MIN);
    let step = scalar_vector(-2);
    let zero = scalar_vector(0);
    let two = scalar_vector(2);
    graph.add_input(input);
    graph.add_input(scalar);
    graph.add_output(joined);
    graph.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(input), Some(scalar)],
        vec![quotient],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Sub",
        vec![Some(quotient), Some(scalar)],
        vec![difference],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Greater",
        vec![Some(quotient), Some(scalar)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "Where",
        vec![Some(mask), Some(difference), Some(input)],
        vec![output],
    ));
    graph.insert_node(Node::new(
        NodeId(4),
        "Slice",
        vec![Some(output), Some(start), Some(end), Some(axis), Some(step)],
        vec![reversed],
    ));
    graph.insert_node(Node::new(
        NodeId(5),
        "Slice",
        vec![Some(output), Some(zero), Some(two), Some(axis)],
        vec![contiguous],
    ));
    let mut concat = Node::new(
        NodeId(6),
        "Concat",
        vec![Some(reversed), Some(contiguous)],
        vec![joined],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(concat);
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let values = [-(1_i64 << 50) - 7, -1, 0, (1_i64 << 54) + 31];
    let divisor = 7_i64;
    let mut x = device.allocate(32, true)?;
    let mut d = device.allocate(8, true)?;
    let mut y = device.allocate(32, true)?;
    for (bytes, value) in x.host_bytes()?.chunks_exact_mut(8).zip(values) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    d.host_bytes()?.copy_from_slice(&divisor.to_le_bytes());
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[x.span(0..32)?, d.span(0..8)?],
        outputs: &[y.span(0..32)?],
    }])?;
    for (actual, index) in y.host_bytes()?.chunks_exact(8).zip([3, 1, 0, 1]) {
        let value = values[index];
        assert_eq!(
            i64::from_le_bytes(actual.try_into().unwrap()),
            if value / divisor > divisor {
                value / divisor - divisor
            } else {
                value
            }
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_checked_gather_elements() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    let data = graph.create_value(DataType::Float32, static_shape([1, 3, 2]));
    let indices = graph.create_value(DataType::Int64, static_shape([1, 2, 2]));
    let updates = graph.create_value(DataType::Float32, static_shape([1, 2, 2]));
    let next_state = graph.create_value(DataType::Float32, static_shape([1, 3, 2]));
    let gathered = graph.create_value(DataType::Float32, static_shape([1, 2, 2]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 2, 2]));
    graph.add_input(data);
    graph.add_input(indices);
    graph.add_input(updates);
    graph.add_output(output);
    let mut scatter = Node::new(
        NodeId(3),
        "ScatterElements",
        vec![Some(data), Some(indices), Some(updates)],
        vec![next_state],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(scatter);
    let mut gather = Node::new(
        NodeId(0),
        "GatherElements",
        vec![Some(next_state), Some(indices)],
        vec![gathered],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(gather);
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(gathered)],
        vec![output],
    ));
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

    let x = [1_f32, 2., 3., 4., 5., 6.];
    let update_values = [10_f32, 20., 30., 40.];
    let run = |positions: &[i64; 4], result: *mut f32| {
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 3, 2],
                    &[6, 2, 1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(positions.as_ptr().cast()),
                    DataType::Int64,
                    &[1, 2, 2],
                    &[4, 2, 1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(update_values.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 2],
                    &[4, 2, 1],
                    DeviceId::cpu(),
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(result.cast()),
                DataType::Float32,
                &[1, 2, 2],
                &[4, 2, 1],
                DeviceId::cpu(),
            )],
        )
    };
    let mut result = [0.; 4];
    for invalid in [i64::MAX, 3, -4] {
        let error = run(&[2, -2, 0, invalid], result.as_mut_ptr()).unwrap_err();
        assert!(
            error.to_string().contains("outside the selected axis"),
            "{error}"
        );
        assert_eq!(
            result, [0.; 4],
            "invalid indices must not publish model outputs"
        );
    }
    run(&[2, -2, 0, -3], result.as_mut_ptr())?;
    assert_eq!(result, [-10., -20., -30., -40.]);
    // SAFETY: the same configured backend implements the shared Metal allocator.
    let shared = unsafe { crate::shared_tensor::SharedBackend::load(std::path::Path::new(&path)) }?;
    let allocation = shared.allocate(vec![1, 2, 2])?;
    let address = allocation.as_ptr();
    let _scratch = crate::shared_tensor::SharedScratch::new(allocation);
    run(&[2, -2, 0, -3], address)?;
    // SAFETY: the synchronous execution initialized all four elements.
    assert_eq!(unsafe { std::slice::from_raw_parts(address, 4) }, result);
    assert!(run(&[2, -2, 0, 3], address).is_err());
    run(&[2, -2, 0, -3], address)?;
    // SAFETY: the successful retry initialized the complete scratch buffer again.
    assert_eq!(unsafe { std::slice::from_raw_parts(address, 4) }, result);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rank_five_singletons() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let x = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    let y = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 1, 4]));
    let scale = graph.create_value(DataType::Float32, static_shape([4]));
    let normalized = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    let product = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 3, 1, 2, 4]));
    graph.add_input(x);
    graph.add_input(y);
    graph.add_input(scale);
    graph.set_opset_import(String::new(), 23);
    let mut rms = Node::new(
        NodeId(2),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![normalized],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-2));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(0.25));
    graph.insert_node(rms);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(normalized), Some(y)],
        vec![product],
    ));
    let mut transpose = Node::new(NodeId(1), "Transpose", vec![Some(product)], vec![output]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 3, 2, 1, 4]));
    graph.insert_node(transpose);
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        (1..=24).map(|v| v as f32).collect(),
        vec![1., 2., 3., 4., 5., 6., 7., 8.],
        vec![1., 2., 1., 2.],
        vec![0.; 24],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3])?;
    for row in 0..3 {
        for batch in 0..2 {
            for channel in 0..4 {
                let block = &values[0][batch * 12..(batch + 1) * 12];
                let rms = (block.iter().map(|x| x * x).sum::<f32>() / 12. + 0.25).sqrt();
                let expected = block[row * 4 + channel] / rms
                    * values[2][channel]
                    * values[1][batch * 4 + channel];
                let actual = values[3][(row * 2 + batch) * 4 + channel];
                assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_casts_internal_bool_mask() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let x = graph.create_value(DataType::Int64, static_shape([5]));
    let zero = graph.create_value(DataType::Int64, static_shape([]));
    let positive = graph.create_value(DataType::Bool, static_shape([5]));
    let nonnegative = graph.create_value(DataType::Bool, static_shape([5]));
    let mask = graph.create_value(DataType::Bool, static_shape([5]));
    let counts = graph.create_value(DataType::Int64, static_shape([5]));
    let float_mask = graph.create_value(DataType::Float32, static_shape([5]));
    graph.add_input(x);
    graph.add_input(zero);
    graph.add_output(counts);
    graph.add_output(float_mask);
    let index = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        index,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            (-1_i64).to_le_bytes().to_vec(),
        ))),
    );
    let last_count = graph.create_value(DataType::Int64, static_shape([]));
    graph.insert_node(Node::new(
        NodeId(5),
        "GatherND",
        vec![Some(counts), Some(index)],
        vec![last_count],
    ));
    graph.add_output(last_count);
    for (id, op, out) in [(0, "Greater", positive), (1, "GreaterOrEqual", nonnegative)] {
        graph.insert_node(Node::new(
            NodeId(id),
            op,
            vec![Some(x), Some(zero)],
            vec![out],
        ));
    }
    graph.insert_node(Node::new(
        NodeId(2),
        "And",
        vec![Some(positive), Some(nonnegative)],
        vec![mask],
    ));
    for (id, (out, dtype)) in [(counts, DataType::Int64), (float_mask, DataType::Float32)]
        .into_iter()
        .enumerate()
    {
        let mut cast = Node::new(NodeId(id as u32 + 3), "Cast", vec![Some(mask)], vec![out]);
        cast.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        graph.insert_node(cast);
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut words = device.allocate(40, true)?;
    for (bytes, value) in words
        .host_bytes()?
        .chunks_exact_mut(8)
        .zip([-5_i64, 9, 0, -1, 1 << 48])
    {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    let mut threshold = device.allocate(8, true)?;
    threshold
        .host_bytes()?
        .copy_from_slice(&0_i64.to_le_bytes());
    let mut counts = device.allocate(40, true)?;
    let mut floats = device.allocate(20, true)?;
    let mut last = device.allocate(8, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[words.span(0..40)?, threshold.span(0..8)?],
        outputs: &[counts.span(0..40)?, floats.span(0..20)?, last.span(0..8)?],
    }])?;
    assert_eq!(
        i64::from_le_bytes(last.host_bytes()?.try_into().unwrap()),
        1
    );
    for (slot, want) in [0_i64, 1, 0, 0, 1].into_iter().enumerate() {
        let actual = i64::from_le_bytes(
            counts.host_bytes()?[slot * 8..slot * 8 + 8]
                .try_into()
                .unwrap(),
        );
        let float = f32::from_le_bytes(
            floats.host_bytes()?[slot * 4..slot * 4 + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(actual, want);
        assert_eq!(float, want as f32);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_constant_pad() -> anyhow::Result<()> {
    check_whole_graph_constant_pad(2)?;
    check_whole_graph_constant_pad(0)
}

fn check_whole_graph_constant_pad(width: usize) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Float32, static_shape([2, width]));
    let padded = graph.create_value(DataType::Float32, static_shape([2, width + 3]));
    let output = graph.create_value(DataType::Float32, static_shape([2, width + 3]));
    let pads = graph.create_value(DataType::Int64, static_shape([4]));
    let fill = graph.create_value(DataType::Float32, static_shape([]));
    graph.set_initializer(
        pads,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![4],
            [0_i64, 1, 0, 2]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    graph.set_initializer(
        fill,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            f32::NEG_INFINITY.to_le_bytes().to_vec(),
        ))),
    );
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Pad",
        vec![Some(input), Some(pads), Some(fill)],
        vec![padded],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(padded)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![1., 2., 3., 4.], vec![0.; 2 * (width + 3)]];
    let inputs = if width == 0 { &[][..] } else { &[0][..] };
    host_run(&executable, &mut values, inputs, &[1])?;
    let inf = f32::INFINITY;
    if width == 0 {
        assert_eq!(values[1], [inf; 6]);
    } else {
        assert_eq!(
            values[1],
            [inf, -1., -2., inf, inf, inf, -3., -4., inf, inf]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_relu_topk() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    let scores = graph.create_value(DataType::Float32, static_shape([1, 8]));
    let activated = graph.create_value(DataType::Float32, static_shape([1, 8]));
    let k = graph.create_value(DataType::Int64, static_shape([1]));
    let selected = graph.create_value(DataType::Float32, static_shape([1, 5]));
    let indices = graph.create_value(DataType::Int64, static_shape([1, 5]));
    graph.set_initializer(
        k,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            5_i64.to_le_bytes().to_vec(),
        ))),
    );
    graph.add_input(scores);
    graph.add_output(selected);
    graph.add_output(indices);
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(scores)],
        vec![activated],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "TopK",
        vec![Some(activated), Some(k)],
        vec![selected, indices],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let x = shared(&device, &[-2., 3., 3., -4., 6., 0., 2., -8.])?;
    let mut selected = device.allocate(20, true)?;
    let mut indices = device.allocate(40, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[x.span(0..32)?],
        outputs: &[selected.span(0..20)?, indices.span(0..40)?],
    }])?;
    assert_eq!(
        max_abs_difference(selected.host_bytes()?, &[6., 3., 3., 2., 0.]),
        0.
    );
    for (actual, expected) in indices.host_bytes()?.chunks_exact(8).zip([4, 1, 2, 6, 0]) {
        assert_eq!(i64::from_le_bytes(actual.try_into().unwrap()), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_router_preserves_ties_and_denominator_floor() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    for (rows, floor, expected_weight) in [
        (1, 0.125_f32, 0.0625),
        (1, 0.015625_f32, 0.25),
        (2, 0.125_f32, 0.0625),
        (2, 0.015625_f32, 0.25),
    ] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let scores = graph.create_value(DataType::Float32, static_shape([rows, 128]));
        let probs = graph.create_value(DataType::Float32, static_shape([rows, 128]));
        let selected = graph.create_value(DataType::Float32, static_shape([rows, 4]));
        let indices = graph.create_value(DataType::Int64, static_shape([rows, 4]));
        let sum = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        let denominator = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        let weights = graph.create_value(DataType::Float32, static_shape([rows, 4]));
        let mut scalar = |dtype, dims: Vec<usize>, data: Vec<u8>| {
            let value = graph.create_value(dtype, static_shape(dims.iter().copied()));
            graph.set_initializer(
                value,
                WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data))),
            );
            value
        };
        let k = scalar(DataType::Int64, vec![1], 4_i64.to_le_bytes().to_vec());
        let axis = scalar(DataType::Int64, vec![1], 1_i64.to_le_bytes().to_vec());
        let min = scalar(DataType::Float32, vec![], floor.to_le_bytes().to_vec());
        graph.add_input(scores);
        graph.add_output(weights);
        graph.add_output(indices);
        for (op, inputs, outputs) in [
            ("Softmax", vec![Some(scores)], vec![probs]),
            ("TopK", vec![Some(probs), Some(k)], vec![selected, indices]),
            ("ReduceSum", vec![Some(selected), Some(axis)], vec![sum]),
            ("Clip", vec![Some(sum), Some(min)], vec![denominator]),
            (
                "Div",
                vec![Some(selected), Some(denominator)],
                vec![weights],
            ),
        ] {
            let mut node = Node::new(NodeId(0), op, inputs, outputs);
            if op == "ReduceSum" {
                node.attributes.insert("keepdims".into(), Attribute::Int(1));
            }
            graph.insert_node(node);
        }
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut samples = vec![0.0; rows * 128];
        let mut expected_weights = vec![expected_weight; 4];
        let mut expected_indices = vec![0, 1, 2, 3];
        if rows == 2 {
            samples[128..].fill(f32::NEG_INFINITY);
            let other_indices = [17, 34, 89, 123];
            for index in other_indices {
                samples[128 + index] = 0.0;
            }
            expected_weights.extend([0.25; 4]);
            expected_indices.extend(other_indices);
        }
        let x = shared(&device, &samples)?;
        let mut weights = device.allocate(rows * 16, true)?;
        let mut indices = device.allocate(rows * 32, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[x.span(0..rows * 512)?],
            outputs: &[weights.span(0..rows * 16)?, indices.span(0..rows * 32)?],
        }])?;
        assert_eq!(
            max_abs_difference(weights.host_bytes()?, &expected_weights),
            0.0
        );
        for (bytes, expected) in indices.host_bytes()?.chunks_exact(8).zip(expected_indices) {
            assert_eq!(
                i64::from_le_bytes(bytes.try_into().unwrap()),
                expected as i64
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_parallel_topk_preserves_payloads_and_ties() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    for (channels, count, pad) in [(256, 9, 0), (1030, 65, 0), (1030, 65, 37)] {
        let mut samples = vec![0_f32; channels];
        if channels > 256 {
            for (index, score) in samples.iter_mut().enumerate() {
                *score = ((index * 73 % 101) as f32 - 50.0) / 32.0;
            }
        }
        samples[1] = -0.0;
        samples[31] = f32::INFINITY;
        samples[41] = f32::NEG_INFINITY;
        samples[129] = f32::from_bits(0x7fc00003);
        samples[130] = f32::from_bits(0xffc00003);
        samples[131] = f32::INFINITY;
        samples[159] = f32::from_bits(0x7fc00003);
        samples[channels - 1] = f32::from_bits(u32::MAX);
        if pad != 0 {
            samples.fill(f32::NEG_INFINITY);
            samples[5] = f32::from_bits(0xffc00003);
            samples[7] = 1.0;
            samples[31] = 1.0;
        }
        let input_buffer = shared(&device, &samples)?;
        samples.resize(channels + pad, f32::NEG_INFINITY);

        for largest in [false, true] {
            let mut graph = ir();
            let scores = graph.create_value(DataType::Float32, static_shape([1, channels]));
            let k = graph.create_value(DataType::Int64, static_shape([1]));
            let selected = graph.create_value(DataType::Float32, static_shape([1, count]));
            let indices = graph.create_value(DataType::Int64, static_shape([1, count]));
            graph.set_initializer(
                k,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (count as i64).to_le_bytes().to_vec(),
                ))),
            );
            graph.add_input(scores);
            let scores = if pad == 0 {
                scores
            } else {
                let pads = graph.create_value(DataType::Int64, static_shape([4]));
                let fill = graph.create_value(DataType::Float32, static_shape([]));
                let padded =
                    graph.create_value(DataType::Float32, static_shape([1, channels + pad]));
                graph.set_initializer(
                    pads,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![4],
                        [0i64, 0, 0, pad as i64]
                            .into_iter()
                            .flat_map(i64::to_le_bytes)
                            .collect(),
                    ))),
                );
                graph.set_initializer(
                    fill,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Float32,
                        vec![],
                        f32::NEG_INFINITY.to_le_bytes().to_vec(),
                    ))),
                );
                graph.insert_node(Node::new(
                    NodeId(1),
                    "Pad",
                    vec![Some(scores), Some(pads), Some(fill)],
                    vec![padded],
                ));
                padded
            };
            graph.add_output(selected);
            graph.add_output(indices);
            let mut topk = Node::new(
                NodeId(0),
                "TopK",
                vec![Some(scores), Some(k)],
                vec![selected, indices],
            );
            topk.attributes
                .insert("largest".into(), Attribute::Int(i64::from(largest)));
            graph.insert_node(topk);

            let executable = crate::drift::graph::compile(&device, &graph)?;
            let mut selected = device.allocate(count * 4, true)?;
            let mut indices = device.allocate(count * 8, true)?;
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[input_buffer.span(0..channels * 4)?],
                outputs: &[selected.span(0..count * 4)?, indices.span(0..count * 8)?],
            }])?;
            let mut expected: Vec<_> = (0..samples.len()).collect();
            expected.sort_by(|&a, &b| {
                let order = samples[a].total_cmp(&samples[b]);
                (if largest { order.reverse() } else { order }).then(a.cmp(&b))
            });
            for ((value, index), expected) in selected
                .host_bytes()?
                .chunks_exact(4)
                .zip(indices.host_bytes()?.chunks_exact(8))
                .zip(expected)
            {
                assert_eq!(
                    i64::from_le_bytes(index.try_into().unwrap()),
                    expected as i64
                );
                assert_eq!(
                    u32::from_le_bytes(value.try_into().unwrap()),
                    samples[expected].to_bits()
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_extrema() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Int64, static_shape([2, 3]));
    let axis = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        axis,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            (-1_i64).to_le_bytes().to_vec(),
        ))),
    );
    let maximum = graph.create_value(DataType::Int64, static_shape([2]));
    let minimum = graph.create_value(DataType::Int64, static_shape([2]));
    graph.add_input(input);
    for (id, op, out) in [(0, "ReduceMax", maximum), (1, "ReduceMin", minimum)] {
        let mut node = Node::new(NodeId(id), op, vec![Some(input), Some(axis)], vec![out]);
        node.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(node);
        graph.add_output(out);
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let samples = [i64::MIN, 1_i64 << 45, (1_i64 << 45) + 7, -1, -5, i64::MAX];
    let mut input = device.allocate(48, true)?;
    let mut maximum = device.allocate(16, true)?;
    let mut minimum = device.allocate(16, true)?;
    for (bytes, value) in input.host_bytes()?.chunks_exact_mut(8).zip(samples) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[input.span(0..48)?],
        outputs: &[maximum.span(0..16)?, minimum.span(0..16)?],
    }])?;
    for (output, expected) in [
        (&mut maximum, [samples[2], samples[5]]),
        (&mut minimum, [samples[0], samples[4]]),
    ] {
        for (bytes, value) in output.host_bytes()?.chunks_exact(8).zip(expected) {
            assert_eq!(i64::from_le_bytes(bytes.try_into().unwrap()), value);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_prefix_sum() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Int64, static_shape([2, 4]));
    let axis = graph.create_value(DataType::Int64, static_shape([]));
    graph.set_initializer(
        axis,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![],
            (-1_i64).to_le_bytes().to_vec(),
        ))),
    );
    let sums = graph.create_value(DataType::Int64, static_shape([2, 4]));
    let result = graph.create_value(DataType::Int64, static_shape([2, 4]));
    graph.add_input(input);
    graph.add_output(result);
    graph.insert_node(Node::new(
        NodeId(0),
        "CumSum",
        vec![Some(input), Some(axis)],
        vec![sums],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(input), Some(sums)],
        vec![result],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let samples = [(1_i64 << 32) - 1, 1, -3, 8, -3, -4, 0, 2];
    let mut input = device.allocate(64, true)?;
    let mut output = device.allocate(64, true)?;
    for (bytes, value) in input.host_bytes()?.chunks_exact_mut(8).zip(samples) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[input.span(0..64)?],
        outputs: &[output.span(0..64)?],
    }])?;
    for (row, actual) in samples
        .chunks_exact(4)
        .zip(output.host_bytes()?.chunks_exact(32))
    {
        let mut sum = 0;
        for (&value, actual) in row.iter().zip(actual.chunks_exact(8)) {
            sum += value;
            assert_eq!(i64::from_le_bytes(actual.try_into().unwrap()), sum + value);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_scatter_add_and_gather() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    let mut value = || graph.create_value(DataType::Int64, static_shape([1, 4]));
    let (data, positions, updates, state, result) = (value(), value(), value(), value(), value());
    for id in [data, positions, updates] {
        graph.add_input(id);
    }
    graph.add_output(state);
    graph.add_output(result);
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(data), Some(positions), Some(updates)],
        vec![state],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(-1));
    scatter
        .attributes
        .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    graph.insert_node(scatter);
    let mut gather = Node::new(
        NodeId(1),
        "GatherElements",
        vec![Some(state), Some(positions)],
        vec![result],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(gather);
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let data = [121_i64, (1 << 32) - 1, 2, -5];
    let updates = [1_i64, -7, 9, 3];
    let run = |positions: [i64; 4], state: &mut [i64; 4], result: &mut [i64; 4]| {
        let input = |data: &[i64; 4]| {
            TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Int64,
                &[1, 4],
                &[4, 1],
                DeviceId::cpu(),
            )
        };
        let output = |data: &mut [i64; 4]| {
            TensorMut::new(
                DevicePtrMut(data.as_mut_ptr().cast()),
                DataType::Int64,
                &[1, 4],
                &[4, 1],
                DeviceId::cpu(),
            )
        };
        kernel.execute(
            &[input(&data), input(&positions), input(&updates)],
            &mut [output(state), output(result)],
        )
    };
    let mut state = [0; 4];
    let mut result = [0; 4];
    assert!(run([1, -1, i64::MAX, 2], &mut state, &mut result).is_err());
    assert_eq!(state, [0; 4]);
    assert_eq!(result, [0; 4]);
    run([1, -1, 1, 2], &mut state, &mut result)?;
    assert_eq!(state, [121, (1 << 32) + 9, 5, -12]);
    assert_eq!(result, [(1 << 32) + 9, -12, (1 << 32) + 9, 5]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_scatter_compact_status() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};

    let device = metal_device()?;
    for index_channels in [1, 4] {
        let mut builder = device.builder()?;
        let data = Tensor::new([1, 2, 3, 4], Scalar::F32)?;
        let indices = Tensor::new([1, 1, 1, 4 * index_channels as i32], Scalar::I32)?;
        let updates = Tensor::new([1, 2, 1, 4], Scalar::F32)?;
        let inputs = [
            builder.input(data)?,
            builder.input(indices)?,
            builder.input(updates)?,
        ];
        let mut scatter = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
        scatter.attributes.insert("axis".into(), Attribute::Int(2));
        let shapes = [
            vec![1, 2, 3, 4],
            vec![1, 2, 1, index_channels],
            vec![1, 2, 1, 4],
        ];
        let (output, status) = crate::scatter::emit_checked(
            &mut builder,
            &scatter,
            18,
            &inputs,
            &shapes,
            DataType::Float32,
            data,
            true,
            false,
        )?;
        let (shared_check_output, shared_check_status) = crate::scatter::emit_checked(
            &mut builder,
            &scatter,
            18,
            &inputs,
            &shapes,
            DataType::Float32,
            data,
            false,
            false,
        )?;
        assert!(shared_check_status.is_none());
        let executable = builder.compile(&[
            output,
            status.expect("checked Scatter reports status"),
            shared_check_output,
        ])?;
        let mut values = vec![
            vec![0.0; 24],
            vec![0.0; 4 * index_channels],
            vec![7.0; 8],
            vec![0.0; 24],
            vec![0.0; 1],
            vec![0.0; 24],
        ];
        for (index, pair) in values[1].chunks_exact_mut(2).enumerate() {
            let bits = if index < index_channels { 1 } else { u32::MAX };
            pair[0] = f32::from_bits(bits);
            pair[1] = f32::from_bits(if index < index_channels { 0 } else { u32::MAX });
        }
        let high_word = values[1].len() - 1;
        values[1][high_word] = f32::from_bits(1);
        host_run(&executable, &mut values, &[0, 1, 2], &[3, 4, 5])?;
        assert_eq!(values[4], [1.0]);
        assert_eq!(values[3], values[5]);
        values[1][high_word] = f32::from_bits(u32::MAX);
        host_run(&executable, &mut values, &[0, 1, 2], &[3, 4, 5])?;
        let mut expected = [0.0; 24];
        expected[4..8].fill(7.0);
        expected[20..24].fill(7.0);
        assert_eq!(values[3], expected);
        assert_eq!(values[5], expected);
        assert_eq!(values[4], [0.0]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_float_equal_where() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let scores = graph.create_value(DataType::Float32, static_shape([4]));
    let masked_value = graph.create_value(DataType::Float32, static_shape([]));
    let fallback = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([4]));
    let output = graph.create_value(DataType::Float32, static_shape([4]));
    for id in [scores, masked_value, fallback] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(scores), Some(masked_value)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Where",
        vec![Some(mask), Some(fallback), Some(scores)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![-0., f32::NAN, 1., 0.],
        vec![0.],
        vec![-8.],
        vec![0.; 4],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3])?;
    assert_eq!(values[3][0], -8.);
    assert!(values[3][1].is_nan());
    assert_eq!(&values[3][2..], [1., -8.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rank_lookup() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    use nxrt_optimizer::rank_histogram::OP;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(RUNTIME_DOMAIN, 1);
    let counts = graph.create_value(DataType::Int64, static_shape([2, 5]));
    let ranks = graph.create_value(DataType::Int64, static_shape([2, 5]));
    let output = graph.create_value(DataType::Int64, static_shape([2, 5]));
    graph.add_input(counts);
    graph.add_input(ranks);
    graph.add_output(output);
    let mut node = Node::new(NodeId(0), OP, vec![Some(counts), Some(ranks)], vec![output]);
    node.set_domain(RUNTIME_DOMAIN);
    node.version = Some(1);
    graph.insert_node(node);
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let counts = [-2_i64, -1, -1, 4, 1 << 35, 9, 3, 7, 3, 0];
    let ranks = [i64::MIN, -1, 0, 5, i64::MAX, i64::MIN, 3, 6, 7, i64::MAX];
    let mut count_buffer = device.allocate(80, true)?;
    let mut rank_buffer = device.allocate(80, true)?;
    let mut result = device.allocate(80, true)?;
    for (buffer, values) in [(&mut count_buffer, counts), (&mut rank_buffer, ranks)] {
        for (bytes, value) in buffer.host_bytes()?.chunks_exact_mut(8).zip(values) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
    }
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[count_buffer.span(0..80)?, rank_buffer.span(0..80)?],
        outputs: &[result.span(0..80)?],
    }])?;
    for (i, (rank, bytes)) in ranks
        .into_iter()
        .zip(result.host_bytes()?.chunks_exact(8))
        .enumerate()
    {
        let row = i / 5;
        let expected = counts[row * 5..(row + 1) * 5]
            .iter()
            .filter(|&&count| count <= rank)
            .count();
        assert_eq!(
            i64::from_le_bytes(bytes.try_into().unwrap()),
            expected as i64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_boolean_attention() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};
    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let q = value(&mut graph, 0, [1, 1, 2, 4]);
    let k = value(&mut graph, 1, [1, 1, 2, 4]);
    let v = value(&mut graph, 2, [1, 1, 2, 4]);
    let visibility = value(&mut graph, 3, [1, 1, 2, 2]);
    let zero = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 2, 2]));
    let output = value(&mut graph, 5, [1, 1, 2, 4]);
    for id in [q, k, v, visibility, zero] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(visibility), Some(zero)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![1.; 8],
        vec![0.; 8],
        vec![2., 3., 5., 7., 11., 13., 17., 19.],
        vec![0., 1., 0., 0.],
        vec![0.],
        vec![0.; 8],
    ];
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(values[5], [11., 13., 17., 19., 0., 0., 0., 0.]);
    values[1][0] = f32::NAN;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(values[5], [11., 13., 17., 19., 0., 0., 0., 0.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_single_query_attention_reuses_reads_without_touching_masked_keys() -> anyhow::Result<()>
{
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let q = value(&mut graph, 0, [1, 1, 1, 4]);
    let k = value(&mut graph, 1, [1, 1, 8, 4]);
    let v = value(&mut graph, 2, [1, 1, 8, 4]);
    let visibility = value(&mut graph, 3, [1, 1, 1, 8]);
    let zero = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, 8]));
    let output = value(&mut graph, 5, [1, 1, 1, 4]);
    for id in [q, k, v, visibility, zero] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(visibility), Some(zero)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut buffers = vec![
        vec![1., 0., 0., 0.],
        vec![f32::NAN; 32],
        vec![0.; 32],
        vec![0.; 8],
        vec![0.],
        vec![0.; 4],
    ];
    buffers[1][4..8].copy_from_slice(&[1., 0., 0., 0.]);
    buffers[1][24..28].copy_from_slice(&[-1., 0., 0., 0.]);
    buffers[2][4..8].fill(2.);
    buffers[2][24..28].fill(6.);
    buffers[3][1] = 1.;
    buffers[3][6] = 1.;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    let expected = (2.0 * 1.0_f32.exp() + 6.0) / (1.0_f32.exp() + 1.0);
    assert!(buffers[5].iter().all(|x| (x - expected).abs() < 2e-6));
    buffers[3][6] = 0.;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(buffers[5], [2.; 4]);
    buffers[3][1] = 0.;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(buffers[5], [0.; 4]);
    buffers[3][1] = 1.;
    buffers[3][6] = 1.;
    buffers[1][4] = f32::INFINITY;
    buffers[1][24] = f32::INFINITY;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(buffers[5], [4.; 4]);
    buffers[1][4] = f32::NAN;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert!(buffers[5].iter().all(|x| x.is_nan()));
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_shared_attention_mask_bounds_handle_holes_and_empty_rows() -> anyhow::Result<()> {
    // Smallest block-aligned split-K cache. Even with the last key
    // visible, ceil-dividing 65 blocks leaves trailing splits empty.
    check_shared_attention_mask_bound(260)?;
    check_shared_attention_mask_bound(1024)?;
    check_shared_attention_mask_bound(1025)?;
    check_shared_attention_mask_bound(4096)
}

fn check_shared_attention_mask_bound(keys: i32) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let q = value(&mut graph, 0, [1, 1, 1, 4]);
    let k = value(&mut graph, 1, [1, 1, keys, 4]);
    let v = value(&mut graph, 2, [1, 1, keys, 4]);
    let visibility = value(&mut graph, 3, [1, 1, 1, keys]);
    let zero = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, keys as usize]));
    for id in [q, k, v, visibility, zero] {
        graph.add_input(id);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(visibility), Some(zero)],
        vec![mask],
    ));
    for layer in 0..2 {
        let output = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(layer + 1),
            "Attention",
            vec![Some(q), Some(k), Some(v), Some(mask)],
            vec![output],
        ));
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![1.; 4],
        vec![0.; keys as usize * 4],
        vec![0.; keys as usize * 4],
        vec![0.; keys as usize],
        vec![0.],
        vec![0.; 4],
        vec![0.; 4],
    ];
    values[2][..4].fill(2.);
    values[2][32..36].fill(6.);
    values[1][(keys as usize - 1) * 4] = f32::NAN;
    values[3][0] = 1.;
    values[3][8] = 1.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [4.; 4]);
    assert_eq!(values[6], [4.; 4]);
    values[3][8] = 0.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [2.; 4]);
    assert_eq!(values[6], [2.; 4]);
    values[3][0] = 0.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [0.; 4]);
    assert_eq!(values[6], [0.; 4]);
    values[1][0] = f32::NAN;
    values[3][0] = 1.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert!(values[5].iter().chain(&values[6]).all(|x| x.is_nan()));
    let last = keys as usize - 1;
    values[3][0] = 0.;
    values[3][last] = 1.;
    values[1][last * 4] = 0.;
    values[2][last * 4..last * 4 + 4].fill(9.);
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [9.; 4]);
    assert_eq!(values[6], [9.; 4]);
    if keys % 4 == 0 {
        // Split-K visits both ends of the cache. Positive infinity ties
        // share mass across splits, while negative infinity has no mass.
        values[3][0] = 1.;
        values[1][0] = f32::INFINITY;
        values[1][last * 4] = f32::INFINITY;
        host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
        assert_eq!(values[5], [5.5; 4]);
        assert_eq!(values[6], [5.5; 4]);
        values[1][0] = f32::NEG_INFINITY;
        values[1][last * 4] = f32::NEG_INFINITY;
        host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
        assert_eq!(values[5], [0.; 4]);
        assert_eq!(values[6], [0.; 4]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_clip_upper_bound_only() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};
    let device = metal_device()?;
    let mut graph = ir();
    let data = graph.create_value(DataType::Float32, static_shape([4]));
    let upper = graph.create_value(DataType::Float32, static_shape([]));
    let output = graph.create_value(DataType::Float32, static_shape([4]));
    graph.add_input(data);
    graph.add_input(upper);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Clip",
        vec![Some(data), None, Some(upper)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![f32::NEG_INFINITY, -1., f32::NAN, 8.],
        vec![2.],
        vec![0.; 4],
    ];
    host_run(&executable, &mut values, &[0, 1], &[2])?;
    assert_eq!(&values[2][..2], [f32::NEG_INFINITY, -1.]);
    assert!(values[2][2].is_nan());
    assert_eq!(values[2][3], 2.);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_packed_expert_routes() -> anyhow::Result<()> {
    for (tokens, local_topk) in [(1, false), (2, false), (2, true)] {
        for swiglu in [false, true] {
            let graph = packed_expert_routes_graph(tokens, swiglu, local_topk);
            check_whole_graph_packed_expert_routes(&graph, tokens, swiglu, local_topk)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_retained_packed_expert_routes() -> anyhow::Result<()> {
    let mut graph = packed_expert_routes_graph(2, false, false);
    retain_expert_dequantize(&mut graph)?;
    check_whole_graph_packed_expert_routes(&graph, 2, false, false)
}

#[test]
fn whole_graph_packed_grouped_projection_admission() -> anyhow::Result<()> {
    use crate::drift::graph::{admits_source, diagnose_source_rejection};
    use nxrt_ir::{Node, NodeId};

    let canonical = packed_expert_routes_graph(2, false, false);
    let decoded = canonical.node(NodeId(0)).outputs()[0].unwrap();
    let mut retained = canonical.clone();
    retain_expert_dequantize(&mut retained)?;

    let mut unverified = retained.clone();
    let key = nxrt_ir::ModelFunctionKey::from_node(unverified.node(NodeId(0)));
    unverified
        .model_functions
        .get_mut(&key)
        .unwrap()
        .declaration
        .node[0]
        .op_type = "Identity".into();
    assert!(!admits_source(&unverified));
    assert!(diagnose_source_rejection(&unverified).contains("unspecialized model_functions"));

    for mut graph in [canonical, retained] {
        assert!(
            admits_source(&graph),
            "{}",
            diagnose_source_rejection(&graph)
        );

        let mut exposed = graph.clone();
        exposed.add_output(decoded);
        assert!(!admits_source(&exposed));
        assert!(diagnose_source_rejection(&exposed).contains("GroupedMatMul"));

        let outside = graph.create_value(
            graph.value(decoded).dtype(),
            graph.value(decoded).shape().to_vec(),
        );
        graph.insert_node(Node::new(
            NodeId(2),
            "Neg",
            vec![Some(decoded)],
            vec![outside],
        ));
        graph.add_output(outside);
        assert!(!admits_source(&graph));
        assert!(diagnose_source_rejection(&graph).contains("GroupedMatMul"));
    }
    Ok(())
}

#[test]
fn whole_graph_retained_grouped_requires_transferable_host_buffers() -> anyhow::Result<()> {
    use crate::drift::graph::{admits_source_on_backend, whole_graph_capable};
    use mldrift_sys::v5::{NXRT_DRIFT_FFI_HOST_VISIBLE, NXRT_DRIFT_FFI_THREAD_TRANSFER};

    let canonical = packed_expert_routes_graph(2, false, false);
    let mut retained = canonical.clone();
    retain_expert_dequantize(&mut retained)?;

    for (capabilities, expected) in [
        (NXRT_DRIFT_FFI_HOST_VISIBLE, false),
        (NXRT_DRIFT_FFI_THREAD_TRANSFER, false),
        (
            NXRT_DRIFT_FFI_HOST_VISIBLE | NXRT_DRIFT_FFI_THREAD_TRANSFER,
            true,
        ),
    ] {
        assert_eq!(
            admits_source_on_backend(&retained, || whole_graph_capable(u64::from(capabilities))),
            expected,
            "retained projection with capabilities {capabilities:#x}"
        );
    }
    assert!(admits_source_on_backend(&canonical, || {
        panic!("canonical source admission must not probe the backend")
    }));
    Ok(())
}

#[test]
fn whole_graph_retained_grouped_requires_bindable_bank() -> anyhow::Result<()> {
    use crate::{drift::graph::admits_source, packed_grouped};
    use nxrt_ir::{
        NodeId,
        dequantize_packed::Format,
        graph_rewrite::{OptimizationPass, PassContext},
        quantized_grouped::PACKED_OP,
    };
    use nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion;

    let cases = [(2, true), (3, false)];
    // Even expert counts immediately below and above the signed byte limit.
    #[cfg(target_pointer_width = "64")]
    let cases = cases
        .into_iter()
        .chain([(119_304_646, true), (119_304_648, false)]);
    for (groups, bindable) in cases {
        let mut canonical = packed_grouped_graph(2, false, false, Format::Q4_0, [groups, 1, 32]);
        let mut retained = canonical.clone();
        retain_expert_dequantize(&mut retained)?;
        assert_eq!(
            admits_source(&retained),
            bindable,
            "retained Q4_0: {groups} experts"
        );
        QuantizedGroupedFusion::selecting(packed_grouped::accepts)
            .run(&mut canonical, &PassContext::new())?;
        assert_eq!(
            canonical.node(NodeId(1)).op_type,
            PACKED_OP,
            "standalone Q4_0: {groups} experts"
        );
    }
    Ok(())
}

#[test]
fn whole_graph_retained_grouped_does_not_claim_consumers() -> anyhow::Result<()> {
    use crate::drift::graph::admits_source;
    use nxrt_ir::{DataType, Dim, Node, NodeId, static_shape};

    let mut retained = packed_expert_routes_graph(2, false, false);
    retain_expert_dequantize(&mut retained)?;
    let projection = retained.outputs()[0];
    let consumer = retained.create_value(DataType::Float32, static_shape([2, 2, 2]));
    retained.insert_node(Node::new(
        NodeId(2),
        "Neg",
        vec![Some(projection)],
        vec![consumer],
    ));
    retained.set_outputs(vec![consumer]);
    assert!(
        !admits_source(&retained),
        "a supported consumer is still outside the retained proof"
    );

    let mut empty = packed_expert_routes_graph(2, false, false);
    retain_expert_dequantize(&mut empty)?;
    let routes = empty.inputs()[2];
    let projection = empty.outputs()[0];
    empty.value_mut(routes).set_dim(1, Dim::Static(0));
    empty.value_mut(projection).set_dim(1, Dim::Static(0));
    assert!(
        !admits_source(&empty),
        "empty routes stay on standalone dispatch"
    );
    Ok(())
}

#[test]
fn whole_graph_does_not_claim_a_dense_grouped_projection() {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([3, 2, 5]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2, 5]));
    graph.set_inputs(vec![x, w, routes]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(w), Some(routes)],
        vec![y],
    ));
    assert!(!crate::drift::graph::admits_source(&graph));
    assert!(crate::drift::graph::diagnose_source_rejection(&graph).contains("GroupedMatMul"));
}

fn packed_expert_routes_graph(tokens: usize, swiglu: bool, local_topk: bool) -> nxrt_ir::Graph {
    packed_grouped_graph(
        tokens,
        swiglu,
        local_topk,
        nxrt_ir::dequantize_packed::Format::Q4K,
        [2, 2, 256],
    )
}

fn packed_grouped_graph(
    tokens: usize,
    swiglu: bool,
    local_topk: bool,
    format: nxrt_ir::dequantize_packed::Format,
    [groups, columns, depth]: [usize; 3],
) -> nxrt_ir::Graph {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let selections = 4 / tokens;
    let (block, bytes) = format.block();
    let packed_shape = [groups * columns * (depth / block) * bytes];
    let bank_shape = [groups, columns, depth];
    let output_shape = [tokens, selections, columns];
    let x = graph.create_value(DataType::Float32, static_shape([tokens, depth]));
    let bank = graph.create_value(DataType::Uint8, static_shape(packed_shape));
    let routes = graph.create_value(DataType::Int64, static_shape([tokens, selections]));
    let decoded = graph.create_value(DataType::Float32, static_shape(bank_shape));
    let output = graph.create_value(DataType::Float32, static_shape(output_shape));
    for id in [x, bank] {
        graph.add_input(id);
    }
    let route_input = if local_topk {
        assert_eq!((tokens, selections), (2, 2));
        let scores = graph.create_value(DataType::Float32, static_shape([tokens, groups]));
        let selected = graph.create_value(DataType::Float32, static_shape([tokens, selections]));
        let k = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            k,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (selections as i64).to_le_bytes().to_vec(),
                )
                .into(),
            ),
        );
        graph.insert_node(Node::new(
            NodeId(6),
            "TopK",
            vec![Some(scores), Some(k)],
            vec![selected, routes],
        ));
        scores
    } else {
        routes
    };
    graph.add_input(route_input);
    graph.add_output(output);
    let gate = if swiglu {
        graph.create_value(DataType::Float32, static_shape(output_shape))
    } else {
        output
    };
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(bank)],
        vec![decoded],
    );
    decode
        .attributes
        .insert("format".into(), Attribute::String(format.name().into()));
    decode.attributes.insert(
        "shape".into(),
        Attribute::Ints(bank_shape.map(|dim| dim as i64).to_vec()),
    );
    graph.insert_node(decode.clone());
    let mut project = Node::new(
        NodeId(1),
        "GroupedMatMul",
        vec![Some(x), Some(decoded), Some(routes)],
        vec![gate],
    );
    project
        .attributes
        .insert("transB".into(), Attribute::Int(1));
    graph.insert_node(project.clone());
    if swiglu {
        let up_bank = graph.create_value(DataType::Uint8, static_shape(packed_shape));
        let up_decoded = graph.create_value(DataType::Float32, static_shape(bank_shape));
        let up = graph.create_value(DataType::Float32, static_shape(output_shape));
        let activated = graph.create_value(DataType::Float32, static_shape(output_shape));
        graph.add_input(up_bank);
        decode.set_id(NodeId(2));
        decode.set_inputs(vec![Some(up_bank)]);
        decode.set_outputs(vec![Some(up_decoded)]);
        graph.insert_node(decode);
        project.set_id(NodeId(3));
        project.set_inputs(vec![Some(x), Some(up_decoded), Some(routes)]);
        project.set_outputs(vec![Some(up)]);
        graph.insert_node(project);
        graph.insert_node(Node::new(
            NodeId(4),
            "Swish",
            vec![Some(gate)],
            vec![activated],
        ));
        graph.insert_node(Node::new(
            NodeId(5),
            "Mul",
            vec![Some(activated), Some(up)],
            vec![output],
        ));
    }
    graph
}

fn retain_expert_dequantize(graph: &mut nxrt_ir::Graph) -> anyhow::Result<()> {
    use anyhow::Context;
    use nxrt_ir::{NodeId, dequantize_packed::Metadata, gguf_functions::PackedDequantize};

    let mut call = graph.node(NodeId(0)).clone();
    let metadata = Metadata::from_node(&call).map_err(anyhow::Error::msg)?;
    let declaration = PackedDequantize {
        format: metadata.format(),
        shape: call.attr("shape").unwrap().as_ints().unwrap().to_vec(),
        output_dtype: metadata.dtype(),
    }
    .function()
    .context("build the canonical retained expert dequantization")?;
    let function = nxrt_loader::build_model_function(&declaration, None, Default::default())?;
    call.set_domain(&declaration.domain);
    call.op_type = declaration.name;
    call.overload = declaration.overload;
    call.attributes.clear();
    graph.set_opset_import(call.domain(), 1);
    graph.replace_node(call.id(), call);
    graph.model_functions.insert(function.key(), function);
    graph.refresh_model_function_specializations();
    assert!(
        graph
            .node(NodeId(0))
            .verified_function_specialization()
            .is_some()
    );
    Ok(())
}

fn check_whole_graph_packed_expert_routes(
    graph: &nxrt_ir::Graph,
    tokens: usize,
    swiglu: bool,
    local_topk: bool,
) -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), graph)?;

    assert!(
        crate::drift::graph::admits_source(graph),
        "{}",
        crate::drift::graph::diagnose_source_rejection(graph)
    );
    let selections = 4 / tokens;
    let mut packed = [0u8; 576];
    for (block, first_code) in packed.chunks_exact_mut(144).zip([2, 3, 5, 7]) {
        block[..2].copy_from_slice(&[0, 0x3c]); // FP16 delta = 1.
        block[2..4].copy_from_slice(&[0, 0x3c]); // FP16 minimum = 1.
        block[4] = 1; // First sub-block scale.
        block[12] = 0x13; // Sub-block four has scale 3 and offset 1.
        block[16] = first_code;
        block[80] = first_code;
    }
    let mut up_weights = packed;
    for block in up_weights.chunks_exact_mut(144) {
        block[16] = 1;
        block[80] = 1;
    }
    let mut activation = [0_f32; 512];
    activation[0] = 1.0;
    activation[128] = 1.0;
    activation[256] = 2.0;
    activation[384] = 2.0;
    let activation_shape = [tokens, 256];
    let route_shape = [tokens, selections];
    let route_strides = [selections as i64, 1];
    let scores = [0_f32, 1., 1., 0.];
    let run = |indices: &[i64; 4], result: &mut [f32; 8]| {
        let cpu = DeviceId::cpu();
        let mut inputs = vec![
            TensorView::new(
                DevicePtr(activation.as_ptr().cast()),
                DataType::Float32,
                &activation_shape,
                &[256, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(packed.as_ptr().cast()),
                DataType::Uint8,
                &[576],
                &[1],
                cpu,
            ),
            TensorView::new(
                if local_topk {
                    DevicePtr(scores.as_ptr().cast())
                } else {
                    DevicePtr(indices.as_ptr().cast())
                },
                if local_topk {
                    DataType::Float32
                } else {
                    DataType::Int64
                },
                &route_shape,
                &route_strides,
                cpu,
            ),
        ];
        if swiglu {
            inputs.push(TensorView::new(
                DevicePtr(up_weights.as_ptr().cast()),
                DataType::Uint8,
                &[576],
                &[1],
                cpu,
            ));
        }
        kernel.execute(
            &inputs,
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &[tokens, selections, 2],
                &[(selections * 2) as i64, 2, 1],
                cpu,
            )],
        )
    };
    let mut result = [0_f32; 8];
    if !local_topk {
        for invalid in [2, -1, 1_i64 << 32] {
            let error = run(&[1, 0, 0, invalid], &mut result).unwrap_err();
            assert!(error.to_string().contains("packed expert bank"), "{error}");
            assert_eq!(result, [0.; 8]);
        }
    }
    run(&[1, 0, 0, 1], &mut result)?;
    for (i, (actual, gate)) in result
        .into_iter()
        .zip([5_f32, 7., 2., 3., 2., 3., 5., 7.])
        .enumerate()
    {
        let input = (1 + i / (2 * selections)) as f32;
        let gate = (4. * gate - 1.) * input;
        let expected = if swiglu {
            gate / (1. + (-gate).exp()) * (3. * input)
        } else {
            gate
        };
        assert!(
            (actual - expected).abs() < 2e-5,
            "SwiGLU={swiglu}, lane {i}: {actual} != {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_packed_row_gather() -> anyhow::Result<()> {
    use std::sync::Arc;

    use crate::drift::row_host::{RowHost, test_storage::GovernedHost};
    use nxrt_ep_api::{
        DevicePtr, DevicePtrMut, ExecutionProvider, GraphKernelScope, Kernel, TensorMut,
        TensorView,
        resources::{
            ExecutionResources, KernelExecutionContext, NativeResourceLease, ResourceBinding,
            ResourceClass, ResourceGrant, ResourceScope,
        },
    };
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Dim, Node, NodeId, RUNTIME_DOMAIN, TensorData, WeightRef,
        static_shape,
    };
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    graph.set_opset_import(RUNTIME_DOMAIN, 1);
    let bank = graph.create_value(DataType::Uint8, static_shape([288]));
    let indices = graph.create_value(DataType::Int64, static_shape([2]));
    let rows = graph.create_value(DataType::Float32, static_shape([2, 32]));
    let repeated = graph.create_value(DataType::Float32, static_shape([4, 32]));
    let output = graph.create_value(DataType::Float32, static_shape([4, 32]));
    let repeats = graph.create_value(DataType::Int64, static_shape([2]));
    graph.set_initializer(
        repeats,
        nxrt_ir::WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [2_i64, 1].into_iter().flat_map(i64::to_le_bytes).collect(),
        ))),
    );
    graph.add_input(bank);
    graph.add_input(indices);
    graph.add_output(output);
    let mut gather = Node::new(
        NodeId(0),
        "DequantizePackedGather",
        vec![Some(bank), Some(indices)],
        vec![rows],
    );
    gather.set_domain(RUNTIME_DOMAIN);
    gather.version = Some(1);
    gather.attributes.insert(
        "format".into(),
        Attribute::String(nxrt_ir::dequantize_packed::Format::Q4_0.name().into()),
    );
    gather
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![16, 32]));
    let gather = graph.insert_node(gather);
    graph.insert_node(Node::new(
        NodeId(2),
        "Tile",
        vec![Some(rows), Some(repeats)],
        vec![repeated],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(repeated)],
        vec![output],
    ));
    let prepare = |graph: &nxrt_ir::Graph, compiler| {
        crate::drift::graph::prepare_partition(backend.primitive_api.clone(), graph, 144, compiler)
    };
    let direct = prepare(&graph, None)?;

    let mut packed = [0u8; 288];
    for (row, code) in packed
        .chunks_exact_mut(18)
        .zip([0x99; 15].into_iter().chain([0xBB]))
    {
        row[..2].copy_from_slice(&[0, 0x3c]); // FP16 scale = 1.
        row[2..].fill(code);
    }
    let cpu = DeviceId::cpu();
    let run = |kernel: &dyn Kernel,
               routes: Option<&[i64; 2]>,
               result: &mut [f32; 128],
               resources: Option<&ExecutionResources>| {
        let mut inputs = vec![TensorView::new(
            DevicePtr(packed.as_ptr().cast()),
            DataType::Uint8,
            &[288],
            &[1],
            cpu,
        )];
        if let Some(routes) = routes {
            inputs.push(TensorView::new(
                DevicePtr(routes.as_ptr().cast()),
                DataType::Int64,
                &[2],
                &[1],
                cpu,
            ));
        }
        kernel.execute_in_context(
            &inputs,
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &[4, 32],
                &[32, 1],
                cpu,
            )],
            KernelExecutionContext::new(None, resources),
        )
    };
    let check = |kernel: &dyn Kernel, offset: i64, resources: Option<&ExecutionResources>| {
        let mut result = [f32::NAN; 128];
        for invalid in [-17, 16, 1_i64 << 32] {
            let error = run(
                kernel,
                Some(&[-offset, invalid - offset]),
                &mut result,
                resources,
            )
            .unwrap_err();
            // Only compact host selection reports the actual offending index.
            assert!(
                error
                    .to_string()
                    .contains(&format!("index {invalid} is outside the packed row table")),
                "{error}"
            );
            assert!(result.iter().all(|lane| lane.is_nan()));
        }
        for (routes, [first, second]) in [([-1, 0], [-3., -1.]), ([0, -1], [-1., -3.])] {
            run(
                kernel,
                Some(&routes.map(|index| index - offset)),
                &mut result,
                resources,
            )?;
            assert_eq!(&result[..32], &[first; 32]);
            assert_eq!(&result[32..64], &[second; 32]);
            assert_eq!(&result[..64], &result[64..]);
        }
        Ok::<_, nxrt_ep_api::EpError>(())
    };
    check(direct.as_ref(), 0, None)?;
    let mut derived = graph.clone();
    let offset = derived.create_value(DataType::Int64, static_shape([]));
    derived.set_initializer(
        offset,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 1_i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let computed = derived.create_value(DataType::Int64, static_shape([2]));
    derived.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(indices), Some(offset)],
        vec![computed],
    ));
    let changed = derived
        .node(gather)
        .clone()
        .with_inputs(vec![Some(bank), Some(computed)]);
    derived.replace_node(gather, changed);
    let manager = ProcessMemoryManager::new()?;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let host = Arc::new(RowHost::new(Arc::new(GovernedHost::new(&manager, books)?)));
    let domain = host.resource_domain().expect("governed host");
    struct ReadOnlyRowScope {
        marker: Box<u8>,
        grant: ResourceGrant,
    }
    // SAFETY: this test binding only reads its immutable marker, whose
    // allocation is owned by the lease and drops before its exact grant.
    unsafe impl NativeResourceLease for ReadOnlyRowScope {
        fn binding(&self) -> ResourceBinding {
            ResourceBinding([89; 16])
        }
        fn target_device(&self) -> DeviceId {
            DeviceId::cpu()
        }
        fn funding(&self) -> &ResourceGrant {
            &self.grant
        }
        fn native_handle(&self) -> std::ptr::NonNull<std::ffi::c_void> {
            std::ptr::NonNull::from(self.marker.as_ref()).cast()
        }
    }
    let scope = ResourceScope::new(Box::new(ReadOnlyRowScope {
        marker: Box::new(19),
        grant: domain
            .funding(DeviceKey::HOST)?
            .reserve(ResourceClass::StepWorkspace, 1)?,
    }))?;
    let binding = scope.slot();
    let identity = scope.identity();
    let resources = Arc::new(ExecutionResources::new(domain.clone(), vec![scope])?);
    let make_compiler = || crate::drift::RowIndexCompiler {
        compiler: Arc::new(nxrt_executor::NativeGraphCompiler::default()),
        host: host.clone(),
        execution_resources: Some(resources.clone()),
        scope: GraphKernelScope::Unscoped,
    };
    let concrete = prepare(&derived, Some(make_compiler()))?;
    let another_envelope = resources
        .with_initializer_sources(nxrt_loader::WeightStore::new().retained_external_mappings())?;
    assert_eq!(another_envelope.require(binding)?.identity(), identity);
    let mut untouched = [f32::NAN; 128];
    let error = run(
        concrete.as_ref(),
        Some(&[-2, -1]),
        &mut untouched,
        Some(&another_envelope),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("resource envelope differs"),
        "{error}"
    );
    assert!(untouched.iter().all(|value| value.is_nan()));
    check(concrete.as_ref(), 1, Some(&resources))?;
    let route_count = derived.intern_symbol("route_count");
    derived
        .value_mut(indices)
        .set_shape(vec![Dim::Symbolic(route_count)]);
    let symbolic = prepare(&derived, Some(make_compiler()))?;
    check(symbolic.as_ref(), 1, Some(&resources))?;
    assert_eq!(resources.require(binding)?.identity(), identity);
    assert_eq!(manager.snapshot()?.external_capacities.len(), 1);
    drop(symbolic);
    drop(concrete);
    assert!(manager.snapshot()?.allocations.is_empty());

    graph.remove_input(1);
    for (constant, window) in [([-1_i64, 14], Some((144..288, 8))), ([-1, 0], None)] {
        graph.set_initializer(
            indices,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![2],
                    constant.into_iter().flat_map(i64::to_le_bytes).collect(),
                )
                .into(),
            ),
        );
        assert_eq!(
            crate::drift::graph::static_packed_gather_window(&graph, bank, 144),
            window
        );
        let kernel = prepare(&graph, None)?;
        let mut result = [f32::NAN; 128];
        run(kernel.as_ref(), None, &mut result, None)?;
        assert_eq!(&result[..32], &[-3.; 32]);
        assert_eq!(&result[32..64], &[-1.; 32]);
        assert_eq!(&result[..64], &result[64..]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_causal_conv_normalizes_two_parts_and_preserves_history() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Node, NodeId, ValueId};

    let device = metal_device()?;
    let mut builder = device.builder()?;
    let width = crate::causal_conv::NORMALIZATION_HEAD_WIDTH as usize;
    let channels = 4 * width + 4;
    let flat = |count| Tensor::new([1, 1, 1, count as i32], Scalar::F32);
    let x = builder.input(flat(channels)?)?;
    let weights = builder.input(Tensor::new([1, 1, channels as i32, 4], Scalar::F32)?)?;
    let past = builder.input(flat(3 * channels)?)?;
    let mut node = Node::new(
        NodeId(0),
        "CausalConvWithState",
        vec![Some(ValueId(0)), Some(ValueId(1)), None, Some(ValueId(2))],
        vec![ValueId(3), ValueId(4)],
    );
    node.attributes
        .insert("activation".into(), Attribute::String(b"silu".to_vec()));
    let spec = crate::causal_conv::Spec::parse(&node, 29)?;
    let outputs = spec.emit_graph(
        &mut builder,
        &[Some(x), Some(weights), None, Some(past)],
        &[
            vec![1, channels, 1],
            vec![channels, 1, 4],
            vec![],
            vec![1, channels, 3],
        ],
        Some([[2, width as i32], [2, width as i32], [1, 4]]),
        false,
        Some([0.25_f32.to_bits(), 0.5_f32.to_bits()]),
    )?;
    let executable = builder.compile(&outputs)?;
    let x: Vec<_> = (0..channels)
        .map(|i| (i % 19) as f32 / 16.0 - 0.5)
        .collect();
    let history: Vec<_> = (0..3 * channels)
        .map(|i| (i % 11) as f32 / 24.0 - 0.1)
        .collect();
    let mut buffers = vec![
        x,
        [0.25, -0.5, 0.75, 1.0].repeat(channels),
        history,
        vec![0.0; 2 * width],
        vec![0.0; 2 * width],
        vec![0.0; 4],
        vec![0.0; channels * 3],
    ];
    host_run(&executable, &mut buffers, &[0, 1, 2], &[3, 4, 5, 6])?;
    let convolved: Vec<_> = buffers[2]
        .chunks_exact(3)
        .zip(&buffers[0])
        .map(|(past, x)| {
            let total = 0.25 * past[0] - 0.5 * past[1] + 0.75 * past[2] + x;
            total / (1.0 + (-total).exp())
        })
        .collect();
    for (head, row) in convolved[..4 * width].chunks_exact(width).enumerate() {
        let epsilon = if head < 2 { 0.25 } else { 0.5 };
        let divisor = (row.iter().map(|x| x * x).sum::<f32>() + epsilon).sqrt();
        let offset = (head % 2) * width;
        let actual = &buffers[3 + head / 2][offset..offset + width];
        for (&value, &result) in row.iter().zip(actual) {
            assert!((value / divisor - result).abs() < 2e-6);
        }
    }
    for (&expected, &actual) in convolved[4 * width..].iter().zip(&buffers[5]) {
        assert!((expected - actual).abs() < 2e-6);
    }
    for (channel, result) in buffers[6].chunks_exact(3).enumerate() {
        let start = channel * 3;
        assert_eq!(
            result,
            [
                buffers[2][start + 1],
                buffers[2][start + 2],
                buffers[0][channel]
            ]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_causal_conv_state_stays_on_device() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    for (length, has_initial_state) in [(1, false), (1, true), (2, false), (2, true)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let next = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let weight = graph.create_value(DataType::Float32, static_shape([1, 1, 3]));
        let with_prefix = length == 1 && has_initial_state;
        let x_input = if with_prefix {
            let wide = graph.create_value(DataType::Float32, static_shape([1, 1, 3]));
            let sliced = graph.create_value(DataType::Float32, static_shape([1, 1, 1]));
            let mut inputs = vec![Some(wide)];
            for item in [0_i64, 1, -1] {
                let id = graph.create_value(DataType::Int64, static_shape([1]));
                graph.set_initializer(
                    id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![1],
                        item.to_le_bytes().to_vec(),
                    ))),
                );
                inputs.push(Some(id));
            }
            graph.insert_node(Node::new(NodeId(2), "Slice", inputs, vec![sliced]));
            let mut transpose = Node::new(NodeId(3), "Transpose", vec![Some(sliced)], vec![x]);
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
            graph.insert_node(transpose);
            wide
        } else {
            x
        };
        for id in [x_input, next, weight] {
            graph.add_input(id);
        }
        let past = has_initial_state.then(|| {
            let id = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
            graph.add_input(id);
            id
        });
        let y = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let state = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let y_next = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let state_next = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
        for (index, (chunk, prior, output, present)) in
            [(x, past, y, state), (next, Some(state), y_next, state_next)]
                .into_iter()
                .enumerate()
        {
            let mut node = Node::new(
                NodeId(index as u32),
                "CausalConvWithState",
                vec![Some(chunk), Some(weight), None, prior],
                vec![output, present],
            );
            node.attributes.insert("dilation".into(), Attribute::Int(2));
            graph.insert_node(node);
        }
        for id in [y, y_next, state_next] {
            graph.add_output(id);
        }
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut values = vec![
            if with_prefix {
                vec![1., 1000., -1000.]
            } else {
                [1., 2.][..length].to_vec()
            },
            [3., 4.][..length].to_vec(),
            vec![1., 2., 3.],
            vec![10., 20., 30., 40.],
            vec![0.; length],
            vec![0.; length],
            vec![0.; 4],
        ];
        let inputs = if has_initial_state {
            &[0, 1, 2, 3][..]
        } else {
            &[0, 1, 2][..]
        };
        host_run(&executable, &mut values, inputs, &[4, 5, 6])?;
        let (first, second, history): (&[f32], &[f32], [f32; 4]) = match (length, has_initial_state)
        {
            (1, false) => (&[3.], &[9.], [0., 0., 1., 3.]),
            (1, true) => (&[73.], &[109.], [30., 40., 1., 3.]),
            (2, false) => (&[3., 6.], &[11., 16.], [1., 2., 3., 4.]),
            (2, true) => (&[73., 106.], &[41., 56.], [1., 2., 3., 4.]),
            _ => unreachable!(),
        };
        assert_eq!(values[4], first);
        assert_eq!(values[5], second);
        assert_eq!(values[6], history);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_paired_projection_reads_flat_weight_rows() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    for rows in [1, 3] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_value(DataType::Float32, static_shape([rows, 8]));
        let wide = graph.create_value(DataType::Float32, static_shape([4, 8]));
        let gate = graph.create_value(DataType::Float32, static_shape([1, 8]));
        for input in [x, wide, gate] {
            graph.add_input(input);
        }
        let wide_out = graph.create_value(DataType::Float32, static_shape([rows, 4]));
        let gate_raw = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        let gate_out = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        for (weight, output) in [(gate, gate_raw), (wide, wide_out)] {
            let mut gemm = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(weight)], vec![output]);
            gemm.attributes.insert("transB".into(), Attribute::Int(1));
            graph.insert_node(gemm);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(gate_raw)],
            vec![gate_out],
        ));
        graph.add_output(wide_out);
        graph.add_output(gate_out);
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut weights = vec![0.0; 32];
        for row in 0..4 {
            weights[row * 8 + row * 2] = 1.0;
        }
        let mut values = vec![
            (1..=rows * 8).map(|value| value as f32).collect(),
            weights,
            vec![0.0; 8],
            vec![0.0; rows * 4],
            vec![0.0; rows],
        ];
        host_run(&executable, &mut values, &[0, 1, 2], &[3, 4])?;
        let expected: Vec<_> = (0..rows)
            .flat_map(|row| [1, 3, 5, 7].map(|value| (row * 8 + value) as f32))
            .collect();
        assert_eq!(values[3], expected);
        assert_eq!(values[4], vec![0.5; rows]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_stream_writeback_fuses_exclusive_block_add() -> anyhow::Result<()> {
    check_stream_writeback_add(Some(metal_device()?))
}

#[test]
fn stream_writeback_fuses_only_private_block_add() -> anyhow::Result<()> {
    check_stream_writeback_add(None)
}

fn check_stream_writeback_add(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{
        DataType, Node, NodeId, TensorData, WeightRef, graph_rewrite::OptimizationPass,
        static_shape,
    };
    use std::sync::Arc;

    for expose_block in [false, true] {
        let mut graph = ir();
        let original = graph.create_value(DataType::Float32, static_shape([1, 16]));
        let left = graph.create_value(DataType::Float32, static_shape([1, 4]));
        let right = graph.create_value(DataType::Float32, static_shape([1, 4]));
        let gate = graph.create_value(DataType::Float32, static_shape([1, 4]));
        for input in [original, left, right, gate] {
            graph.add_input(input);
        }
        let mut param = |values: &[i64]| {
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
        let block_axis = param(&[-2]);
        let gate_axis = param(&[-1]);
        let flatten = param(&[0, 16]);
        let block = graph.create_value(DataType::Float32, static_shape([1, 4]));
        let wide_block = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let wide_gate = graph.create_value(DataType::Float32, static_shape([1, 4, 1]));
        let product = graph.create_value(DataType::Float32, static_shape([1, 4, 4]));
        let flat = graph.create_value(DataType::Float32, static_shape([1, 16]));
        let output = graph.create_value(DataType::Float32, static_shape([1, 16]));
        for (id, op, a, b, y) in [
            (0, "Add", left, right, block),
            (1, "Unsqueeze", block, block_axis, wide_block),
            (2, "Unsqueeze", gate, gate_axis, wide_gate),
            (3, "Mul", wide_block, wide_gate, product),
            (4, "Reshape", product, flatten, flat),
            (5, "Add", original, flat, output),
        ] {
            graph.insert_node(Node::new(NodeId(id), op, vec![Some(a), Some(b)], vec![y]));
        }
        graph.add_output(output);
        if expose_block {
            graph.add_output(block);
        }
        let replacements = crate::drift::stream_writeback::Fuse.closed_replacements(&graph)?;
        assert_eq!(replacements.len(), 1);
        assert_eq!(
            replacements[0].source_nodes.contains(&NodeId(0)),
            !expose_block
        );

        let Some(device) = &device else {
            if !expose_block {
                super::assert_single_shader(&graph)?;
            }
            continue;
        };
        let executable = crate::drift::graph::compile(device, &graph)?;
        let mut values = vec![
            vec![1.0; 16],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![2.0, 1.0, 0.0, -1.0],
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.0; 16],
            vec![0.0; 4],
        ];
        let outputs = if expose_block { &[4, 5][..] } else { &[4][..] };
        host_run(&executable, &mut values, &[0, 1, 2, 3], outputs)?;
        let expected = [1.0, 4.0, 7.0, 10.0]
            .into_iter()
            .flat_map(|x| [x; 4])
            .collect::<Vec<_>>();
        assert_eq!(values[4], expected);
        if expose_block {
            assert_eq!(values[5], [3.0; 4]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_softplus() -> anyhow::Result<()> {
    use nxrt_ir::{Node, NodeId};

    let device = metal_device()?;
    let mut graph = ir();
    let x = value(&mut graph, 0, [1, 1, 1, 5]);
    let y = value(&mut graph, 1, [1, 1, 1, 5]);
    let root = value(&mut graph, 2, [1, 1, 1, 5]);
    graph.add_input(x);
    graph.add_output(y);
    graph.add_output(root);
    graph.insert_node(Node::new(NodeId(0), "Softplus", vec![Some(x)], vec![y]));
    graph.insert_node(Node::new(NodeId(1), "Sqrt", vec![Some(y)], vec![root]));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![-100., -20., 0., 20., 100.], vec![0.; 5], vec![0.; 5]];
    host_run(&executable, &mut values, &[0], &[1, 2])?;
    for (&x, &actual) in values[0].iter().zip(&values[1]) {
        let expected = x.max(0.) + (-x.abs()).exp().ln_1p();
        let tolerance = 1e-6 * expected.abs().max(1e-20);
        assert!(
            (actual - expected).abs() <= tolerance,
            "Softplus({x}): {actual} vs {expected}"
        );
    }
    for (&input, &actual) in values[1].iter().zip(&values[2]) {
        assert!((actual - input.sqrt()).abs() <= 1e-6);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_pairs_query_and_key_l2() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let q = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 128]));
    let k = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 128]));
    let v = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
    let beta = graph.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let decay = graph.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let past = graph.create_value(DataType::Float32, static_shape([1, 1, 128, 4]));
    for id in [q, k, v, beta, decay, past] {
        graph.add_input(id);
    }
    let mut normalize = |input, epsilon: f32| {
        let constant = |graph: &mut nxrt_ir::Graph, dtype, shape: Vec<usize>, bytes| {
            let id = graph.create_value(dtype, static_shape(shape.iter().copied()));
            graph.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, bytes))),
            );
            id
        };
        let axes = constant(
            &mut graph,
            DataType::Int64,
            vec![1],
            (-1_i64).to_le_bytes().to_vec(),
        );
        let epsilon = constant(
            &mut graph,
            DataType::Float32,
            vec![],
            epsilon.to_le_bytes().to_vec(),
        );
        let shape = constant(
            &mut graph,
            DataType::Int64,
            vec![3],
            [1_i64, 1, 128]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        );
        let square = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 128]));
        let sum = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 1]));
        let shifted = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 1]));
        let norm = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 1]));
        let divided = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 128]));
        let output = graph.create_value(DataType::Float32, static_shape([1, 1, 128]));
        for (op, inputs, output) in [
            ("Mul", vec![input, input], square),
            ("ReduceSum", vec![square, axes], sum),
            ("Add", vec![sum, epsilon], shifted),
            ("Sqrt", vec![shifted], norm),
            ("Div", vec![input, norm], divided),
            ("Reshape", vec![divided, shape], output),
        ] {
            graph.insert_node(Node::new(
                NodeId(0),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![output],
            ));
        }
        output
    };
    let query = normalize(q, 0.25);
    let key = normalize(k, 0.50);
    let output = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
    let present = graph.create_value(DataType::Float32, static_shape([1, 1, 128, 4]));
    let mut recurrence = Node::new(
        NodeId(0),
        "LinearAttention",
        vec![
            Some(query),
            Some(key),
            Some(v),
            Some(past),
            Some(decay),
            Some(beta),
        ],
        vec![output, present],
    );
    for head in ["q_num_heads", "kv_num_heads"] {
        recurrence.attributes.insert(head.into(), Attribute::Int(1));
    }
    recurrence
        .attributes
        .insert("scale".into(), Attribute::Float(1.0));
    recurrence.attributes.insert(
        "update_rule".into(),
        Attribute::String(b"gated_delta".to_vec()),
    );
    graph.insert_node(recurrence);
    graph.add_output(output);
    graph.add_output(present);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![0.; 128],
        vec![0.; 128],
        vec![2., 4., 6., 8.],
        vec![0.5],
        vec![0.0],
        vec![0.; 128 * 4],
        vec![0.; 4],
        vec![0.; 128 * 4],
    ];
    values[0][127] = 2.0;
    values[1][127] = -3.0;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4, 5], &[6, 7])?;
    let query = 2.0 / 4.25_f32.sqrt();
    let key = -3.0 / 9.5_f32.sqrt();
    for lane in 0..4 {
        let state = key * 0.5 * values[2][lane];
        assert!((values[6][lane] - query * state).abs() < 1e-6);
        assert!((values[7][127 * 4 + lane] - state).abs() < 1e-6);
    }
    assert!(values[7][..127 * 4].iter().all(|&x| x == 0.0));
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_linear_attention_passes_state_between_nodes() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    for (width, key_width) in [(3, 1), (4, 1), (4, 4), (36, 80), (36, 128), (36, 132)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let scalar = |graph: &mut nxrt_ir::Graph| {
            graph.create_value(DataType::Float32, static_shape([1, 1, 1]))
        };
        let vector = |graph: &mut nxrt_ir::Graph| {
            graph.create_value(DataType::Float32, static_shape([1, 1, width]))
        };
        let state = |graph: &mut nxrt_ir::Graph| {
            graph.create_value(DataType::Float32, static_shape([1, 1, key_width, width]))
        };
        let qk = graph.create_value(DataType::Float32, static_shape([1, 1, key_width]));
        let v = vector(&mut graph);
        let past = state(&mut graph);
        let decay = scalar(&mut graph);
        let beta = scalar(&mut graph);
        for id in [qk, v, past, decay, beta] {
            graph.add_input(id);
        }
        let y = vector(&mut graph);
        let middle = state(&mut graph);
        let next_y = vector(&mut graph);
        let next_state = state(&mut graph);
        for (index, (prior, output, present)) in [(past, y, middle), (middle, next_y, next_state)]
            .into_iter()
            .enumerate()
        {
            let mut node = Node::new(
                NodeId(index as u32),
                "LinearAttention",
                vec![
                    Some(qk),
                    Some(qk),
                    Some(v),
                    Some(prior),
                    Some(decay),
                    Some(beta),
                ],
                vec![output, present],
            );
            for head in ["q_num_heads", "kv_num_heads"] {
                node.attributes.insert(head.into(), Attribute::Int(1));
            }
            node.attributes
                .insert("scale".into(), Attribute::Float(1.0));
            node.attributes.insert(
                "update_rule".into(),
                Attribute::String(b"gated_delta".to_vec()),
            );
            graph.insert_node(node);
        }
        for id in [y, next_y, next_state] {
            graph.add_output(id);
        }
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut qk_values = vec![0.0; key_width];
        qk_values[key_width - 1] = 1.0;
        let mut values = vec![
            qk_values,
            (1..=width).map(|lane| 2.0 * lane as f32).collect(),
            vec![4.; width * key_width],
            vec![0.5_f32.ln()],
            vec![0.5],
            vec![0.; width],
            vec![0.; width],
            vec![0.; width * key_width],
        ];
        host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6, 7])?;
        for lane in 0..width {
            let first = 1. + values[1][lane] * 0.5;
            let second = first * 0.25 + values[1][lane] * 0.5;
            assert!((values[5][lane] - first).abs() < 1e-6);
            assert!((values[6][lane] - second).abs() < 1e-6);
            assert!((values[7][(key_width - 1) * width + lane] - second).abs() < 1e-6);
        }
        assert!(
            values[7][..(key_width - 1) * width]
                .iter()
                .all(|value| *value == 1.0)
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_unit_range_checks_extent() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    let start = graph.create_value(DataType::Int64, static_shape([]));
    let end = graph.create_value(DataType::Int64, static_shape([]));
    let delta = graph.create_value(DataType::Int64, static_shape([]));
    graph.set_initializer(
        delta,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![],
            1_i64.to_le_bytes().to_vec(),
        ))),
    );
    let output = graph.create_value(DataType::Int64, static_shape([3]));
    graph.add_input(start);
    graph.add_input(end);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Range",
        vec![Some(start), Some(end), Some(delta)],
        vec![output],
    ));
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    for lower in [-1_i64, (1_i64 << 32) - 1] {
        let mut actual = [0_i64; 3];
        let step = |end, actual: &mut [i64; 3]| {
            let scalar = |value: &i64| {
                TensorView::new(
                    DevicePtr(std::ptr::from_ref(value).cast()),
                    DataType::Int64,
                    &[],
                    &[],
                    DeviceId::cpu(),
                )
            };
            kernel.execute(
                &[scalar(&lower), scalar(&end)],
                &mut [TensorMut::new(
                    DevicePtrMut(actual.as_mut_ptr().cast()),
                    DataType::Int64,
                    &[3],
                    &[1],
                    DeviceId::cpu(),
                )],
            )
        };
        step(lower + 3, &mut actual)?;
        assert_eq!(actual, [lower, lower + 1, lower + 2]);
        assert!(step(lower + 2, &mut actual).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_xor_and_mod() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    let x = graph.create_value(DataType::Int64, static_shape([3]));
    let salt = graph.create_value(DataType::Int64, static_shape([1]));
    let divisor = graph.create_value(DataType::Int64, static_shape([1]));
    let mixed = graph.create_value(DataType::Int64, static_shape([3]));
    let output = graph.create_value(DataType::Int64, static_shape([3]));
    for id in [x, salt, divisor] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "BitwiseXor",
        vec![Some(x), Some(salt)],
        vec![mixed],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Mod",
        vec![Some(mixed), Some(divisor)],
        vec![output],
    ));
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

    let ids = [i64::MIN + 5, -65, (1_i64 << 50) + 123];
    let salt = [(1_i64 << 42) + 13];
    let divisor = [31_i64];
    let mut actual = [0_i64; 3];
    let bind = |data: &[i64], shape: &'static [usize]| {
        TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Int64,
            shape,
            &[1],
            DeviceId::cpu(),
        )
    };
    kernel.execute(
        &[bind(&ids, &[3]), bind(&salt, &[1]), bind(&divisor, &[1])],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cpu(),
        )],
    )?;
    assert_eq!(actual, ids.map(|id| (id ^ salt[0]).rem_euclid(divisor[0])));
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_cast_rounds_once() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut values = vec![
        i64::MIN,
        i64::MAX,
        i32::MIN as i64,
        i32::MAX as i64,
        -1,
        0,
        1,
    ];
    for shift in 1..40 {
        let midpoint = (0x800000_i64 << shift) + (1 << (shift - 1));
        for center in [midpoint, midpoint + (1 << shift)] {
            for nearby in [center - 1, center, center + 1] {
                values.extend([nearby, -nearby]);
            }
        }
    }
    let shape = [values.len()];
    let mut graph = ir();
    let x = graph.create_value(DataType::Int64, static_shape(shape));
    let output = graph.create_value(DataType::Float32, static_shape(shape));
    graph.add_input(x);
    graph.add_output(output);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![output]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let mut actual = vec![0_f32; values.len()];
    kernel.execute(
        &[TensorView::new(
            DevicePtr(values.as_ptr().cast()),
            DataType::Int64,
            &shape,
            &[1],
            DeviceId::cpu(),
        )],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        )],
    )?;
    for (x, y) in values.into_iter().zip(actual) {
        assert_eq!(y.to_bits(), (x as f32).to_bits(), "INT64 Cast for {x}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rotary_trigonometry() -> anyhow::Result<()> {
    use nxrt_ir::{Node, NodeId};

    let device = metal_device()?;
    let mut graph = ir();
    let data = value(&mut graph, 0, [1, 1, 1, 5]);
    graph.add_input(data);
    for (index, op) in ["Sin", "Cos"].into_iter().enumerate() {
        let output = value(&mut graph, index + 1, [1, 1, 1, 5]);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(index as u32),
            op,
            vec![Some(data)],
            vec![output],
        ));
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![0., 0.25, 1., -2., 8192.], vec![0.; 5], vec![0.; 5]];
    host_run(&executable, &mut values, &[0], &[1, 2])?;
    for (&x, (&sin, &cos)) in values[0].iter().zip(values[1].iter().zip(&values[2])) {
        assert!((sin - x.sin()).abs() < 2e-6, "sin({x}) = {sin}");
        assert!((cos - x.cos()).abs() < 2e-6, "cos({x}) = {cos}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rotary_read_preserves_partial_tail_and_row_broadcast() -> anyhow::Result<()>
{
    use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    fn scalar(graph: &mut Graph, value: i64) -> nxrt_ir::ValueId {
        let id = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                value.to_le_bytes().to_vec(),
            ))),
        );
        id
    }

    let device = metal_device()?;
    for width in [8, 12] {
        let mut graph = ir();
        let data = graph.create_value(DataType::Float32, static_shape([1, 2, 2, width]));
        let cos = graph.create_value(DataType::Float32, static_shape([1, 2, 8]));
        let sin = graph.create_value(DataType::Float32, static_shape([1, 2, 8]));
        for input in [data, cos, sin] {
            graph.add_input(input);
        }
        let axis = scalar(&mut graph, -1);
        let expand = scalar(&mut graph, 2);
        let zero = scalar(&mut graph, 0);
        let half = scalar(&mut graph, 4);
        let rotary = scalar(&mut graph, 8);
        let end = scalar(&mut graph, width as i64);
        let mut op = |name, inputs: &[nxrt_ir::ValueId], shape: &[usize]| {
            let output = graph.create_value(DataType::Float32, static_shape(shape.iter().copied()));
            let mut node = Node::new(
                NodeId(0),
                name,
                inputs.iter().copied().map(Some).collect(),
                vec![output],
            );
            if name == "Concat" {
                node.attributes.insert("axis".into(), Attribute::Int(-1));
            }
            graph.insert_node(node);
            output
        };
        let full = [1, 2, 2, 8];
        let a = op("Slice", &[data, zero, rotary, axis], &full);
        let front = op("Slice", &[a, zero, half, axis], &[1, 2, 2, 4]);
        let back = op("Slice", &[a, half, rotary, axis], &[1, 2, 2, 4]);
        let neg = op("Neg", &[back], &[1, 2, 2, 4]);
        let swap = op("Concat", &[neg, front], &full);
        let c = op("Unsqueeze", &[cos, expand], &[1, 2, 1, 8]);
        let s = op("Unsqueeze", &[sin, expand], &[1, 2, 1, 8]);
        let same = op("Mul", &[a, c], &full);
        let cross = op("Mul", &[swap, s], &full);
        let rotation = op("Add", &[same, cross], &full);
        let output = if width == 8 {
            rotation
        } else {
            let tail = op("Slice", &[data, rotary, end, axis], &[1, 2, 2, width - 8]);
            op("Concat", &[rotation, tail], &[1, 2, 2, width])
        };
        graph.add_output(output);
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut values = vec![
            (1..=4 * width).map(|v| v as f32).collect(),
            [vec![0.0; 8], vec![1.0; 8]].concat(),
            [vec![1.0; 8], vec![0.0; 8]].concat(),
            vec![0.0; 4 * width],
        ];
        host_run(&executable, &mut values, &[0, 1, 2], &[3])?;
        let mut expected = values[0].clone();
        for head in 0..2 {
            let start = head * width;
            for lane in 0..4 {
                expected[start + lane] = -values[0][start + 4 + lane];
                expected[start + 4 + lane] = values[0][start + lane];
            }
        }
        assert_eq!(values[3], expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_folds_shape_after_inference() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Dim, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let reference = graph.create_value(DataType::Float32, static_shape([2, 3]));
    let data = graph.create_value(DataType::Float32, static_shape([6]));
    let requested = graph.create_value(DataType::Int64, static_shape([2]));
    let actual = graph.create_value(DataType::Int64, static_shape([2]));
    let rows = graph.intern_symbol("reshaped_rows");
    let cols = graph.intern_symbol("reshaped_cols");
    let reshaped = graph.create_value(
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Symbolic(cols)],
    );
    let output = graph.create_value(DataType::Float32, static_shape([2, 3]));
    graph.add_input(reference);
    graph.add_input(data);
    graph.add_output(output);
    for (index, (op, ids, out)) in [
        ("Shape", vec![reference], requested),
        ("Reshape", vec![data, requested], reshaped),
        ("Shape", vec![reshaped], actual),
        ("ConstantOfShape", vec![actual], output),
    ]
    .into_iter()
    .enumerate()
    {
        graph.insert_node(Node::new(
            NodeId(index as u32),
            op,
            ids.into_iter().map(Some).collect(),
            vec![out],
        ));
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![-1.; 6]];
    host_run(&executable, &mut values, &[], &[0])?;
    assert_eq!(values[0], [0.; 6]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_half_cast_and_normalized_sign() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for (dtype, half, rounded_negative_floor) in [
        (
            DataType::BFloat16,
            [0xc080_u16, 0xbe80, 0x3f80, 0x4080],
            0xbf00,
        ),
        (
            DataType::Float16,
            [0xc400_u16, 0xb400, 0x3c00, 0x4400],
            0xb800,
        ),
    ] {
        let mut graph = ir();
        let input = graph.create_value(dtype, static_shape([4]));
        let floor = graph.create_value(DataType::Float32, static_shape([1]));
        let x = graph.create_value(DataType::Float32, static_shape([4]));
        let mag = graph.create_value(DataType::Float32, static_shape([4]));
        let clamped = graph.create_value(DataType::Float32, static_shape([4]));
        let sign = graph.create_value(DataType::Float32, static_shape([4]));
        let output = graph.create_value(DataType::Float32, static_shape([4]));
        let narrowed = graph.create_value(dtype, static_shape([4]));
        graph.add_input(input);
        graph.add_input(floor);
        graph.add_output(output);
        graph.add_output(narrowed);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![x]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        for (i, (op, inputs, out)) in [
            ("Abs", vec![x], mag),
            ("Max", vec![mag, floor], clamped),
            ("Sign", vec![x], sign),
            ("Mul", vec![clamped, sign], output),
        ]
        .into_iter()
        .enumerate()
        {
            graph.insert_node(Node::new(
                NodeId(i as u32 + 1),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![out],
            ));
        }
        let mut narrow = Node::new(NodeId(5), "Cast", vec![Some(output)], vec![narrowed]);
        narrow
            .attributes
            .insert("to".into(), Attribute::Int(dtype as i64));
        graph.insert_node(narrow);
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        let floor = [0.500_122_1_f32];
        let mut actual = [0_f32; 4];
        let mut narrowed = [0_u16; 4];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(half.as_ptr().cast()),
                    dtype,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(floor.as_ptr().cast()),
                    DataType::Float32,
                    &[1],
                    &[1],
                    DeviceId::cpu(),
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(actual.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
                TensorMut::new(
                    DevicePtrMut(narrowed.as_mut_ptr().cast()),
                    dtype,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
            ],
        )?;
        assert_eq!(actual, [-4., -floor[0], 1., 4.]);
        assert_eq!(
            narrowed,
            [half[0], rounded_negative_floor, half[2], half[3]]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_layout_reuse_preserves_real_transposes() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let input = builder.input(Tensor::new([1, 2, 1, 3], Scalar::F32)?)?;
    let moved_singleton = builder.transpose(&input, [0, 2, 1, 3])?;
    let flat = builder.reshape(&moved_singleton, [1, 1, 1, 6])?;
    let original = builder.reshape(&flat, input.shape())?;
    let unchanged = builder.slice(&original, [0; 4], input.shape(), [1; 4])?;
    let unchanged = builder.concat(&[unchanged], 3)?;
    let transposed = builder.transpose(&original, [0, 3, 2, 1])?;
    let executable = builder.compile(&[unchanged, transposed])?;
    let mut data = vec![vec![1., 2., 3., 4., 5., 6.], vec![0.; 6], vec![0.; 6]];
    host_run(&executable, &mut data, &[0], &[1, 2])?;
    assert_eq!(data[1], data[0]);
    assert_eq!(data[2], [1., 4., 2., 5., 3., 6.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_paired_projection_preserves_small_accumulated_terms() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let depth = 2048;
    let columns = 4;
    let mut graph = ir();
    let x = graph.create_value(DataType::Float32, static_shape([1, depth]));
    let w = graph.create_value(DataType::Float32, static_shape([columns, depth]));
    let wt = graph.create_value(DataType::Float32, static_shape([depth, columns]));
    let y = graph.create_value(DataType::Float32, static_shape([1, columns]));
    let gate = graph.create_value(DataType::Float32, static_shape([1, depth]));
    let gate_t = graph.create_value(DataType::Float32, static_shape([depth, 1]));
    let gate_logit = graph.create_value(DataType::Float32, static_shape([1, 1]));
    let gate_out = graph.create_value(DataType::Float32, static_shape([1, 1]));
    for input in [x, w, gate] {
        graph.add_input(input);
    }
    for output in [y, gate_out] {
        graph.add_output(output);
    }
    for (i, (op, inputs, output)) in [
        ("Transpose", vec![Some(w)], wt),
        ("MatMul", vec![Some(x), Some(wt)], y),
        ("Transpose", vec![Some(gate)], gate_t),
        ("MatMul", vec![Some(x), Some(gate_t)], gate_logit),
        ("Sigmoid", vec![Some(gate_logit)], gate_out),
    ]
    .into_iter()
    .enumerate()
    {
        graph.insert_node(Node::new(NodeId(i as u32), op, inputs, vec![output]));
    }

    // Each nonzero small slice contributes half an ulp at 1.0. Adding
    // these slices serially after the leading 1.0 rounds each one away.
    let small = 2_f32.powi(-26);
    let mut weights: Vec<_> = (0..depth)
        .map(|i| if i / 4 % 8 == 0 { 0.0 } else { small })
        .collect();
    weights[0] = 1.0;
    let expected = weights.iter().map(|&weight| f64::from(weight)).sum::<f64>() as f32;

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let activation = shared(&device, &vec![1.0; depth])?;
    let wide = shared(&device, &weights.repeat(columns))?;
    let scalar = shared(&device, &vec![0.0; depth])?;
    let mut output = device.allocate(columns * 4, true)?;
    let mut emitted_gate = device.allocate(4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            activation.span(0..depth * 4)?,
            wide.span(0..columns * depth * 4)?,
            scalar.span(0..depth * 4)?,
        ],
        outputs: &[output.span(0..columns * 4)?, emitted_gate.span(0..4)?],
    }])?;
    assert_eq!(
        max_abs_difference(output.host_bytes()?, &[expected; 4]),
        0.0
    );
    assert_eq!(emitted_gate.host_bytes()?, 0.5_f32.to_ne_bytes());
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_q8_short_and_multirow_projection() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    for (rows, depth) in [(1, 64), (3, 64), (3, 512), (17, 64)] {
        let columns = 6;
        let mut packed = vec![0_u8; columns * (depth / 32) * 34];
        for (i, block) in packed.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((i + 2 * j) % 17) as u8;
            }
        }
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_value(DataType::Float32, static_shape([rows, depth]));
        let p = graph.create_value(DataType::Uint8, static_shape([packed.len()]));
        let w = graph.create_value(DataType::Float32, static_shape([columns, depth]));
        let rhs = graph.create_value(DataType::Float32, static_shape([depth, columns]));
        let y = graph.create_value(DataType::Float32, static_shape([rows, columns]));
        for id in [x, p] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![Some(p)], vec![w]);
        decode.attributes.insert(
            "format".into(),
            Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        );
        decode.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![columns as i64, depth as i64]),
        );
        graph.insert_node(decode);
        graph.insert_node(Node::new(NodeId(1), "Transpose", vec![Some(w)], vec![rhs]));
        graph.insert_node(Node::new(
            NodeId(2),
            "MatMul",
            vec![Some(x), Some(rhs)],
            vec![y],
        ));
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let input: Vec<_> = (0..rows * depth)
            .map(|i| ((i * 13 % 23) as f32 - 11.) / 64.)
            .collect();
        let activation = shared(&device, &input)?;
        let mut weights = device.allocate(packed.len(), true)?;
        weights.host_bytes()?.copy_from_slice(&packed);
        let mut result = device.allocate(rows * columns * 4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                activation.span(0..input.len() * 4)?,
                weights.span(0..packed.len())?,
            ],
            outputs: &[result.span(0..rows * columns * 4)?],
        }])?;
        let expected: Vec<_> = input
            .chunks_exact(depth)
            .flat_map(|row| q8_reference(&packed, row))
            .collect();
        assert!(
            max_abs_difference(result.host_bytes()?, &expected) < 1e-5,
            "rows={rows}, depth={depth}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q8_swiglu_and_scalar_gate() -> anyhow::Result<()> {
    check_packed_swiglu(
        [nxrt_ir::dequantize_packed::Format::Q8_0; 2],
        512,
        12,
        Some(metal_device()?),
    )
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q4_0_swiglu_and_scalar_gate() -> anyhow::Result<()> {
    // Eleven blocks exercise half-aligned rows. Eighteen columns leave a tail
    // slice while keeping the full input word aligned.
    use nxrt_ir::dequantize_packed::Format::{Q4_0, Q8_0};
    check_packed_swiglu([Q4_0; 2], 352, 18, Some(metal_device()?))?;
    // A mismatched pair must remain two independent projections.
    check_packed_swiglu([Q4_0, Q8_0], 352, 18, Some(metal_device()?))
}

#[test]
fn q8_fuses_swiglu_and_scalar_gate() -> anyhow::Result<()> {
    check_packed_swiglu([nxrt_ir::dequantize_packed::Format::Q8_0; 2], 512, 12, None)
}

#[test]
fn q4_0_fuses_swiglu_with_tail_columns() -> anyhow::Result<()> {
    check_packed_swiglu([nxrt_ir::dequantize_packed::Format::Q4_0; 2], 352, 18, None)
}

fn check_packed_swiglu(
    [format, up_format]: [nxrt_ir::dequantize_packed::Format; 2],
    depth: usize,
    hidden: usize,
    device: Option<Device>,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    use nxrt_ir::dequantize_packed::Format;
    let out_cols = 10usize;
    let make_packed = |codec: Format, cols: usize, seed: usize| {
        let (block_len, block_bytes) = codec.block();
        let mut packed = vec![0_u8; cols * (depth / block_len) * block_bytes];
        for (i, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
            let scale = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.5);
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((((i * 5 + j * 3 + seed) % 15) as i8) - 7) as u8;
            }
        }
        packed
    };
    let p_gate = make_packed(format, hidden, 1);
    let p_up = make_packed(up_format, hidden, 2);
    let p_down = make_packed(format, out_cols, 3);

    // Swish(x @ gate.T) * (x @ up.T)
    let mut g_swiglu = ir();
    g_swiglu.set_opset_import(String::new(), 29);
    let x = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wg = g_swiglu.create_value(DataType::Uint8, static_shape([p_gate.len()]));
    let wu = g_swiglu.create_value(DataType::Uint8, static_shape([p_up.len()]));
    let dg = g_swiglu.create_value(DataType::Float32, static_shape([hidden, depth]));
    let du = g_swiglu.create_value(DataType::Float32, static_shape([hidden, depth]));
    let tg = g_swiglu.create_value(DataType::Float32, static_shape([depth, hidden]));
    let tu = g_swiglu.create_value(DataType::Float32, static_shape([depth, hidden]));
    let mg = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    let mu = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    let sw = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    let y = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    for id in [x, wg, wu] {
        g_swiglu.add_input(id);
    }
    g_swiglu.add_output(y);
    let add_deq = |g: &mut nxrt_ir::Graph, id: u32, inp, out, cols, codec: Format| {
        let mut n = Node::new(NodeId(id), "DequantizePacked", vec![Some(inp)], vec![out]);
        n.attributes
            .insert("format".into(), Attribute::String(codec.name().into()));
        n.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![cols as i64, depth as i64]),
        );
        g.insert_node(n);
    };
    add_deq(&mut g_swiglu, 0, wg, dg, hidden, format);
    add_deq(&mut g_swiglu, 1, wu, du, hidden, up_format);
    g_swiglu.insert_node(Node::new(NodeId(2), "Transpose", vec![Some(dg)], vec![tg]));
    g_swiglu.insert_node(Node::new(NodeId(3), "Transpose", vec![Some(du)], vec![tu]));
    g_swiglu.insert_node(Node::new(
        NodeId(4),
        "MatMul",
        vec![Some(x), Some(tg)],
        vec![mg],
    ));
    g_swiglu.insert_node(Node::new(
        NodeId(5),
        "MatMul",
        vec![Some(x), Some(tu)],
        vec![mu],
    ));
    g_swiglu.insert_node(Node::new(NodeId(6), "Swish", vec![Some(mg)], vec![sw]));
    g_swiglu.insert_node(Node::new(
        NodeId(7),
        "Mul",
        vec![Some(sw), Some(mu)],
        vec![y],
    ));

    // Scalar gates fuse only for Q8. Q4 must keep the standalone product.
    let mut g_gate = ir();
    g_gate.set_opset_import(String::new(), 29);
    let x2 = g_gate.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wd = g_gate.create_value(DataType::Uint8, static_shape([p_down.len()]));
    let sc = g_gate.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let dd = g_gate.create_value(DataType::Float32, static_shape([out_cols, depth]));
    let td = g_gate.create_value(DataType::Float32, static_shape([depth, out_cols]));
    let md = g_gate.create_value(DataType::Float32, static_shape([1, 1, out_cols]));
    let y2 = g_gate.create_value(DataType::Float32, static_shape([1, 1, out_cols]));
    for id in [x2, wd, sc] {
        g_gate.add_input(id);
    }
    g_gate.add_output(y2);
    add_deq(&mut g_gate, 0, wd, dd, out_cols, format);
    g_gate.insert_node(Node::new(NodeId(1), "Transpose", vec![Some(dd)], vec![td]));
    g_gate.insert_node(Node::new(
        NodeId(2),
        "MatMul",
        vec![Some(x2), Some(td)],
        vec![md],
    ));
    g_gate.insert_node(Node::new(
        NodeId(3),
        "Mul",
        vec![Some(md), Some(sc)],
        vec![y2],
    ));
    let Some(device) = device else {
        super::assert_single_shader(&g_swiglu)?;
        if format == Format::Q8_0 {
            super::assert_single_shader(&g_gate)?;
        }
        return Ok(());
    };
    let exec_swiglu = crate::drift::graph::compile(&device, &g_swiglu)?;
    let input: Vec<f32> = (0..depth)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) / 64.0)
        .collect();
    let act = shared(&device, &input)?;
    let mut wg_buf = device.allocate(p_gate.len(), true)?;
    wg_buf.host_bytes()?.copy_from_slice(&p_gate);
    let mut wu_buf = device.allocate(p_up.len(), true)?;
    wu_buf.host_bytes()?.copy_from_slice(&p_up);
    let mut out_swiglu = device.allocate(hidden * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_swiglu,
        inputs: &[
            act.span(0..input.len() * 4)?,
            wg_buf.span(0..p_gate.len())?,
            wu_buf.span(0..p_up.len())?,
        ],
        outputs: &[out_swiglu.span(0..hidden * 4)?],
    }])?;
    let reference = |codec, packed: &[u8], cols| -> anyhow::Result<Vec<f32>> {
        let mut weights = vec![0.0; cols * depth];
        nxrt_quantization::dequantize_gguf_rows(codec, packed, cols, depth, &mut weights)?;
        Ok(weights
            .chunks_exact(depth)
            .map(|row| row.iter().zip(&input).map(|(a, b)| a * b).sum())
            .collect())
    };
    let ref_g = reference(format, &p_gate, hidden)?;
    let ref_u = reference(up_format, &p_up, hidden)?;
    let exp_swiglu: Vec<f32> = ref_g
        .iter()
        .zip(&ref_u)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert!(
        max_abs_difference(out_swiglu.host_bytes()?, &exp_swiglu) < 1e-4,
        "{format:?}/{up_format:?} SwiGLU pair mismatch"
    );

    let exec_gate = crate::drift::graph::compile(&device, &g_gate)?;
    let mut wd_buf = device.allocate(p_down.len(), true)?;
    wd_buf.host_bytes()?.copy_from_slice(&p_down);
    let scalar_val = 0.625f32;
    let sc_buf = shared(&device, &[scalar_val])?;
    let mut out_gate = device.allocate(out_cols * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_gate,
        inputs: &[
            act.span(0..input.len() * 4)?,
            wd_buf.span(0..p_down.len())?,
            sc_buf.span(0..4)?,
        ],
        outputs: &[out_gate.span(0..out_cols * 4)?],
    }])?;
    let exp_gate: Vec<f32> = reference(format, &p_down, out_cols)?
        .into_iter()
        .map(|v| v * scalar_val)
        .collect();
    assert!(
        max_abs_difference(out_gate.host_bytes()?, &exp_gate) < 1e-4,
        "{format:?} scalar gate mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q8_split_gate_and_kv_pair() -> anyhow::Result<()> {
    check_q8_split_gate_and_kv_pair(Some(metal_device()?))
}

#[test]
fn q8_fuses_split_gate_with_kv_pair() -> anyhow::Result<()> {
    check_q8_split_gate_and_kv_pair(None)
}

fn check_q8_split_gate_and_kv_pair(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, WeightRef, static_shape};

    let depth = 512usize;
    let groups = 2usize;
    let half_width = 8usize;
    let total_q_cols = groups * 2 * half_width;
    let kv_cols = 16usize;
    let make_packed = |cols: usize, k: usize, seed: usize| {
        let mut packed = vec![0_u8; cols * (k / 32) * 34];
        for (i, block) in packed.chunks_exact_mut(34).enumerate() {
            let scale = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.5);
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((((i * 7 + j * 5 + seed) % 15) as i8) - 7) as u8;
            }
        }
        packed
    };
    let p_q = make_packed(total_q_cols, depth, 5);
    let p_k = make_packed(kv_cols, depth, 7);
    let p_v = make_packed(kv_cols, depth, 11);
    let input: Vec<f32> = (0..depth)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) / 64.0)
        .collect();

    let add_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
        let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        id
    };
    let add_packed_mm = |g: &mut nxrt_ir::Graph, id: u32, act, w, out, cols, k| {
        let mut n = Node::new(
            NodeId(id),
            nxrt_ir::packed_matmul::OP,
            vec![Some(act), Some(w)],
            vec![out],
        );
        n.set_domain(RUNTIME_DOMAIN);
        n.version = Some(1);
        n.attributes.insert(
            "format".into(),
            Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        );
        n.attributes
            .insert("shape".into(), Attribute::Ints(vec![cols as i64, k as i64]));
        g.insert_node(n);
    };

    // Combined graph exercising Q8SplitGate (Q+gate split + flat sigmoid) and Q8KvPair (K+V pair).
    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wq = g.create_value(DataType::Uint8, static_shape([p_q.len()]));
    let wk = g.create_value(DataType::Uint8, static_shape([p_k.len()]));
    let wv = g.create_value(DataType::Uint8, static_shape([p_v.len()]));
    for id in [x, wq, wk, wv] {
        g.add_input(id);
    }

    let mq = g.create_value(DataType::Float32, static_shape([1, 1, total_q_cols]));
    let rq = g.create_value(
        DataType::Float32,
        static_shape([1, 1, groups, 2 * half_width]),
    );
    let q_out = g.create_value(DataType::Float32, static_shape([1, 1, groups, half_width]));
    let gate_s = g.create_value(DataType::Float32, static_shape([1, 1, groups, half_width]));
    let gate_flat = g.create_value(DataType::Float32, static_shape([1, 1, groups * half_width]));
    let gate_sig = g.create_value(DataType::Float32, static_shape([1, 1, groups * half_width]));
    let shape_4d = add_i64(&mut g, &[1, 1, groups as i64, (2 * half_width) as i64]);
    let s0_starts = add_i64(&mut g, &[0]);
    let s0_ends = add_i64(&mut g, &[half_width as i64]);
    let s1_starts = add_i64(&mut g, &[half_width as i64]);
    let s1_ends = add_i64(&mut g, &[(2 * half_width) as i64]);
    let slice_axes = add_i64(&mut g, &[3]);
    let shape_flat = add_i64(&mut g, &[1, 1, (groups * half_width) as i64]);
    add_packed_mm(&mut g, 0, x, wq, mq, total_q_cols, depth);
    g.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(mq), Some(shape_4d)],
        vec![rq],
    ));
    g.insert_node(Node::new(
        NodeId(2),
        "Slice",
        vec![Some(rq), Some(s0_starts), Some(s0_ends), Some(slice_axes)],
        vec![q_out],
    ));
    g.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(rq), Some(s1_starts), Some(s1_ends), Some(slice_axes)],
        vec![gate_s],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(gate_s), Some(shape_flat)],
        vec![gate_flat],
    ));
    g.insert_node(Node::new(
        NodeId(5),
        "Sigmoid",
        vec![Some(gate_flat)],
        vec![gate_sig],
    ));

    let k_out = g.create_value(DataType::Float32, static_shape([1, 1, kv_cols]));
    let v_out = g.create_value(DataType::Float32, static_shape([1, 1, kv_cols]));
    add_packed_mm(&mut g, 6, x, wk, k_out, kv_cols, depth);
    add_packed_mm(&mut g, 7, x, wv, v_out, kv_cols, depth);
    for out in [q_out, gate_sig, k_out, v_out] {
        g.add_output(out);
    }

    let Some(device) = device else {
        // Splitting Q/gate and K/V into two shaders would still pass numerical parity.
        return super::assert_single_shader(&g);
    };
    let exec = crate::drift::graph::compile(&device, &g)?;
    let act = shared(&device, &input)?;
    let mut wq_buf = device.allocate(p_q.len(), true)?;
    wq_buf.host_bytes()?.copy_from_slice(&p_q);
    let mut wk_buf = device.allocate(p_k.len(), true)?;
    wk_buf.host_bytes()?.copy_from_slice(&p_k);
    let mut wv_buf = device.allocate(p_v.len(), true)?;
    wv_buf.host_bytes()?.copy_from_slice(&p_v);
    let q_bytes = groups * half_width * 4;
    let kv_bytes = kv_cols * 4;
    let mut out_q = device.allocate(q_bytes, true)?;
    let mut out_g = device.allocate(q_bytes, true)?;
    let mut out_k = device.allocate(kv_bytes, true)?;
    let mut out_v = device.allocate(kv_bytes, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            act.span(0..input.len() * 4)?,
            wq_buf.span(0..p_q.len())?,
            wk_buf.span(0..p_k.len())?,
            wv_buf.span(0..p_v.len())?,
        ],
        outputs: &[
            out_q.span(0..q_bytes)?,
            out_g.span(0..q_bytes)?,
            out_k.span(0..kv_bytes)?,
            out_v.span(0..kv_bytes)?,
        ],
    }])?;

    let ref_q_full = q8_reference(&p_q, &input);
    let mut exp_q = Vec::with_capacity(groups * half_width);
    let mut exp_g = Vec::with_capacity(groups * half_width);
    for grp in 0..groups {
        let base = grp * 2 * half_width;
        exp_q.extend_from_slice(&ref_q_full[base..base + half_width]);
        for &v in &ref_q_full[base + half_width..base + 2 * half_width] {
            exp_g.push(1.0 / (1.0 + (-v).exp()));
        }
    }
    let exp_k = q8_reference(&p_k, &input);
    let exp_v = q8_reference(&p_v, &input);
    assert!(
        max_abs_difference(out_q.host_bytes()?, &exp_q) < 1e-4,
        "Q8SplitGate Q output mismatch"
    );
    assert!(
        max_abs_difference(out_g.host_bytes()?, &exp_g) < 1e-4,
        "Q8SplitGate sigmoid gate mismatch"
    );
    assert!(
        max_abs_difference(out_k.host_bytes()?, &exp_k) < 1e-4,
        "Q8KvPair K output mismatch"
    );
    assert!(
        max_abs_difference(out_v.host_bytes()?, &exp_v) < 1e-4,
        "Q8KvPair V output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_writeback_grouped_rms_and_q8_input_gate() -> anyhow::Result<()> {
    let device = metal_device()?;
    check_writeback_grouped_rms(Some(&device))?;
    check_q8_input_gate(Some(&device))
}

#[test]
fn stream_writeback_fuses_grouped_rms_with_both_outputs() -> anyhow::Result<()> {
    check_writeback_grouped_rms(None)
}

#[test]
fn q8_fuses_vector_input_gate_after_head_views() -> anyhow::Result<()> {
    check_q8_input_gate(None)
}

fn check_writeback_grouped_rms(device: Option<&Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let streams = 4usize;
    let width = 16usize;
    let flat = streams * width;
    let eps = 1e-5_f32;

    let mut g_wb = ir();
    g_wb.set_opset_import(String::new(), 29);
    g_wb.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let orig = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let blk = g_wb.create_value(DataType::Float32, static_shape([1, 1, width]));
    let gates = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams]));
    let scale_flat = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    for id in [orig, blk, gates, scale_flat] {
        g_wb.add_input(id);
    }
    let wb_out = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let wb_exp = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let scale_exp = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let rms_exp = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let rms_flat = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let sh_grouped = add_i64(&mut g_wb, &[1, 1, streams as i64, width as i64]);
    let sh_flat = add_i64(&mut g_wb, &[1, 1, flat as i64]);

    let mut wb_node = Node::new(
        NodeId(0),
        crate::drift::stream_writeback::OP,
        vec![Some(orig), Some(blk), Some(gates)],
        vec![wb_out],
    );
    wb_node.set_domain(crate::drift::DRIFT_DOMAIN);
    wb_node.version = Some(1);
    wb_node.attributes.insert("order".into(), Attribute::Int(1));
    g_wb.insert_node(wb_node);
    g_wb.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(wb_out), Some(sh_grouped)],
        vec![wb_exp],
    ));
    g_wb.insert_node(Node::new(
        NodeId(2),
        "Reshape",
        vec![Some(scale_flat), Some(sh_grouped)],
        vec![scale_exp],
    ));
    let mut rms_node = Node::new(
        NodeId(3),
        "RMSNormalization",
        vec![Some(wb_exp), Some(scale_exp)],
        vec![rms_exp],
    );
    rms_node
        .attributes
        .insert("axis".into(), Attribute::Int(-1));
    rms_node
        .attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g_wb.insert_node(rms_node);
    g_wb.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(rms_exp), Some(sh_flat)],
        vec![rms_flat],
    ));
    g_wb.add_output(wb_out);
    g_wb.add_output(rms_flat);

    let Some(device) = device else {
        return super::assert_single_shader(&g_wb);
    };
    let exec_wb = crate::drift::graph::compile(device, &g_wb)?;
    let orig_v: Vec<f32> = (0..flat)
        .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.25)
        .collect();
    let blk_v: Vec<f32> = (0..width)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.2)
        .collect();
    let gates_v = [0.25_f32, 0.5, 0.75, 1.25];
    let scale_v: Vec<f32> = (0..flat).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let b_orig = shared(device, &orig_v)?;
    let b_blk = shared(device, &blk_v)?;
    let b_gates = shared(device, &gates_v)?;
    let b_scale = shared(device, &scale_v)?;
    let mut out_raw = device.allocate(flat * 4, true)?;
    let mut out_rms = device.allocate(flat * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_wb,
        inputs: &[
            b_orig.span(0..flat * 4)?,
            b_blk.span(0..width * 4)?,
            b_gates.span(0..streams * 4)?,
            b_scale.span(0..flat * 4)?,
        ],
        outputs: &[out_raw.span(0..flat * 4)?, out_rms.span(0..flat * 4)?],
    }])?;

    let mut exp_raw = vec![0.0f32; flat];
    let mut exp_rms = vec![0.0f32; flat];
    for (s, &gs) in gates_v.iter().enumerate() {
        let mut sq = 0.0f32;
        for (j, &bj) in blk_v.iter().enumerate() {
            let idx = s * width + j;
            let v = orig_v[idx] + gs * bj;
            exp_raw[idx] = v;
            sq += v * v;
        }
        let rms = (sq / width as f32 + eps).sqrt();
        for j in 0..width {
            let idx = s * width + j;
            exp_rms[idx] = (exp_raw[idx] / rms) * scale_v[idx];
        }
    }
    assert!(
        max_abs_difference(out_raw.host_bytes()?, &exp_raw) < 1e-4,
        "Fused writeback raw output mismatch"
    );
    assert!(
        max_abs_difference(out_rms.host_bytes()?, &exp_rms) < 1e-4,
        "Fused writeback grouped RMS output mismatch"
    );

    Ok(())
}

fn check_q8_input_gate(device: Option<&Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    // Q8VectorInputGate: Transpose([0,2,1,3]) -> Reshape -> Mul(gate) -> PackedMatMul(Q8_0).
    let heads = 4usize;
    let head_w = 128usize;
    let depth = heads * head_w;
    let out_cols = 16usize;
    let mut packed = vec![0_u8; out_cols * (depth / 32) * 34];
    for (i, block) in packed.chunks_exact_mut(34).enumerate() {
        let scale = 0.0625 * (1.0 + (i % 3) as f32 * 0.5);
        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        for (j, q) in block[2..].iter_mut().enumerate() {
            *q = ((((i * 5 + j * 3) % 15) as i8) - 7) as u8;
        }
    }
    let mut g_ig = ir();
    g_ig.set_opset_import(String::new(), 29);
    g_ig.set_opset_import(RUNTIME_DOMAIN, 1);
    let attn = g_ig.create_value(DataType::Float32, static_shape([1, heads, 1, head_w]));
    let gate_in = g_ig.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let w_in = g_ig.create_value(DataType::Uint8, static_shape([packed.len()]));
    for id in [attn, gate_in, w_in] {
        g_ig.add_input(id);
    }
    let tr = g_ig.create_value(DataType::Float32, static_shape([1, 1, heads, head_w]));
    let flat_x = g_ig.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let mul_x = g_ig.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let proj_y = g_ig.create_value(DataType::Float32, static_shape([1, 1, out_cols]));
    let sh_d = add_i64(&mut g_ig, &[1, 1, depth as i64]);
    let mut tr_node = Node::new(NodeId(0), "Transpose", vec![Some(attn)], vec![tr]);
    tr_node
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
    g_ig.insert_node(tr_node);
    g_ig.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(tr), Some(sh_d)],
        vec![flat_x],
    ));
    g_ig.insert_node(Node::new(
        NodeId(2),
        "Mul",
        vec![Some(flat_x), Some(gate_in)],
        vec![mul_x],
    ));
    let mut mm = Node::new(
        NodeId(3),
        nxrt_ir::packed_matmul::OP,
        vec![Some(mul_x), Some(w_in)],
        vec![proj_y],
    );
    mm.set_domain(RUNTIME_DOMAIN);
    mm.version = Some(1);
    mm.attributes.insert(
        "format".into(),
        Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
    );
    mm.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![out_cols as i64, depth as i64]),
    );
    g_ig.insert_node(mm);
    g_ig.add_output(proj_y);

    let Some(device) = device else {
        return super::assert_single_shader(&g_ig);
    };
    let exec_ig = crate::drift::graph::compile(device, &g_ig)?;
    let attn_v: Vec<f32> = (0..depth)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) / 32.0)
        .collect();
    let gate_vec: Vec<f32> = (0..depth).map(|i| 0.2 + (i % 13) as f32 * 0.05).collect();
    let b_attn = shared(device, &attn_v)?;
    let b_gate = shared(device, &gate_vec)?;
    let mut b_w = device.allocate(packed.len(), true)?;
    b_w.host_bytes()?.copy_from_slice(&packed);
    let mut out_ig = device.allocate(out_cols * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_ig,
        inputs: &[
            b_attn.span(0..depth * 4)?,
            b_gate.span(0..depth * 4)?,
            b_w.span(0..packed.len())?,
        ],
        outputs: &[out_ig.span(0..out_cols * 4)?],
    }])?;
    let gated_in: Vec<f32> = attn_v.iter().zip(&gate_vec).map(|(&a, &g)| a * g).collect();
    let exp_ig = q8_reference(&packed, &gated_in);
    assert!(
        max_abs_difference(out_ig.host_bytes()?, &exp_ig) < 1e-4,
        "Q8VectorInputGate projection mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q8_half_pair_and_la_gated_rms() -> anyhow::Result<()> {
    check_la_gated_rms(Some(metal_device()?))?;
    check_q8_half_pair(Some(metal_device()?))
}

#[test]
fn linear_attention_fuses_gated_rms() -> anyhow::Result<()> {
    check_la_gated_rms(None)
}

fn check_la_gated_rms(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, WeightRef, static_shape};

    let add_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
        let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        id
    };

    // Test LinearAttention fused with GatedRms (single-step inverse-GQA decode:
    // q_heads=2, k_heads=2, state_heads=4, d_k=64, d_v=128).
    let qh = 2usize;
    let kh = 2usize;
    let sh = 4usize;
    let dk = 64usize;
    let dv = 128usize;
    let eps = 1e-5_f32;
    let scale_val = 1.0f32 / (dk as f32).sqrt();

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import("com.microsoft", 1);
    let q = g.create_value(DataType::Float32, static_shape([1, 1, qh * dk]));
    let k = g.create_value(DataType::Float32, static_shape([1, 1, kh * dk]));
    let v = g.create_value(DataType::Float32, static_shape([1, 1, sh * dv]));
    let past = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let decay = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let beta = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let rms_scale = g.create_value(DataType::Float32, static_shape([dv]));
    let gate = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    for id in [q, k, v, past, decay, beta, rms_scale, gate] {
        g.add_input(id);
    }
    let la_out = g.create_value(DataType::Float32, static_shape([1, 1, sh * dv]));
    let present = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let la_4d = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let normed = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sig_g = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let out = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sh_4d = add_i64(&mut g, &[1, 1, sh as i64, dv as i64]);

    let mut la = Node::new(
        NodeId(0),
        "LinearAttention",
        vec![
            Some(q),
            Some(k),
            Some(v),
            Some(past),
            Some(decay),
            Some(beta),
        ],
        vec![la_out, present],
    );
    la.set_domain("com.microsoft");
    la.version = Some(1);
    la.attributes
        .insert("q_num_heads".into(), Attribute::Int(qh as i64));
    la.attributes
        .insert("kv_num_heads".into(), Attribute::Int(sh as i64));
    la.attributes.insert(
        "update_rule".into(),
        Attribute::String("gated_delta".into()),
    );
    la.attributes
        .insert("scale".into(), Attribute::Float(scale_val));
    g.insert_node(la);
    g.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(la_out), Some(sh_4d)],
        vec![la_4d],
    ));
    let mut rms = Node::new(
        NodeId(2),
        "RMSNormalization",
        vec![Some(la_4d), Some(rms_scale)],
        vec![normed],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g.insert_node(rms);
    g.insert_node(Node::new(
        NodeId(3),
        "Sigmoid",
        vec![Some(gate)],
        vec![sig_g],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Mul",
        vec![Some(normed), Some(sig_g)],
        vec![out],
    ));
    g.add_output(out);
    g.add_output(present);

    let Some(device) = device else {
        return super::assert_single_shader(&g);
    };
    let exec = crate::drift::graph::compile(&device, &g)?;
    let qv: Vec<f32> = (0..qh * dk)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.1)
        .collect();
    let kv: Vec<f32> = (0..kh * dk)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
        .collect();
    let vv: Vec<f32> = (0..sh * dv)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.1)
        .collect();
    let pv: Vec<f32> = (0..sh * dk * dv)
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.05)
        .collect();
    let decv = vec![-0.2_f32, -0.4, -0.1, -0.3];
    let betv = vec![0.3_f32, 0.5, 0.7, 0.4];
    let rscv: Vec<f32> = (0..dv).map(|i| 0.5 + i as f32 * 0.05).collect();
    let gv: Vec<f32> = (0..sh * dv)
        .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.2)
        .collect();
    let bq = shared(&device, &qv)?;
    let bk = shared(&device, &kv)?;
    let bv = shared(&device, &vv)?;
    let bp = shared(&device, &pv)?;
    let bd = shared(&device, &decv)?;
    let bb = shared(&device, &betv)?;
    let br = shared(&device, &rscv)?;
    let bg = shared(&device, &gv)?;
    let mut o_out = device.allocate(sh * dv * 4, true)?;
    let mut o_pres = device.allocate(sh * dk * dv * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            bq.span(0..qv.len() * 4)?,
            bk.span(0..kv.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bp.span(0..pv.len() * 4)?,
            bd.span(0..decv.len() * 4)?,
            bb.span(0..betv.len() * 4)?,
            br.span(0..rscv.len() * 4)?,
            bg.span(0..gv.len() * 4)?,
        ],
        outputs: &[
            o_out.span(0..sh * dv * 4)?,
            o_pres.span(0..sh * dk * dv * 4)?,
        ],
    }])?;

    // Compute CPU reference for LinearAttention + GatedRms.
    let mut exp_out = vec![0.0f32; sh * dv];
    let mut exp_pres = vec![0.0f32; sh * dk * dv];
    for h in 0..sh {
        let kh_i = h / (sh / kh);
        let qh_i = h / (sh / qh);
        let factor = decv[h].exp();
        let mut ret = vec![0.0f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let s = pv[(h * dk + i) * dv + j] * factor;
                ret[j] += s * kv[kh_i * dk + i];
            }
        }
        let mut raw = vec![0.0f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let upd = (vv[h * dv + j] - ret[j]) * betv[h];
                let ns = pv[(h * dk + i) * dv + j] * factor + upd * kv[kh_i * dk + i];
                exp_pres[(h * dk + i) * dv + j] = ns;
                raw[j] += ns * qv[qh_i * dk + i];
            }
        }
        let mut sq = 0.0f32;
        for v_j in &mut raw {
            *v_j *= scale_val;
            sq += *v_j * *v_j;
        }
        let rms_v = (sq / dv as f32 + eps).sqrt();
        for j in 0..dv {
            let sig = 1.0 / (1.0 + (-gv[h * dv + j]).exp());
            exp_out[h * dv + j] = (raw[j] / rms_v) * rscv[j] * sig;
        }
    }
    let diff_out = max_abs_difference(o_out.host_bytes()?, &exp_out);
    let diff_pres = max_abs_difference(o_pres.host_bytes()?, &exp_pres);
    let got_out: Vec<f32> = o_out
        .host_bytes()?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert!(
        diff_out < 1e-4 && diff_pres < 1e-4,
        "LinearAttention + GatedRms mismatch: out={diff_out} pres={diff_pres}\ngot={:?}\nexp={:?}",
        &got_out[..16],
        &exp_out[..16]
    );

    Ok(())
}

#[test]
fn q8_projection_fuses_half_pair() -> anyhow::Result<()> {
    check_q8_half_pair(None)
}

fn check_q8_half_pair(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    // Q8HalfPair: Q8_0 PackedMatMul (N=2048, K=512) + BF16 TransposedHalfMatMul (N=16, K=512).
    let depth = 512usize;
    let q8_cols = 2048usize;
    let half_cols = 16usize;
    let mut p_q8 = vec![0_u8; q8_cols * (depth / 32) * 34];
    for (i, block) in p_q8.chunks_exact_mut(34).enumerate() {
        let scale = 0.0625 * (1.0 + (i % 3) as f32 * 0.5);
        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        for (j, q) in block[2..].iter_mut().enumerate() {
            *q = ((((i * 5 + j * 3) % 15) as i8) - 7) as u8;
        }
    }
    let half_f32: Vec<f32> = (0..half_cols * depth)
        .map(|i| (((i * 7 % 19) as f32) - 9.0) * 0.0625)
        .collect();
    let p_bf16: Vec<u8> = half_f32
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let act_v: Vec<f32> = (0..depth)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) / 32.0)
        .collect();

    let mut g2 = ir();
    g2.set_opset_import(String::new(), 29);
    g2.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g2.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wq = g2.create_value(DataType::Uint8, static_shape([p_q8.len()]));
    let wh = g2.create_value(DataType::BFloat16, static_shape([half_cols, depth]));
    for id in [x, wq, wh] {
        g2.add_input(id);
    }
    let oq = g2.create_value(DataType::Float32, static_shape([1, 1, q8_cols]));
    let oh = g2.create_value(DataType::Float32, static_shape([1, 1, half_cols]));
    let mut nq = Node::new(
        NodeId(0),
        nxrt_ir::packed_matmul::OP,
        vec![Some(x), Some(wq)],
        vec![oq],
    );
    nq.set_domain(RUNTIME_DOMAIN);
    nq.version = Some(1);
    nq.attributes.insert(
        "format".into(),
        Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
    );
    nq.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![q8_cols as i64, depth as i64]),
    );
    g2.insert_node(nq);
    let cast_h = g2.create_value(DataType::Float32, static_shape([half_cols, depth]));
    let rhs_h = g2.create_value(DataType::Float32, static_shape([depth, half_cols]));
    let mut cast_node = Node::new(NodeId(1), "Cast", vec![Some(wh)], vec![cast_h]);
    cast_node.attributes.insert("to".into(), Attribute::Int(1));
    g2.insert_node(cast_node);
    g2.insert_node(Node::new(
        NodeId(2),
        "Transpose",
        vec![Some(cast_h)],
        vec![rhs_h],
    ));
    g2.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(x), Some(rhs_h)],
        vec![oh],
    ));
    g2.add_output(oq);
    g2.add_output(oh);

    let Some(device) = device else {
        return super::assert_single_shader(&g2);
    };
    let exec2 = crate::drift::graph::compile(&device, &g2)?;
    let bx = shared(&device, &act_v)?;
    let mut bwq = device.allocate(p_q8.len(), true)?;
    bwq.host_bytes()?.copy_from_slice(&p_q8);
    let mut bwh = device.allocate(p_bf16.len(), true)?;
    bwh.host_bytes()?.copy_from_slice(&p_bf16);
    let mut out_q = device.allocate(q8_cols * 4, true)?;
    let mut out_h = device.allocate(half_cols * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec2,
        inputs: &[
            bx.span(0..depth * 4)?,
            bwq.span(0..p_q8.len())?,
            bwh.span(0..p_bf16.len())?,
        ],
        outputs: &[out_q.span(0..q8_cols * 4)?, out_h.span(0..half_cols * 4)?],
    }])?;

    let exp_q = q8_reference(&p_q8, &act_v);
    let exp_h: Vec<f32> = (0..half_cols)
        .map(|col| {
            (0..depth)
                .map(|k| half::bf16::from_f32(half_f32[col * depth + k]).to_f32() * act_v[k])
                .sum()
        })
        .collect();
    assert!(
        max_abs_difference(out_q.host_bytes()?, &exp_q) < 1e-4,
        "Q8HalfPair Q8 output mismatch"
    );
    assert!(
        max_abs_difference(out_h.host_bytes()?, &exp_h) < 1e-4,
        "Q8HalfPair BF16 output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_rms_rotary_and_scatter_pair() -> anyhow::Result<()> {
    check_partial_rotary(Some(metal_device()?))?;
    check_cache_pair(true)
}

#[test]
fn rms_fuses_partial_rotary_through_singleton_views() -> anyhow::Result<()> {
    check_partial_rotary(None)
}

#[test]
fn cache_fuses_paired_scatter_with_shared_position() -> anyhow::Result<()> {
    check_cache_pair(false)
}

fn add_i64(g: &mut nxrt_ir::Graph, vals: &[i64]) -> nxrt_ir::ValueId {
    use nxrt_ir::{DataType, WeightRef, static_shape};
    let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.set_initializer(
        id,
        WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![vals.len()],
            bytes,
        ))),
    );
    id
}

fn check_partial_rotary(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    // RMSNormalization through singleton reshapes followed by partial split-half RoPE.
    let heads = 2usize;
    let width = 32usize;
    let rotary = 16usize;
    let half = rotary / 2;
    let eps = 1e-5_f32;
    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    let x_flat = g.create_value(DataType::Float32, static_shape([1, 1, heads * width]));
    let scale = g.create_value(DataType::Float32, static_shape([1, width]));
    let cos = g.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    let sin = g.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    for id in [x_flat, scale, cos, sin] {
        g.add_input(id);
    }
    let sh_5d = add_i64(&mut g, &[1, 1, heads as i64, 1, width as i64]);
    let sh_4d = add_i64(&mut g, &[1, 1, heads as i64, width as i64]);
    let ax_neg1 = add_i64(&mut g, &[-1]);
    let ax_2 = add_i64(&mut g, &[2]);
    let z0 = add_i64(&mut g, &[0]);
    let e_rot = add_i64(&mut g, &[rotary as i64]);
    let e_half = add_i64(&mut g, &[half as i64]);
    let e_width = add_i64(&mut g, &[width as i64]);

    let x_5d = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1, width]));
    let rms_5d = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1, width]));
    let rms_4d = g.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
    let front = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let tail = g.create_value(
        DataType::Float32,
        static_shape([1, 1, heads, width - rotary]),
    );
    let first = g.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
    let second = g.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
    let neg_second = g.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
    let swapped = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let cos_4d = g.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
    let sin_4d = g.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
    let prod = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let cross = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let rot_out = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let full_out = g.create_value(DataType::Float32, static_shape([1, 1, heads, width]));

    g.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(x_flat), Some(sh_5d)],
        vec![x_5d],
    ));
    let mut rms = Node::new(
        NodeId(1),
        "RMSNormalization",
        vec![Some(x_5d), Some(scale)],
        vec![rms_5d],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g.insert_node(rms);
    g.insert_node(Node::new(
        NodeId(2),
        "Reshape",
        vec![Some(rms_5d), Some(sh_4d)],
        vec![rms_4d],
    ));
    g.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(rms_4d), Some(z0), Some(e_rot), Some(ax_neg1)],
        vec![front],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Slice",
        vec![Some(rms_4d), Some(e_rot), Some(e_width), Some(ax_neg1)],
        vec![tail],
    ));
    g.insert_node(Node::new(
        NodeId(5),
        "Slice",
        vec![Some(front), Some(z0), Some(e_half), Some(ax_neg1)],
        vec![first],
    ));
    g.insert_node(Node::new(
        NodeId(6),
        "Slice",
        vec![Some(front), Some(e_half), Some(e_rot), Some(ax_neg1)],
        vec![second],
    ));
    g.insert_node(Node::new(
        NodeId(7),
        "Neg",
        vec![Some(second)],
        vec![neg_second],
    ));
    let mut cat_sw = Node::new(
        NodeId(8),
        "Concat",
        vec![Some(neg_second), Some(first)],
        vec![swapped],
    );
    cat_sw.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(cat_sw);
    g.insert_node(Node::new(
        NodeId(9),
        "Unsqueeze",
        vec![Some(cos), Some(ax_2)],
        vec![cos_4d],
    ));
    g.insert_node(Node::new(
        NodeId(10),
        "Unsqueeze",
        vec![Some(sin), Some(ax_2)],
        vec![sin_4d],
    ));
    g.insert_node(Node::new(
        NodeId(11),
        "Mul",
        vec![Some(front), Some(cos_4d)],
        vec![prod],
    ));
    g.insert_node(Node::new(
        NodeId(12),
        "Mul",
        vec![Some(swapped), Some(sin_4d)],
        vec![cross],
    ));
    g.insert_node(Node::new(
        NodeId(13),
        "Add",
        vec![Some(prod), Some(cross)],
        vec![rot_out],
    ));
    let mut cat_out = Node::new(
        NodeId(14),
        "Concat",
        vec![Some(rot_out), Some(tail)],
        vec![full_out],
    );
    cat_out.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(cat_out);
    g.add_output(full_out);
    let Some(device) = device else {
        return super::assert_single_shader(&g);
    };
    let exec = crate::drift::graph::compile(&device, &g)?;
    let xv: Vec<f32> = (0..heads * width)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.2)
        .collect();
    let sv: Vec<f32> = (0..width).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let cv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.17).cos()).collect();
    let snv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.17).sin()).collect();
    let bx = shared(&device, &xv)?;
    let bs = shared(&device, &sv)?;
    let bc = shared(&device, &cv)?;
    let bsn = shared(&device, &snv)?;
    let mut o_rot = device.allocate(heads * width * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            bx.span(0..xv.len() * 4)?,
            bs.span(0..sv.len() * 4)?,
            bc.span(0..cv.len() * 4)?,
            bsn.span(0..snv.len() * 4)?,
        ],
        outputs: &[o_rot.span(0..heads * width * 4)?],
    }])?;
    let mut exp = vec![0.0f32; heads * width];
    for h in 0..heads {
        let row = &xv[h * width..(h + 1) * width];
        let rms_v = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
        let norm: Vec<f32> = row
            .iter()
            .zip(&sv)
            .map(|(&v, &s)| (v / rms_v) * s)
            .collect();
        for j in 0..width {
            exp[h * width + j] = if j < rotary {
                let other = if j < half {
                    -norm[j + half]
                } else {
                    norm[j - half]
                };
                norm[j] * cv[j] + other * snv[j]
            } else {
                norm[j]
            };
        }
    }
    assert!(
        max_abs_difference(o_rot.host_bytes()?, &exp) < 1e-4,
        "Fused RMS+RoPE mismatch"
    );

    Ok(())
}

fn check_cache_pair(run_metal: bool) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    let heads = 2usize;
    // Paired ScatterElements (K + V single-token FP32 cache update).
    let tokens = 4usize;
    let dim = 8usize;
    let mut gs = ir();
    gs.set_opset_import(String::new(), 29);
    let pk = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    let pv = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    let pos = gs.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
    let uk = gs.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    let uv = gs.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    for id in [pk, pv, pos, uk, uv] {
        gs.add_input(id);
    }
    let exp_shape = add_i64(&mut gs, &[1, heads as i64, 1, dim as i64]);
    let idx_exp = gs.create_value(DataType::Int64, static_shape([1, heads, 1, dim]));
    let ok = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    let ov = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    gs.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(pos), Some(exp_shape)],
        vec![idx_exp],
    ));
    let mut sc_k = Node::new(
        NodeId(1),
        "ScatterElements",
        vec![Some(pk), Some(idx_exp), Some(uk)],
        vec![ok],
    );
    sc_k.attributes.insert("axis".into(), Attribute::Int(2));
    gs.insert_node(sc_k);
    let mut sc_v = Node::new(
        NodeId(2),
        "ScatterElements",
        vec![Some(pv), Some(idx_exp), Some(uv)],
        vec![ov],
    );
    sc_v.attributes.insert("axis".into(), Attribute::Int(2));
    gs.insert_node(sc_v);
    gs.add_output(ok);
    gs.add_output(ov);
    if !run_metal {
        let ports = super::record_shader_ports(|api| {
            crate::drift::graph::prepare(api, &gs)?;
            Ok(())
        })?;
        // Both cache updates share the expanded position and one bounds status.
        assert_eq!(ports, [(5, 3)]);
        return Ok(());
    }
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel_s = crate::drift::graph::prepare(backend.primitive_api.clone(), &gs)?;
    let pkv: Vec<f32> = (0..heads * tokens * dim).map(|i| i as f32 * 0.1).collect();
    let pvv: Vec<f32> = (0..heads * tokens * dim).map(|i| i as f32 * -0.1).collect();
    let pos_val = [2_i64];
    let ukv: Vec<f32> = (0..heads * dim).map(|i| 10.0 + i as f32).collect();
    let uvv: Vec<f32> = (0..heads * dim).map(|i| -10.0 - i as f32).collect();
    let mut out_k = vec![0.0_f32; pkv.len()];
    let mut out_v = vec![0.0_f32; pvv.len()];
    {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::DeviceId;
        let cache_shape = [1, heads, tokens, dim];
        let cache_strides = [
            (heads * tokens * dim) as i64,
            (tokens * dim) as i64,
            dim as i64,
            1_i64,
        ];
        let upd_shape = [1, heads, 1, dim];
        let upd_strides = [(heads * dim) as i64, dim as i64, dim as i64, 1_i64];
        kernel_s.execute(
            &[
                TensorView::new(
                    DevicePtr(pkv.as_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(pvv.as_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(pos_val.as_ptr().cast()),
                    DataType::Int64,
                    &[1, 1, 1, 1],
                    &[1, 1, 1, 1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(ukv.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(uvv.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    DeviceId::cpu(),
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(out_k.as_mut_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
                TensorMut::new(
                    DevicePtrMut(out_v.as_mut_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
            ],
        )?;
    }
    let mut exp_k = pkv.clone();
    let mut exp_v = pvv.clone();
    for h in 0..heads {
        for j in 0..dim {
            exp_k[(h * tokens + 2) * dim + j] = ukv[h * dim + j];
            exp_v[(h * tokens + 2) * dim + j] = uvv[h * dim + j];
        }
    }
    assert_eq!(out_k, exp_k, "Paired scatter K mismatch");
    assert_eq!(out_v, exp_v, "Paired scatter V mismatch");
    Ok(())
}

#[test]
fn swiglu_router_fuses_transposed_row_gate() -> anyhow::Result<()> {
    check_swiglu_router(true, 1024, None)
}

#[test]
fn swiglu_router_fuses_direct_column_gate() -> anyhow::Result<()> {
    check_swiglu_router(false, 1024, None)?;
    check_swiglu_router(false, 1056, None)
}

fn check_swiglu_router(
    transpose: bool,
    depth: usize,
    device: Option<Device>,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    let sw_cols = 16usize;
    let rt_cols = 16usize;
    let make_q8 = |cols: usize, seed: usize| {
        let mut packed = vec![0_u8; cols * (depth / 32) * 34];
        for (i, block) in packed.chunks_exact_mut(34).enumerate() {
            let scale = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.5);
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((((i * 5 + j * 3 + seed) % 15) as i8) - 7) as u8;
            }
        }
        packed
    };
    let p_gate = make_q8(sw_cols, 1);
    let p_up = make_q8(sw_cols, 3);
    let w_rt: Vec<f32> = (0..rt_cols * depth)
        .map(|i| (((i * 7 % 19) as f32) - 9.0) * 0.03)
        .collect();
    let w_sc: Vec<f32> = (0..depth)
        .map(|i| (((i * 11 % 17) as f32) - 8.0) * 0.04)
        .collect();
    let x_in: Vec<f32> = (0..depth)
        .map(|i| (((i * 13 % 23) as f32) - 11.0) * 0.05)
        .collect();

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wg = g.create_value(DataType::Uint8, static_shape([p_gate.len()]));
    let wu = g.create_value(DataType::Uint8, static_shape([p_up.len()]));
    let wr = g.create_value(DataType::Float32, static_shape([rt_cols, depth]));
    let ws = g.create_value(
        DataType::Float32,
        static_shape(if transpose { [1, depth] } else { [depth, 1] }),
    );
    for id in [x, wg, wu, wr, ws] {
        g.add_input(id);
    }
    let wrt = g.create_value(DataType::Float32, static_shape([depth, rt_cols]));
    let rt_out = g.create_value(DataType::Float32, static_shape([1, 1, rt_cols]));
    let sc_raw = g.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let sc_sig = g.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let mg = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));
    let mu = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));
    let sw_g = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));
    let sw_out = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));

    g.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(wr)], vec![wrt]));
    g.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(x), Some(wrt)],
        vec![rt_out],
    ));
    let wst = if transpose {
        let wst = g.create_value(DataType::Float32, static_shape([depth, 1]));
        g.insert_node(Node::new(NodeId(2), "Transpose", vec![Some(ws)], vec![wst]));
        wst
    } else {
        ws
    };
    g.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(x), Some(wst)],
        vec![sc_raw],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Sigmoid",
        vec![Some(sc_raw)],
        vec![sc_sig],
    ));
    let add_q8 = |g: &mut nxrt_ir::Graph, id: u32, w, out| {
        let mut n = Node::new(
            NodeId(id),
            nxrt_ir::packed_matmul::OP,
            vec![Some(x), Some(w)],
            vec![out],
        );
        n.set_domain(RUNTIME_DOMAIN);
        n.version = Some(1);
        n.attributes.insert(
            "format".into(),
            Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        );
        n.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![sw_cols as i64, depth as i64]),
        );
        g.insert_node(n);
    };
    add_q8(&mut g, 5, wg, mg);
    add_q8(&mut g, 6, wu, mu);
    g.insert_node(Node::new(NodeId(7), "Swish", vec![Some(mg)], vec![sw_g]));
    g.insert_node(Node::new(
        NodeId(8),
        "Mul",
        vec![Some(sw_g), Some(mu)],
        vec![sw_out],
    ));
    for o in [sw_out, rt_out, sc_sig] {
        g.add_output(o);
    }

    let separate = |g: &mut nxrt_ir::Graph, outputs: &[nxrt_ir::ValueId]| {
        let input = g.create_value(DataType::Float32, static_shape([1, 1, depth]));
        g.add_input(input);
        for &output in outputs {
            g.replace_input(g.value(output).producer().unwrap(), 0, Some(input));
        }
    };
    let Some(device) = device else {
        super::assert_single_shader(&g)?;
        separate(&mut g, &[rt_out, sc_raw]);
        // A distinct activation prevents the triple fusion but keeps the
        // router and scalar gate paired, independent of submission order.
        let mut ports = super::record_shader_ports(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &g)?;
            Ok(())
        })?;
        ports.sort_unstable();
        assert_eq!(ports, [(3, 1), (3, 2)]);
        return Ok(());
    };
    let bx = shared(&device, &x_in)?;
    let mut bwg = device.allocate(p_gate.len(), true)?;
    bwg.host_bytes()?.copy_from_slice(&p_gate);
    let mut bwu = device.allocate(p_up.len(), true)?;
    bwu.host_bytes()?.copy_from_slice(&p_up);
    let bwr = shared(&device, &w_rt)?;
    let bws = shared(&device, &w_sc)?;
    // Bind every activation edge to the same buffer. Distinct graph inputs
    // separate the branches without changing any tensor contents.
    let inputs = [
        bx.span(0..x_in.len() * 4)?,
        bwg.span(0..p_gate.len())?,
        bwu.span(0..p_up.len())?,
        bwr.span(0..w_rt.len() * 4)?,
        bws.span(0..w_sc.len() * 4)?,
        bx.span(0..x_in.len() * 4)?,
        bx.span(0..x_in.len() * 4)?,
    ];
    let run = |graph: &nxrt_ir::Graph| -> anyhow::Result<_> {
        let executable = crate::drift::graph::compile(&device, graph)?;
        let sw = device.allocate(sw_cols * 4, true)?;
        let rt = device.allocate(rt_cols * 4, true)?;
        let sc = device.allocate(4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &inputs[..graph.inputs().len()],
            outputs: &[
                sw.span(0..sw_cols * 4)?,
                rt.span(0..rt_cols * 4)?,
                sc.span(0..4)?,
            ],
        }])?;
        Ok((sw, rt, sc))
    };
    let (mut o_sw, mut o_rt, mut o_sc) = run(&g)?;
    // First isolate SwiGLU, leaving the two projections paired. Then
    // isolate the scalar gate as well to exercise all three schedules.
    for outputs in [&[rt_out, sc_raw][..], &[sc_raw][..]] {
        separate(&mut g, outputs);
        let (mut ref_sw, mut ref_rt, mut ref_sc) = run(&g)?;
        assert_eq!(o_sw.host_bytes()?, ref_sw.host_bytes()?, "SwiGLU");
        if !transpose {
            assert_eq!(o_rt.host_bytes()?, ref_rt.host_bytes()?, "router");
            assert_eq!(o_sc.host_bytes()?, ref_sc.host_bytes()?, "gate");
        }
    }

    let ref_g = q8_reference(&p_gate, &x_in);
    let ref_u = q8_reference(&p_up, &x_in);
    let exp_sw: Vec<f32> = ref_g
        .iter()
        .zip(&ref_u)
        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
        .collect();
    let exp_rt: Vec<f32> = (0..rt_cols)
        .map(|c| {
            (0..depth)
                .map(|k| w_rt[c * depth + k] * x_in[k])
                .sum::<f32>()
        })
        .collect();
    let sc_dot: f32 = (0..depth).map(|k| w_sc[k] * x_in[k]).sum();
    let exp_sc = [1.0f32 / (1.0 + (-sc_dot).exp())];
    assert!(
        max_abs_difference(o_sw.host_bytes()?, &exp_sw) < 1e-4,
        "Q8SwiGluRouter SwiGLU mismatch"
    );
    assert!(
        max_abs_difference(o_rt.host_bytes()?, &exp_rt) < 1e-4,
        "Q8SwiGluRouter router mismatch"
    );
    assert!(
        max_abs_difference(o_sc.host_bytes()?, &exp_sc) < 1e-5,
        "Q8SwiGluRouter scalar gate mismatch"
    );

    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_swiglu_router_and_rotary_pair() -> anyhow::Result<()> {
    check_swiglu_router(true, 1024, Some(metal_device()?))?;
    check_swiglu_router(false, 1024, Some(metal_device()?))?;
    // One extra Q8 block leaves just eight active float4 lanes on the last load.
    check_swiglu_router(false, 1056, Some(metal_device()?))?;
    check_rotary_pair(Some(metal_device()?))
}

#[test]
fn rms_rotary_fuses_query_and_key() -> anyhow::Result<()> {
    check_rotary_pair(None)
}

fn check_rotary_pair(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, WeightRef, static_shape};

    let add_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
        let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        id
    };

    // Paired Q + K RMSNorm + RoPE sharing (cos, sin).
    let (hq, hk, width, rotary) = (4usize, 2usize, 32usize, 16usize);
    let half = rotary / 2;
    let eps = 1e-5_f32;
    let mut gr = ir();
    gr.set_opset_import(String::new(), 29);
    let xq = gr.create_value(DataType::Float32, static_shape([1, 1, hq, width]));
    let xk = gr.create_value(DataType::Float32, static_shape([1, 1, hk, width]));
    let sq = gr.create_value(DataType::Float32, static_shape([1, width]));
    let sk = gr.create_value(DataType::Float32, static_shape([1, width]));
    let cos = gr.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    let sin = gr.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    for id in [xq, xk, sq, sk, cos, sin] {
        gr.add_input(id);
    }
    let ax_neg1 = add_i64(&mut gr, &[-1]);
    let ax_2 = add_i64(&mut gr, &[2]);
    let z0 = add_i64(&mut gr, &[0]);
    let e_rot = add_i64(&mut gr, &[rotary as i64]);
    let e_half = add_i64(&mut gr, &[half as i64]);
    let e_width = add_i64(&mut gr, &[width as i64]);
    let mut add_rms_rope = |base_id: u32, inp, sc, heads: usize| {
        let normed = gr.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
        let front = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let tail = gr.create_value(
            DataType::Float32,
            static_shape([1, 1, heads, width - rotary]),
        );
        let first = gr.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
        let second = gr.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
        let neg_s = gr.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
        let swapped = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let cos4 = gr.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
        let sin4 = gr.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
        let prod = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let cross = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let rot = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let out = gr.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
        let mut rn = Node::new(
            NodeId(base_id),
            "RMSNormalization",
            vec![Some(inp), Some(sc)],
            vec![normed],
        );
        rn.attributes.insert("axis".into(), Attribute::Int(-1));
        rn.attributes
            .insert("epsilon".into(), Attribute::Float(eps));
        gr.insert_node(rn);
        gr.insert_node(Node::new(
            NodeId(base_id + 1),
            "Slice",
            vec![Some(normed), Some(z0), Some(e_rot), Some(ax_neg1)],
            vec![front],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 2),
            "Slice",
            vec![Some(normed), Some(e_rot), Some(e_width), Some(ax_neg1)],
            vec![tail],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 3),
            "Slice",
            vec![Some(front), Some(z0), Some(e_half), Some(ax_neg1)],
            vec![first],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 4),
            "Slice",
            vec![Some(front), Some(e_half), Some(e_rot), Some(ax_neg1)],
            vec![second],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 5),
            "Neg",
            vec![Some(second)],
            vec![neg_s],
        ));
        let mut c1 = Node::new(
            NodeId(base_id + 6),
            "Concat",
            vec![Some(neg_s), Some(first)],
            vec![swapped],
        );
        c1.attributes.insert("axis".into(), Attribute::Int(-1));
        gr.insert_node(c1);
        gr.insert_node(Node::new(
            NodeId(base_id + 7),
            "Unsqueeze",
            vec![Some(cos), Some(ax_2)],
            vec![cos4],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 8),
            "Unsqueeze",
            vec![Some(sin), Some(ax_2)],
            vec![sin4],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 9),
            "Mul",
            vec![Some(front), Some(cos4)],
            vec![prod],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 10),
            "Mul",
            vec![Some(swapped), Some(sin4)],
            vec![cross],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 11),
            "Add",
            vec![Some(prod), Some(cross)],
            vec![rot],
        ));
        let mut c2 = Node::new(
            NodeId(base_id + 12),
            "Concat",
            vec![Some(rot), Some(tail)],
            vec![out],
        );
        c2.attributes.insert("axis".into(), Attribute::Int(-1));
        gr.insert_node(c2);
        out
    };
    let oq = add_rms_rope(0, xq, sq, hq);
    let ok = add_rms_rope(20, xk, sk, hk);
    gr.add_output(oq);
    gr.add_output(ok);

    let Some(device) = device else {
        return super::assert_single_shader(&gr);
    };
    let exec_r = crate::drift::graph::compile(&device, &gr)?;
    let xqv: Vec<f32> = (0..hq * width)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.2)
        .collect();
    let xkv: Vec<f32> = (0..hk * width)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.2)
        .collect();
    let sqv: Vec<f32> = (0..width).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
    let skv: Vec<f32> = (0..width).map(|i| 0.6 + (i % 7) as f32 * 0.08).collect();
    let cv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.19).cos()).collect();
    let snv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.19).sin()).collect();
    let bxq = shared(&device, &xqv)?;
    let bxk = shared(&device, &xkv)?;
    let bsq = shared(&device, &sqv)?;
    let bsk = shared(&device, &skv)?;
    let bc = shared(&device, &cv)?;
    let bsn = shared(&device, &snv)?;
    let mut out_q = device.allocate(hq * width * 4, true)?;
    let mut out_k = device.allocate(hk * width * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_r,
        inputs: &[
            bxq.span(0..xqv.len() * 4)?,
            bxk.span(0..xkv.len() * 4)?,
            bsq.span(0..sqv.len() * 4)?,
            bsk.span(0..skv.len() * 4)?,
            bc.span(0..cv.len() * 4)?,
            bsn.span(0..snv.len() * 4)?,
        ],
        outputs: &[
            out_q.span(0..hq * width * 4)?,
            out_k.span(0..hk * width * 4)?,
        ],
    }])?;
    let ref_rms_rope = |inp: &[f32], sc: &[f32], heads: usize| {
        let mut exp = vec![0.0f32; heads * width];
        for h in 0..heads {
            let row = &inp[h * width..(h + 1) * width];
            let rms_v = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
            let norm: Vec<f32> = row.iter().zip(sc).map(|(&v, &s)| (v / rms_v) * s).collect();
            for j in 0..width {
                exp[h * width + j] = if j < rotary {
                    let other = if j < half {
                        -norm[j + half]
                    } else {
                        norm[j - half]
                    };
                    norm[j] * cv[j] + other * snv[j]
                } else {
                    norm[j]
                };
            }
        }
        exp
    };
    assert!(
        max_abs_difference(out_q.host_bytes()?, &ref_rms_rope(&xqv, &sqv, hq)) < 1e-4,
        "RotaryRmsPair Q mismatch"
    );
    assert!(
        max_abs_difference(out_k.host_bytes()?, &ref_rms_rope(&xkv, &skv, hk)) < 1e-4,
        "RotaryRmsPair K mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_grouped_shared_down() -> anyhow::Result<()> {
    let _ = metal_device()?;
    check_grouped_shared_down(true)
}

#[test]
fn grouped_shared_down_fuses_only_for_private_shared_output() -> anyhow::Result<()> {
    check_grouped_shared_down(false)
}

fn check_grouped_shared_down(run_metal: bool) -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, WeightRef, dequantize_packed::Format,
        quantized_grouped::PACKED_EXPERT_MLP_OP, static_shape,
    };

    let groups = 4usize;
    let selections = 2usize;
    let k = 256usize;
    let inter = 256usize;
    let width = 16usize;
    let streams = 4usize;
    let flat = streams * width;
    let sh_k = 512usize;

    let make_q4k_bank = |n_experts: usize, rows: usize, cols: usize, seed: usize| {
        let blocks_per_row = cols / 256;
        let mut out = vec![0_u8; n_experts * rows * blocks_per_row * 144];
        for (i, blk) in out.chunks_exact_mut(144).enumerate() {
            let d = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.25);
            let dm = 0.03125 * (1.0 + ((i + seed) % 2) as f32 * 0.5);
            blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(dm).to_bits().to_le_bytes());
            for (j, slot) in blk[4..16].iter_mut().enumerate() {
                *slot = ((i * 3 + (j + 4) + seed) % 13) as u8;
            }
            for (j, slot) in blk[16..144].iter_mut().enumerate() {
                *slot = (((i * 5 + (j + 16) * 7 + seed) % 251) & 0xff) as u8;
            }
        }
        out
    };
    let p_gate = make_q4k_bank(groups, inter, k, 1);
    let p_up = make_q4k_bank(groups, inter, k, 2);
    let p_down = make_q4k_bank(groups, width, inter, 3);
    let mut p_sh_down = vec![0_u8; width * (sh_k / 32) * 34];
    for (i, blk) in p_sh_down.chunks_exact_mut(34).enumerate() {
        let sc = 0.0625 * (1.0 + (i % 3) as f32 * 0.5);
        blk[..2].copy_from_slice(&half::f16::from_f32(sc).to_bits().to_le_bytes());
        for (j, q) in blk[2..].iter_mut().enumerate() {
            *q = ((((i * 5 + j * 3) % 15) as i8) - 7) as u8;
        }
    }

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let orig = g.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let wb_gates = g.create_value(DataType::Float32, static_shape([1, 1, streams]));
    let x_moe = g.create_value(DataType::Float32, static_shape([1, k]));
    let w_gate = g.create_value(DataType::Uint8, static_shape([p_gate.len()]));
    let w_up = g.create_value(DataType::Uint8, static_shape([p_up.len()]));
    let w_down = g.create_value(DataType::Uint8, static_shape([p_down.len()]));
    let routes = g.create_value(DataType::Int64, static_shape([1, selections]));
    let coeffs = g.create_value(DataType::Float32, static_shape([1, selections]));
    let x_sh = g.create_value(DataType::Float32, static_shape([1, 1, sh_k]));
    let w_sh = g.create_value(DataType::Uint8, static_shape([p_sh_down.len()]));
    let sc_gate = g.create_value(DataType::Float32, static_shape([1, 1, 1]));
    for id in [
        orig, wb_gates, x_moe, w_gate, w_up, w_down, routes, coeffs, x_sh, w_sh, sc_gate,
    ] {
        g.add_input(id);
    }

    let sh_3d = {
        let id = g.create_value(DataType::Int64, static_shape([3]));
        let bytes: Vec<u8> = [1_i64, 1, width as i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![3],
                bytes,
            ))),
        );
        id
    };

    let moe_2d = g.create_value(DataType::Float32, static_shape([1, width]));
    let moe_3d = g.create_value(DataType::Float32, static_shape([1, 1, width]));
    let sh_mm = g.create_value(DataType::Float32, static_shape([1, 1, width]));
    let sh_out = g.create_value(DataType::Float32, static_shape([1, 1, width]));
    let wb_out = g.create_value(DataType::Float32, static_shape([1, 1, flat]));

    let mut pg = Node::new(
        NodeId(0),
        PACKED_EXPERT_MLP_OP,
        vec![
            Some(x_moe),
            Some(w_gate),
            Some(routes),
            Some(w_up),
            Some(w_down),
            Some(coeffs),
        ],
        vec![moe_2d],
    );
    pg.set_domain(RUNTIME_DOMAIN);
    pg.version = Some(1);
    pg.attributes.insert(
        "format".into(),
        Attribute::String(Format::Q4K.name().into()),
    );
    pg.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![groups as i64, inter as i64, k as i64]),
    );
    pg.attributes.insert(
        "up_format".into(),
        Attribute::String(Format::Q4K.name().into()),
    );
    pg.attributes.insert(
        "down_format".into(),
        Attribute::String(Format::Q4K.name().into()),
    );
    pg.attributes.insert(
        "down_shape".into(),
        Attribute::Ints(vec![groups as i64, width as i64, inter as i64]),
    );
    pg.attributes.insert(
        "mixture_selections".into(),
        Attribute::Int(selections as i64),
    );
    g.insert_node(pg);
    g.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(moe_2d), Some(sh_3d)],
        vec![moe_3d],
    ));

    let mut sh_proj = Node::new(
        NodeId(2),
        nxrt_ir::packed_matmul::OP,
        vec![Some(x_sh), Some(w_sh)],
        vec![sh_mm],
    );
    sh_proj.set_domain(RUNTIME_DOMAIN);
    sh_proj.version = Some(1);
    sh_proj.attributes.insert(
        "format".into(),
        Attribute::String(Format::Q8_0.name().into()),
    );
    sh_proj.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![width as i64, sh_k as i64]),
    );
    g.insert_node(sh_proj);
    g.insert_node(Node::new(
        NodeId(3),
        "Mul",
        vec![Some(sh_mm), Some(sc_gate)],
        vec![sh_out],
    ));

    g.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let mut wb = Node::new(
        NodeId(4),
        crate::drift::stream_writeback::OP,
        vec![Some(orig), Some(moe_3d), Some(wb_gates), Some(sh_out)],
        vec![wb_out],
    );
    wb.set_domain(crate::drift::DRIFT_DOMAIN);
    wb.version = Some(1);
    wb.attributes.insert("order".into(), Attribute::Int(1));
    g.insert_node(wb);
    g.add_output(wb_out);

    let mut g_ref = g.clone();
    g_ref.add_output(sh_out);
    if !run_metal {
        let ports = |graph: &nxrt_ir::Graph| {
            super::record_shader_ports(|api| {
                crate::drift::graph::prepare(api, graph)?;
                Ok(())
            })
        };
        // Three shared inputs move into the down shader, leaving only
        // the combined block, residual and gates for writeback.
        let mut fused = ports(&g)?;
        let mut separate = ports(&g_ref)?;
        fused.sort_unstable();
        separate.sort_unstable();
        assert_eq!(fused, [(1, 2), (3, 1), (4, 1), (7, 1)]);
        assert_eq!(separate, [(1, 2), (3, 1), (4, 1), (4, 1), (4, 1)]);
        return Ok(());
    }

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &g)?;

    let orig_v: Vec<f32> = (0..flat)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.2)
        .collect();
    let wb_gates_v = [0.25_f32, 0.5, 0.75, 1.0];
    let x_moe_v: Vec<f32> = (0..k).map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.05).collect();
    let routes_v = [1_i64, 3];
    let coeffs_v = [0.6_f32, 0.4];
    let x_sh_v: Vec<f32> = (0..sh_k)
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.05)
        .collect();
    let sc_gate_v = [0.75_f32];
    let mut actual = vec![0.0_f32; flat];

    let kernel_ref = crate::drift::graph::prepare(backend.primitive_api.clone(), &g_ref)?;
    let mut expected = vec![0.0_f32; flat];
    let mut ref_sh_out = vec![0.0_f32; width];

    {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::DeviceId;
        let s_flat = [1, 1, flat];
        let st_flat = [flat as i64, flat as i64, 1];
        let s_str = [1, 1, streams];
        let st_str = [streams as i64, streams as i64, 1];
        let s_x = [1, k];
        let st_x = [k as i64, 1];
        let s_pg = [p_gate.len()];
        let s_pu = [p_up.len()];
        let s_pd = [p_down.len()];
        let s_sel = [1, selections];
        let st_sel = [selections as i64, 1];
        let s_shx = [1, 1, sh_k];
        let st_shx = [sh_k as i64, sh_k as i64, 1];
        let s_shw = [p_sh_down.len()];
        let s_w = [1, 1, width];
        let st_w = [width as i64, width as i64, 1];
        let views = [
            TensorView::new(
                DevicePtr(orig_v.as_ptr().cast()),
                DataType::Float32,
                &s_flat,
                &st_flat,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(wb_gates_v.as_ptr().cast()),
                DataType::Float32,
                &s_str,
                &st_str,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(x_moe_v.as_ptr().cast()),
                DataType::Float32,
                &s_x,
                &st_x,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_gate.as_ptr().cast()),
                DataType::Uint8,
                &s_pg,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_up.as_ptr().cast()),
                DataType::Uint8,
                &s_pu,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_down.as_ptr().cast()),
                DataType::Uint8,
                &s_pd,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(routes_v.as_ptr().cast()),
                DataType::Int64,
                &s_sel,
                &st_sel,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(coeffs_v.as_ptr().cast()),
                DataType::Float32,
                &s_sel,
                &st_sel,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(x_sh_v.as_ptr().cast()),
                DataType::Float32,
                &s_shx,
                &st_shx,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_sh_down.as_ptr().cast()),
                DataType::Uint8,
                &s_shw,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(sc_gate_v.as_ptr().cast()),
                DataType::Float32,
                &[1, 1, 1],
                &[1, 1, 1],
                DeviceId::cpu(),
            ),
        ];
        kernel.execute(
            &views,
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &s_flat,
                &st_flat,
                DeviceId::cpu(),
            )],
        )?;
        kernel_ref.execute(
            &views,
            &mut [
                TensorMut::new(
                    DevicePtrMut(expected.as_mut_ptr().cast()),
                    DataType::Float32,
                    &s_flat,
                    &st_flat,
                    DeviceId::cpu(),
                ),
                TensorMut::new(
                    DevicePtrMut(ref_sh_out.as_mut_ptr().cast()),
                    DataType::Float32,
                    &s_w,
                    &st_w,
                    DeviceId::cpu(),
                ),
            ],
        )?;
    }
    let max_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Fused grouped_shared_down mismatch vs unfused reference: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_sliced_permuted_gated_rms() -> anyhow::Result<()> {
    check_sliced_permuted_gated_rms(true, Some(metal_device()?))?;
    check_sliced_permuted_gated_rms(false, Some(metal_device()?))
}

#[test]
fn sliced_gated_rms_fuses_both_head_views() -> anyhow::Result<()> {
    check_sliced_permuted_gated_rms(true, None)?;
    check_sliced_permuted_gated_rms(false, None)
}

fn check_sliced_permuted_gated_rms(flatten: bool, device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, WeightRef, static_shape};

    let groups = 2usize;
    let channels = 3usize;
    let heads = groups * channels;
    let width = 8usize;
    let total = heads * width;
    let prefix = 16usize;
    let full = prefix + total;
    let eps = 1e-5_f32;

    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
    let scale = graph.create_value(DataType::Float32, static_shape([width]));
    let packed = graph.create_value(DataType::Float32, static_shape([1, 1, full]));
    for id in [x, scale, packed] {
        graph.add_input(id);
    }
    let c_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
        let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        id
    };
    let s_start = c_i64(&mut graph, &[prefix as i64]);
    let s_end = c_i64(&mut graph, &[full as i64]);
    let s_axis = c_i64(&mut graph, &[-1]);
    let sh_5d = c_i64(
        &mut graph,
        &[1, 1, groups as i64, channels as i64, width as i64],
    );
    let sh_flat = c_i64(&mut graph, &[1, 1, total as i64]);
    let sh_4d = c_i64(&mut graph, &[1, 1, heads as i64, width as i64]);

    let sliced = graph.create_value(DataType::Float32, static_shape([1, 1, total]));
    let v5d = graph.create_value(
        DataType::Float32,
        static_shape([1, 1, groups, channels, width]),
    );
    let tr = graph.create_value(
        DataType::Float32,
        static_shape([1, 1, channels, groups, width]),
    );
    let flat = graph.create_value(DataType::Float32, static_shape([1, 1, total]));
    let v4d = graph.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
    let sig = graph.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
    let rms = graph.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
    let out = graph.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
    graph.add_output(out);

    graph.insert_node(Node::new(
        NodeId(0),
        "Slice",
        vec![Some(packed), Some(s_start), Some(s_end), Some(s_axis)],
        vec![sliced],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(sliced), Some(sh_5d)],
        vec![v5d],
    ));
    let mut tnode = Node::new(NodeId(2), "Transpose", vec![Some(v5d)], vec![tr]);
    tnode
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
    graph.insert_node(tnode);
    let gate_input = if flatten {
        graph.insert_node(Node::new(
            NodeId(3),
            "Reshape",
            vec![Some(tr), Some(sh_flat)],
            vec![flat],
        ));
        flat
    } else {
        tr
    };
    graph.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(gate_input), Some(sh_4d)],
        vec![v4d],
    ));
    graph.insert_node(Node::new(NodeId(5), "Sigmoid", vec![Some(v4d)], vec![sig]));
    let mut rnode = Node::new(
        NodeId(6),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![rms],
    );
    rnode.attributes.insert("axis".into(), Attribute::Int(-1));
    rnode
        .attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    graph.insert_node(rnode);
    graph.insert_node(Node::new(
        NodeId(7),
        "Mul",
        vec![Some(rms), Some(sig)],
        vec![out],
    ));

    let Some(device) = device else {
        return super::assert_single_shader(&graph);
    };
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let x_vals: Vec<f32> = (0..total)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.1)
        .collect();
    let sc_vals: Vec<f32> = (0..width).map(|i| 0.5 + i as f32 * 0.1).collect();
    let packed_vals: Vec<f32> = (0..full)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.15)
        .collect();
    let x_buf = shared(&device, &x_vals)?;
    let sc_buf = shared(&device, &sc_vals)?;
    let pk_buf = shared(&device, &packed_vals)?;
    let mut out_buf = device.allocate(total * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            x_buf.span(0..total * 4)?,
            sc_buf.span(0..width * 4)?,
            pk_buf.span(0..full * 4)?,
        ],
        outputs: &[out_buf.span(0..total * 4)?],
    }])?;

    let mut expected = vec![0.0f32; total];
    for h in 0..heads {
        let row = &x_vals[h * width..(h + 1) * width];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let denom = (mean_sq + eps).sqrt();
        let src_h = (h % groups) * channels + (h / groups);
        for c in 0..width {
            let g = packed_vals[prefix + src_h * width + c];
            let s = 1.0 / (1.0 + (-g).exp());
            expected[h * width + c] = (row[c] / denom) * sc_vals[c] * s;
        }
    }
    assert!(
        max_abs_difference(out_buf.host_bytes()?, &expected) < 1e-5,
        "sliced permuted GatedRms mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_conv_la_gated_rms() -> anyhow::Result<()> {
    check_conv_la_gated_rms(false, Some(metal_device()?))?;
    check_conv_la_gated_rms(true, Some(metal_device()?))
}

#[test]
fn conv_la_gated_rms_fuses_folded_head_view() -> anyhow::Result<()> {
    check_conv_la_gated_rms(false, None)?;
    check_conv_la_gated_rms(true, None)
}

fn check_conv_la_gated_rms(permuted: bool, device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, WeightRef, static_shape};

    let qh = 2usize;
    let kh = 2usize;
    let sh = 4usize;
    let dk = 128usize;
    let dv = 128usize;
    let taps = 4usize;
    let history = 3usize;
    let q_ch = qh * dk;
    let k_ch = kh * dk;
    let v_ch = sh * dv;
    let total_ch = q_ch + k_ch + v_ch;
    let q_eps = 1e-6_f32;
    let k_eps = 1e-6_f32;
    let rms_eps = 1e-5_f32;
    let scale_val = 1.0_f32 / (dk as f32).sqrt();

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import("com.microsoft", 1);
    let c_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
        let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        id
    };
    let c_f32 = |g: &mut nxrt_ir::Graph, val: f32| {
        let id = g.create_value(DataType::Float32, static_shape([1]));
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1],
                val.to_le_bytes().to_vec(),
            ))),
        );
        id
    };

    let conv_x = g.create_value(DataType::Float32, static_shape([1, total_ch, 1]));
    let conv_w = g.create_value(DataType::Float32, static_shape([total_ch, 1, taps]));
    let conv_past = g.create_value(DataType::Float32, static_shape([1, total_ch, history]));
    let la_past = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let decay = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let beta = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let rms_scale = g.create_value(DataType::Float32, static_shape([dv]));
    let gate_shape = if permuted {
        static_shape([1, 1, 2, 2, dv])
    } else {
        static_shape([1, 1, sh, dv])
    };
    let gate = g.create_value(DataType::Float32, gate_shape);
    for id in [
        conv_x, conv_w, conv_past, la_past, decay, beta, rms_scale, gate,
    ] {
        g.add_input(id);
    }

    let conv_y = g.create_value(DataType::Float32, static_shape([1, total_ch, 1]));
    let conv_present = g.create_value(DataType::Float32, static_shape([1, total_ch, history]));
    let conv_tp = g.create_value(DataType::Float32, static_shape([1, 1, total_ch]));
    let q_sl = g.create_value(DataType::Float32, static_shape([1, 1, q_ch]));
    let k_sl = g.create_value(DataType::Float32, static_shape([1, 1, k_ch]));
    let v_sl = g.create_value(DataType::Float32, static_shape([1, 1, v_ch]));
    let q_4d = g.create_value(DataType::Float32, static_shape([1, 1, qh, dk]));
    let k_4d = g.create_value(DataType::Float32, static_shape([1, 1, kh, dk]));

    let mut conv = Node::new(
        NodeId(0),
        "CausalConvWithState",
        vec![Some(conv_x), Some(conv_w), None, Some(conv_past)],
        vec![conv_y, conv_present],
    );
    conv.attributes
        .insert("activation".into(), Attribute::String("silu".into()));
    g.insert_node(conv);
    let mut tp = Node::new(NodeId(1), "Transpose", vec![Some(conv_y)], vec![conv_tp]);
    tp.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    g.insert_node(tp);

    let ax_m1 = c_i64(&mut g, &[-1]);
    let s0_a = c_i64(&mut g, &[0]);
    let s0_b = c_i64(&mut g, &[q_ch as i64]);
    let s1_b = c_i64(&mut g, &[(q_ch + k_ch) as i64]);
    let s2_b = c_i64(&mut g, &[total_ch as i64]);
    g.insert_node(Node::new(
        NodeId(2),
        "Slice",
        vec![Some(conv_tp), Some(s0_a), Some(s0_b), Some(ax_m1)],
        vec![q_sl],
    ));
    g.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(conv_tp), Some(s0_b), Some(s1_b), Some(ax_m1)],
        vec![k_sl],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Slice",
        vec![Some(conv_tp), Some(s1_b), Some(s2_b), Some(ax_m1)],
        vec![v_sl],
    ));

    let sh_q4 = c_i64(&mut g, &[1, 1, qh as i64, dk as i64]);
    let sh_k4 = c_i64(&mut g, &[1, 1, kh as i64, dk as i64]);
    g.insert_node(Node::new(
        NodeId(5),
        "Reshape",
        vec![Some(q_sl), Some(sh_q4)],
        vec![q_4d],
    ));
    g.insert_node(Node::new(
        NodeId(6),
        "Reshape",
        vec![Some(k_sl), Some(sh_k4)],
        vec![k_4d],
    ));

    // L2 normalization on Q and K + reshape back to 3D for LinearAttention.
    let mut next_id = 7u32;
    let mut add_l2 = |src: nxrt_ir::ValueId, heads: usize, eps: f32| -> nxrt_ir::ValueId {
        let sq = g.create_value(DataType::Float32, static_shape([1, 1, heads, dk]));
        let red = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1]));
        let shft = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1]));
        let rt = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1]));
        let div = g.create_value(DataType::Float32, static_shape([1, 1, heads, dk]));
        let flat = g.create_value(DataType::Float32, static_shape([1, 1, heads * dk]));
        let eps_v = c_f32(&mut g, eps);
        let sh_3 = c_i64(&mut g, &[1, 1, (heads * dk) as i64]);
        g.insert_node(Node::new(
            NodeId(next_id),
            "Mul",
            vec![Some(src), Some(src)],
            vec![sq],
        ));
        next_id += 1;
        let mut r = Node::new(
            NodeId(next_id),
            "ReduceSum",
            vec![Some(sq), Some(ax_m1)],
            vec![red],
        );
        r.attributes.insert("keepdims".into(), Attribute::Int(1));
        g.insert_node(r);
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Add",
            vec![Some(red), Some(eps_v)],
            vec![shft],
        ));
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Sqrt",
            vec![Some(shft)],
            vec![rt],
        ));
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Div",
            vec![Some(src), Some(rt)],
            vec![div],
        ));
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Reshape",
            vec![Some(div), Some(sh_3)],
            vec![flat],
        ));
        next_id += 1;
        flat
    };
    let q_norm = add_l2(q_4d, qh, q_eps);
    let k_norm = add_l2(k_4d, kh, k_eps);

    let la_out = g.create_value(DataType::Float32, static_shape([1, 1, v_ch]));
    let la_present = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let la_4d = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let normed = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sig_g = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let out = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sh_la4 = c_i64(&mut g, &[1, 1, sh as i64, dv as i64]);

    let mut la = Node::new(
        NodeId(next_id),
        "LinearAttention",
        vec![
            Some(q_norm),
            Some(k_norm),
            Some(v_sl),
            Some(la_past),
            Some(decay),
            Some(beta),
        ],
        vec![la_out, la_present],
    );
    la.set_domain("com.microsoft");
    la.version = Some(1);
    la.attributes
        .insert("q_num_heads".into(), Attribute::Int(qh as i64));
    la.attributes
        .insert("kv_num_heads".into(), Attribute::Int(sh as i64));
    la.attributes.insert(
        "update_rule".into(),
        Attribute::String("gated_delta".into()),
    );
    la.attributes
        .insert("scale".into(), Attribute::Float(scale_val));
    g.insert_node(la);
    next_id += 1;
    g.insert_node(Node::new(
        NodeId(next_id),
        "Reshape",
        vec![Some(la_out), Some(sh_la4)],
        vec![la_4d],
    ));
    next_id += 1;
    let mut rms = Node::new(
        NodeId(next_id),
        "RMSNormalization",
        vec![Some(la_4d), Some(rms_scale)],
        vec![normed],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(rms_eps));
    g.insert_node(rms);
    next_id += 1;
    let gate = if permuted {
        let tr = g.create_value(DataType::Float32, static_shape([1, 1, 2, 2, dv]));
        let view = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
        let mut tp = Node::new(NodeId(next_id), "Transpose", vec![Some(gate)], vec![tr]);
        tp.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
        g.insert_node(tp);
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Reshape",
            vec![Some(tr), Some(sh_la4)],
            vec![view],
        ));
        next_id += 1;
        view
    } else {
        gate
    };
    g.insert_node(Node::new(
        NodeId(next_id),
        "Sigmoid",
        vec![Some(gate)],
        vec![sig_g],
    ));
    next_id += 1;
    g.insert_node(Node::new(
        NodeId(next_id),
        "Mul",
        vec![Some(normed), Some(sig_g)],
        vec![out],
    ));
    g.add_output(out);
    g.add_output(la_present);
    g.add_output(conv_present);

    let Some(device) = device else {
        return super::assert_single_shader(&g);
    };
    let exec = crate::drift::graph::compile(&device, &g)?;
    let cxv: Vec<f32> = (0..total_ch)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.08)
        .collect();
    let cwv: Vec<f32> = (0..total_ch * taps)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.05)
        .collect();
    let cpv: Vec<f32> = (0..total_ch * history)
        .map(|i| ((i * 11 % 17) as f32 - 8.0) * 0.06)
        .collect();
    let lpv: Vec<f32> = (0..sh * dk * dv)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.03)
        .collect();
    let decv = vec![-0.2_f32, -0.4, -0.1, -0.3];
    let betv = vec![0.3_f32, 0.5, 0.7, 0.4];
    let rscv: Vec<f32> = (0..dv).map(|i| 0.5 + (i % 16) as f32 * 0.04).collect();
    let gv: Vec<f32> = (0..sh * dv)
        .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.15)
        .collect();

    let b_cx = shared(&device, &cxv)?;
    let b_cw = shared(&device, &cwv)?;
    let b_cp = shared(&device, &cpv)?;
    let b_lp = shared(&device, &lpv)?;
    let b_d = shared(&device, &decv)?;
    let b_b = shared(&device, &betv)?;
    let b_r = shared(&device, &rscv)?;
    let b_g = shared(&device, &gv)?;
    let mut o_out = device.allocate(sh * dv * 4, true)?;
    let mut o_lpres = device.allocate(sh * dk * dv * 4, true)?;
    let mut o_cpres = device.allocate(total_ch * history * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            b_cx.span(0..cxv.len() * 4)?,
            b_cw.span(0..cwv.len() * 4)?,
            b_cp.span(0..cpv.len() * 4)?,
            b_lp.span(0..lpv.len() * 4)?,
            b_d.span(0..decv.len() * 4)?,
            b_b.span(0..betv.len() * 4)?,
            b_r.span(0..rscv.len() * 4)?,
            b_g.span(0..gv.len() * 4)?,
        ],
        outputs: &[
            o_out.span(0..sh * dv * 4)?,
            o_lpres.span(0..sh * dk * dv * 4)?,
            o_cpres.span(0..total_ch * history * 4)?,
        ],
    }])?;

    // CPU reference for CausalConv+SiLU+L2 -> LinearAttention+GatedRms.
    let mut conv_out = vec![0.0_f32; total_ch];
    let mut exp_cpres = vec![0.0_f32; total_ch * history];
    for c in 0..total_ch {
        let h0 = cpv[c * history];
        let h1 = cpv[c * history + 1];
        let h2 = cpv[c * history + 2];
        let cur = cxv[c];
        exp_cpres[c * history] = h1;
        exp_cpres[c * history + 1] = h2;
        exp_cpres[c * history + 2] = cur;
        let w = &cwv[c * taps..(c + 1) * taps];
        let sum = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
        conv_out[c] = sum / (1.0 + (-sum).exp());
    }
    let mut qv = conv_out[..q_ch].to_vec();
    for h in 0..qh {
        let sl = &mut qv[h * dk..(h + 1) * dk];
        let denom = (sl.iter().map(|v| v * v).sum::<f32>() + q_eps).sqrt();
        for v in sl {
            *v /= denom;
        }
    }
    let mut kv = conv_out[q_ch..q_ch + k_ch].to_vec();
    for h in 0..kh {
        let sl = &mut kv[h * dk..(h + 1) * dk];
        let denom = (sl.iter().map(|v| v * v).sum::<f32>() + k_eps).sqrt();
        for v in sl {
            *v /= denom;
        }
    }
    let vv = &conv_out[q_ch + k_ch..];
    let mut exp_out = vec![0.0_f32; sh * dv];
    let mut exp_lpres = vec![0.0_f32; sh * dk * dv];
    for h in 0..sh {
        let kh_i = h / (sh / kh);
        let qh_i = h / (sh / qh);
        let factor = decv[h].exp();
        let mut ret = vec![0.0_f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let s = lpv[(h * dk + i) * dv + j] * factor;
                ret[j] += s * kv[kh_i * dk + i];
            }
        }
        let mut raw = vec![0.0_f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let upd = (vv[h * dv + j] - ret[j]) * betv[h];
                let ns = lpv[(h * dk + i) * dv + j] * factor + upd * kv[kh_i * dk + i];
                exp_lpres[(h * dk + i) * dv + j] = ns;
                raw[j] += ns * qv[qh_i * dk + i];
            }
        }
        let mut sq = 0.0_f32;
        for v_j in &mut raw {
            *v_j *= scale_val;
            sq += *v_j * *v_j;
        }
        let rms_v = (sq / dv as f32 + rms_eps).sqrt();
        for j in 0..dv {
            let gate_head = if permuted { (h % 2) * 2 + h / 2 } else { h };
            let sig = 1.0 / (1.0 + (-gv[gate_head * dv + j]).exp());
            exp_out[h * dv + j] = (raw[j] / rms_v) * rscv[j] * sig;
        }
    }

    assert!(
        max_abs_difference(o_cpres.host_bytes()?, &exp_cpres) < 1e-6,
        "conv_present mismatch"
    );
    assert!(
        max_abs_difference(o_lpres.host_bytes()?, &exp_lpres) < 1e-5,
        "la_present mismatch"
    );
    assert!(
        max_abs_difference(o_out.host_bytes()?, &exp_out) < 1e-4,
        "conv+LA+GatedRms output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_router_packed_grouped() -> anyhow::Result<()> {
    check_router_packed_grouped(Some(metal_device()?))
}

#[test]
fn topk_router_fuses_into_q4k_experts_only_for_private_routes() -> anyhow::Result<()> {
    check_router_packed_grouped(None)
}

fn check_router_packed_grouped(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, TensorData, WeightRef,
        dequantize_packed::Format, static_shape,
    };
    use std::sync::Arc;

    let experts = 128usize;
    let top_k = 4usize;
    let hidden = 256usize;
    let inter = 256usize;
    let (q4k_w, q4k_b) = Format::Q4K.block();
    let gate_bytes = experts * inter * (hidden / q4k_w) * q4k_b;
    let down_bytes = experts * hidden * (inter / q4k_w) * q4k_b;

    let build_graph = || {
        let mut g = ir();
        g.set_opset_import(String::new(), 29);
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = g.create_value(DataType::Float32, static_shape([1, hidden]));
        let scores = g.create_value(DataType::Float32, static_shape([1, experts]));
        let w_gate = g.create_value(DataType::Uint8, static_shape([gate_bytes]));
        let w_up = g.create_value(DataType::Uint8, static_shape([gate_bytes]));
        let w_down = g.create_value(DataType::Uint8, static_shape([down_bytes]));
        for id in [x, scores, w_gate, w_up, w_down] {
            g.add_input(id);
        }

        let probs = g.create_value(DataType::Float32, static_shape([1, experts]));
        let selected = g.create_value(DataType::Float32, static_shape([1, top_k]));
        let indices = g.create_value(DataType::Int64, static_shape([1, top_k]));
        let sum = g.create_value(DataType::Float32, static_shape([1, 1]));
        let denom = g.create_value(DataType::Float32, static_shape([1, 1]));
        let weights = g.create_value(DataType::Float32, static_shape([1, top_k]));
        let out = g.create_value(DataType::Float32, static_shape([1, hidden]));

        let mut constant = |dtype, dims: Vec<usize>, data: Vec<u8>| {
            let v = g.create_value(dtype, static_shape(dims.iter().copied()));
            g.set_initializer(
                v,
                WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data))),
            );
            v
        };
        let k_val = constant(
            DataType::Int64,
            vec![1],
            (top_k as i64).to_le_bytes().to_vec(),
        );
        let axis = constant(DataType::Int64, vec![1], 1_i64.to_le_bytes().to_vec());
        let floor = constant(DataType::Float32, vec![], 1e-20_f32.to_le_bytes().to_vec());

        g.insert_node(Node::new(
            NodeId(0),
            "Softmax",
            vec![Some(scores)],
            vec![probs],
        ));
        g.insert_node(Node::new(
            NodeId(1),
            "TopK",
            vec![Some(probs), Some(k_val)],
            vec![selected, indices],
        ));
        let mut rsum = Node::new(
            NodeId(2),
            "ReduceSum",
            vec![Some(selected), Some(axis)],
            vec![sum],
        );
        rsum.attributes.insert("keepdims".into(), Attribute::Int(1));
        g.insert_node(rsum);
        g.insert_node(Node::new(
            NodeId(3),
            "Clip",
            vec![Some(sum), Some(floor)],
            vec![denom],
        ));
        g.insert_node(Node::new(
            NodeId(4),
            "Div",
            vec![Some(selected), Some(denom)],
            vec![weights],
        ));

        let mut pg = Node::new(
            NodeId(5),
            nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
            vec![
                Some(x),
                Some(w_gate),
                Some(indices),
                Some(w_up),
                Some(w_down),
                Some(weights),
            ],
            vec![out],
        );
        pg.set_domain(RUNTIME_DOMAIN);
        pg.version = Some(1);
        pg.attributes
            .insert("format".into(), Attribute::String("gguf:q4_k".into()));
        pg.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![experts as i64, inter as i64, hidden as i64]),
        );
        pg.attributes
            .insert("up_format".into(), Attribute::String("gguf:q4_k".into()));
        pg.attributes.insert(
            "up_shape".into(),
            Attribute::Ints(vec![experts as i64, inter as i64, hidden as i64]),
        );
        pg.attributes
            .insert("down_format".into(), Attribute::String("gguf:q4_k".into()));
        pg.attributes.insert(
            "down_shape".into(),
            Attribute::Ints(vec![experts as i64, hidden as i64, inter as i64]),
        );
        pg.attributes
            .insert("mixture_selections".into(), Attribute::Int(top_k as i64));
        g.insert_node(pg);
        g.add_output(out);
        (g, weights, indices)
    };

    let (g_fused, weights, indices) = build_graph();
    let mut g_ref = g_fused.clone();
    g_ref.add_output(weights);
    let Some(device) = device else {
        let ports = |graph: &nxrt_ir::Graph| {
            super::record_shader_ports(|api| {
                let device = Device::open_device(api, 0)?;
                crate::drift::graph::compile(&device, graph)?;
                Ok(())
            })
        };
        // The gate/up shader also emits weights and indices for the down mixture.
        assert_eq!(ports(&g_fused)?, [(4, 3), (4, 1)]);
        // Either public route output must keep the standalone router.
        let separate = [(1, 2), (4, 1), (4, 1)];
        assert_eq!(ports(&g_ref)?, separate);
        let mut export_indices = g_fused;
        export_indices.add_output(indices);
        assert_eq!(ports(&export_indices)?, separate);
        return Ok(());
    };
    let exe_fused = crate::drift::graph::compile(&device, &g_fused)?;
    let exe_ref = crate::drift::graph::compile(&device, &g_ref)?;

    let xv: Vec<f32> = (0..hidden)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let sv: Vec<f32> = (0..experts)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.04)
        .collect();
    let make_q4k = |total_bytes: usize, seed: usize| -> Vec<u8> {
        let mut buf = vec![0u8; total_bytes];
        for (bi, blk) in buf.chunks_exact_mut(q4k_b).enumerate() {
            for (li, byte) in blk.iter_mut().enumerate() {
                *byte = ((bi * 29 + li * 17 + seed) % 251) as u8;
            }
            blk[..2].copy_from_slice(&0x2c00u16.to_le_bytes()); // small finite f16 scale
            blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
        }
        buf
    };
    let wg_bytes = make_q4k(gate_bytes, 3);
    let wu_bytes = make_q4k(gate_bytes, 11);
    let wd_bytes = make_q4k(down_bytes, 23);

    let b_x = shared(&device, &xv)?;
    let b_s = shared(&device, &sv)?;
    let mut b_wg = device.allocate(gate_bytes, true)?;
    b_wg.host_bytes()?.copy_from_slice(&wg_bytes);
    let mut b_wu = device.allocate(gate_bytes, true)?;
    b_wu.host_bytes()?.copy_from_slice(&wu_bytes);
    let mut b_wd = device.allocate(down_bytes, true)?;
    b_wd.host_bytes()?.copy_from_slice(&wd_bytes);

    let mut out_fused = device.allocate(hidden * 4, true)?;
    let mut out_ref = device.allocate(hidden * 4, true)?;
    let out_w = device.allocate(top_k * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exe_fused,
        inputs: &[
            b_x.span(0..hidden * 4)?,
            b_s.span(0..experts * 4)?,
            b_wg.span(0..gate_bytes)?,
            b_wu.span(0..gate_bytes)?,
            b_wd.span(0..down_bytes)?,
        ],
        outputs: &[out_fused.span(0..hidden * 4)?],
    }])?;
    device.execute(&[Dispatch {
        executable: &exe_ref,
        inputs: &[
            b_x.span(0..hidden * 4)?,
            b_s.span(0..experts * 4)?,
            b_wg.span(0..gate_bytes)?,
            b_wu.span(0..gate_bytes)?,
            b_wd.span(0..down_bytes)?,
        ],
        outputs: &[out_ref.span(0..hidden * 4)?, out_w.span(0..top_k * 4)?],
    }])?;
    let ref_vals: Vec<f32> = out_ref
        .host_bytes()?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let diff = max_abs_difference(out_fused.host_bytes()?, &ref_vals);
    assert_eq!(
        diff, 0.0,
        "fused router+packed_grouped must be bit-exact to unfused (diff={diff})"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_rebinds_flat_shared_input() -> anyhow::Result<()> {
    use crate::drift::builder::Unary;

    let device = metal_device()?;
    let elements = 16_384;
    let bytes = elements * size_of::<f32>();
    let mut builder = device.builder()?;
    let input = builder.input(Tensor::new([1, 1, 1, elements as i32], Scalar::F32)?)?;
    let negative = builder.unary(Unary::Neg, &input)?;
    let executable = builder.compile(&[negative])?;
    let first = shared(&device, &vec![7.; elements])?;
    let second = shared(&device, &vec![-3.; elements])?;
    let mut output = device.allocate(bytes, true)?;
    for (input, expected) in [(&first, -7.), (&second, 3.), (&first, -7.)] {
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[input.span(0..bytes)?],
            outputs: &[output.span(0..bytes)?],
        }])?;
        assert_eq!(
            max_abs_difference(output.host_bytes()?, &vec![expected; elements]),
            0.
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_host_plane_packing_preserves_rows_and_channel_tails() -> anyhow::Result<()> {
    let device = metal_device()?;
    // Swap H and W to make every row and channel observable. The last two
    // cases exercise the batched fallback and the large input staging path.
    for (scalar, batch, channels) in [
        (Scalar::F32, 1, 1),
        (Scalar::I32, 1, 6),
        (Scalar::F32, 1, 11),
        (Scalar::F32, 1, 128),
        (Scalar::F32, 2, 7),
        (Scalar::F32, 1, 1024),
    ] {
        let (height, width) = (3, 7);
        let mut builder = device.builder()?;
        let input = builder.input(Tensor::new([batch, height, width, channels], scalar)?)?;
        let output = builder.transpose(&input, [0, 2, 1, 3])?;
        let executable = builder.compile(&[output])?;
        let count = (batch * height * width * channels) as usize;
        let mut values = vec![vec![0.; count], vec![0.; count]];
        for sign in [1., -1.] {
            for (i, x) in values[0].iter_mut().enumerate() {
                *x = sign * (i + 1) as f32;
            }
            host_run(&executable, &mut values, &[0], &[1])?;
            for b in 0..batch {
                for y in 0..height {
                    for x in 0..width {
                        let src = ((b * height + y) * width + x) * channels;
                        let dst = ((b * width + x) * height + y) * channels;
                        assert_eq!(
                            &values[1][dst as usize..(dst + channels) as usize],
                            &values[0][src as usize..(src + channels) as usize]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_whole_graph_groups_index_statuses() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let tensor = Tensor::new([1; 4], Scalar::F32)?;
    let slots = (0..17).collect::<Vec<_>>();
    let flags = slots
        .iter()
        .map(|_| builder.input(tensor))
        .collect::<crate::drift::Result<Vec<_>>>()?;
    // Force multiple groups and a one-flag remainder independently of the GPU.
    let result = crate::drift::graph::combine_index_status(&mut builder, flags, 5)?
        .expect("the graph produces an index status");
    let executable = builder.compile(&[result])?;
    let mut words = vec![vec![0.0]; 18];
    host_run(&executable, &mut words, &slots, &[17])?;
    assert_eq!(words[17], [0.0]);
    for invalid in [0, 4, 16] {
        words[invalid][0] = 1.0;
        host_run(&executable, &mut words, &slots, &[17])?;
        assert_eq!(words[17], [1.0]);
        words[invalid][0] = 0.0;
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_transpose_reads_pending_row_view() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let input = builder.input(Tensor::new([1, 1, 2, 6], Scalar::F32)?)?;
    let view = builder.reshape(&input, [1, 2, 2, 3])?;
    let output = builder.transpose(&view, [0, 1, 3, 2])?;
    let executable = builder.compile(&[output])?;
    let mut words = vec![(0..12).map(|word| word as f32).collect(), vec![0.; 12]];
    host_run(&executable, &mut words, &[0], &[1])?;
    assert_eq!(words[1], [0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_visibility_bitmap_handles_duplicate_invalid_and_padded_ranks() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let indices = builder.input(Tensor::new([1, 1, 2, 14], Scalar::I32)?)?;
    let output = crate::drift::visibility::emit(
        &mut builder,
        &indices,
        Tensor::new([1, 1, 2, 35], Scalar::I32)?,
    )?;
    let executable = builder.compile(&[output])?;
    let ranks = [
        0_i64,
        31,
        32,
        34,
        34,
        -1,
        (1 << 32) + 2, // First row
        -1,
        -5,
        35,
        i64::MAX,
        i64::MIN,
        36,
        99, // Second row
    ];
    let indices = ranks
        .into_iter()
        .flat_map(|index| {
            [
                f32::from_bits(index as u32),
                f32::from_bits((index >> 32) as u32),
            ]
        })
        .collect();
    let mut values = vec![indices, vec![0.0; 70]];
    host_run(&executable, &mut values, &[0], &[1])?;
    let present: Vec<_> = values[1]
        .iter()
        .enumerate()
        .filter_map(|(position, mask)| (mask.to_bits() != 0).then_some(position))
        .collect();
    assert_eq!(present, [0, 31, 32, 34]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_visibility_publishes_last_visible_block() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    if !builder.supports_x_workgroup(128)? {
        return Ok(());
    }
    let indices = builder.input(Tensor::new([1, 1, 1, 10], Scalar::I32)?)?;
    let (mask, limit) = crate::drift::visibility::emit_mask(
        &mut builder,
        &indices,
        Tensor::new([1, 1, 1, 4096], Scalar::I32)?,
        true,
    )?;
    let executable = builder.compile(&[mask, limit.expect("visibility limit")])?;
    for (ranks, expected) in [
        ([0_i64, 33, 33, 4096, -1], 9),
        ([0, 33, 4095, 4096, (1 << 32) + 1], 1024),
        ([-1, -1, -1, -1, -1], 0),
    ] {
        let ranks = ranks
            .into_iter()
            .flat_map(|index| {
                [
                    f32::from_bits(index as u32),
                    f32::from_bits((index >> 32) as u32),
                ]
            })
            .collect();
        let mut values = vec![ranks, vec![0.; 4096], vec![0.]];
        host_run(&executable, &mut values, &[0], &[1, 2])?;
        assert_eq!(values[2][0].to_bits(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_broadcast_matmul_reads_packed_f16_rows() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let left = builder.input(Tensor::new([1, 2, 3, 16], Scalar::F32)?)?;
    let right = builder.input(Tensor::new([1, 1, 1, 72], Scalar::I32)?)?;
    let descriptor = Tensor::new([1, 2, 3, 9], Scalar::F32)?;
    let output = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        descriptor,
        false,
        false,
        None,
    )?;
    let activated = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        descriptor,
        true,
        false,
        None,
    )?;
    let reduced = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        Tensor::new([1, 1, 2, 9], Scalar::F32)?,
        true,
        true,
        None,
    )?;
    let mask = builder.input(Tensor::new([1, 1, 2, 9], Scalar::I32)?)?;
    let masked = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        Tensor::new([1, 1, 2, 9], Scalar::F32)?,
        true,
        true,
        Some((&mask, 2.)),
    )?;
    let executable = builder.compile(&[output, activated, reduced, masked])?;
    let queries: Vec<f32> = (0..96).map(|index| (index % 13) as f32 - 6.).collect();
    let keys: Vec<_> = (0..144)
        .map(|index| {
            [
                (0x3c00_u16, 1.),
                (0x4000, 2.),
                (0xbc00, -1.),
                (0x3800, 0.5),
                (0, 0.),
            ][(3 * index + index / 16) % 5]
        })
        .collect();
    let packed = keys
        .chunks_exact(2)
        .map(|pair| f32::from_bits(u32::from(pair[0].0) | (u32::from(pair[1].0) << 16)))
        .collect();
    let expected: Vec<f32> = queries
        .chunks_exact(16)
        .flat_map(|query| {
            keys.chunks_exact(16)
                .map(move |key| query.iter().zip(key).map(|(x, (_, y))| x * y).sum::<f32>())
        })
        .collect();
    let mask: Vec<_> = (0..18).map(|index| index < 9 && index % 3 != 1).collect();
    let mask_bits = mask
        .iter()
        .map(|&active| f32::from_bits(u32::from(active)))
        .collect();
    let mut values = vec![
        queries,
        packed,
        mask_bits,
        vec![0.; 54],
        vec![0.; 54],
        vec![0.; 18],
        vec![0.; 18],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3, 4, 5, 6])?;
    assert_eq!(values[3], expected);
    let activated: Vec<_> = expected.into_iter().map(|x| x.max(0.)).collect();
    assert_eq!(values[4], activated);
    let reduced: Vec<_> = activated
        .chunks_exact(27)
        .flat_map(|query| (0..9).map(move |key| query[key] + query[9 + key] + query[18 + key]))
        .collect();
    assert_eq!(values[5], reduced);
    let masked: Vec<_> = reduced
        .into_iter()
        .zip(mask)
        .map(|(score, active)| {
            if active {
                score / 2.
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    assert_eq!(values[6], masked);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_attention_reads_packed_f16_cache() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    let query = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    let key = graph.create_value(DataType::Float16, static_shape([1, 1, 2, 8]));
    let value = graph.create_value(DataType::Float16, static_shape([1, 1, 2, 8]));
    let widened = [key, value].map(|source| {
        let out = graph.create_value(DataType::Float32, static_shape([1, 1, 2, 8]));
        let mut cast = Node::new(
            NodeId(graph.nodes().len() as u32),
            "Cast",
            vec![Some(source)],
            vec![out],
        );
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        out
    });
    let output = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    for input in [query, key, value] {
        graph.add_input(input);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(2),
        "Attention",
        vec![Some(query), Some(widened[0]), Some(widened[1])],
        vec![output],
    ));
    let packed = [0x4000_3c00, 0x4400_4200, 0xc000_bc00, 0xc400_c200].map(f32::from_bits);
    let mut inputs_and_output = vec![vec![0.; 8], vec![0.; 8], packed.repeat(2), vec![0.; 8]];
    let executable = crate::drift::graph::compile(&device, &graph)?;
    host_run(&executable, &mut inputs_and_output, &[0, 1, 2], &[3])?;
    assert_eq!(inputs_and_output[3], [1., 2., 3., 4., -1., -2., -3., -4.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_packed_half_scatter_preserves_cache_words() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};

    let device = metal_device()?;
    let mut builder = device.builder()?;
    let cache = Tensor::new([1, 1, 1, 24], Scalar::I32)?;
    let inputs = [
        builder.input(cache)?,
        builder.input(Tensor::new([1, 1, 1, 2], Scalar::I32)?)?,
        builder.input(Tensor::new([1, 1, 1, 8], Scalar::I32)?)?,
    ];
    let float_updates = builder.input(Tensor::new([1, 1, 1, 16], Scalar::F32)?)?;
    let mut scatter = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    let (output, status) = crate::scatter::emit_checked(
        &mut builder,
        &scatter,
        18,
        &inputs,
        &[vec![1, 2, 3, 8], vec![1, 1, 1, 1], vec![1, 2, 1, 8]],
        DataType::Float16,
        cache,
        true,
        false,
    )?;
    let (fused, _) = crate::scatter::emit_checked(
        &mut builder,
        &scatter,
        18,
        &[inputs[0].clone(), inputs[1].clone(), float_updates],
        &[vec![1, 2, 3, 8], vec![1, 1, 1, 1], vec![1, 2, 1, 8]],
        DataType::Float16,
        cache,
        false,
        true,
    )?;
    let executable = builder.compile(&[
        output,
        status.expect("checked scatter reports status"),
        fused,
    ])?;
    let mut values = vec![
        vec![f32::from_bits(0x3c00_8000); 24],
        vec![f32::from_bits(u32::MAX); 2],
        (0..8)
            .map(|word| f32::from_bits(0x4200_4000 + word))
            .collect(),
        (0..8)
            .flat_map(|word| [2. + word as f32 / 512. + 1. / 2048., 3.])
            .collect(),
        vec![0.; 24],
        vec![0.],
        vec![0.; 24],
    ];
    host_run(&executable, &mut values, &[0, 1, 2, 3], &[4, 5, 6])?;
    let mut expected = values[0].clone();
    expected[8..12].copy_from_slice(&values[2][..4]);
    expected[20..24].copy_from_slice(&values[2][4..]);
    assert_eq!(values[4], expected);
    assert_eq!(values[5], [0.]);
    assert_eq!(values[6], expected);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_scalar_scatter_updates_each_row_and_checks_signed_index() -> anyhow::Result<()> {
    check_scalar_scatter(false)?;
    check_scalar_scatter(true)
}

fn check_scalar_scatter(add: bool) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};

    let device = metal_device()?;
    let mut builder = device.builder()?;
    let data = Tensor::new([1, 2, 3, 4], Scalar::F32)?;
    let inputs = [
        builder.input(data)?,
        builder.input(Tensor::new([1, 1, 1, 2], Scalar::I32)?)?,
        builder.input(Tensor::new([1, 2, 1, 4], Scalar::F32)?)?,
    ];
    let mut scatter = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    if add {
        scatter
            .attributes
            .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    }
    let (updated, status) = crate::scatter::emit_checked(
        &mut builder,
        &scatter,
        18,
        &inputs,
        &[vec![1, 2, 3, 4], vec![1, 1, 1, 1], vec![1, 2, 1, 4]],
        DataType::Float32,
        data,
        true,
        false,
    )?;
    let executable =
        builder.compile(&[updated, status.expect("checked scatter reports status")])?;
    let mut values = vec![
        vec![5.0; 24],
        vec![f32::from_bits(u32::MAX); 2],
        vec![1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0],
        vec![0.0; 24],
        vec![0.0],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3, 4])?;
    let mut expected = values[0].clone();
    for (index, update) in (8..12).chain(20..24).zip(&values[2]) {
        let destination = &mut expected[index];
        *destination = if add { *destination + *update } else { *update };
    }
    assert_eq!(values[3], expected);
    assert_eq!(values[4], [0.0]);

    values[1] = vec![0.0, f32::from_bits(1)];
    host_run(&executable, &mut values, &[0, 1, 2], &[3, 4])?;
    assert_eq!(values[3], values[0]);
    assert_eq!(values[4], [1.0]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_static_fill_preserves_signed_words_and_batch_geometry() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let shape = [2_i64, 3, 2, 3];
    let literal = -4_294_967_293_i64;
    let shape_id = graph.create_value(DataType::Int64, static_shape([4]));
    graph.set_initializer(
        shape_id,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![4],
                shape
                    .iter()
                    .flat_map(|extent| extent.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    for (id, dtype) in [(0, DataType::Int64), (1, DataType::Float32)] {
        let output = graph.create_value(dtype, static_shape(shape.map(|extent| extent as usize)));
        let mut node = Node::new(
            NodeId(id),
            "ConstantOfShape",
            vec![Some(shape_id)],
            vec![output],
        );
        if dtype == DataType::Int64 {
            node.attributes.insert(
                "value".into(),
                Attribute::Tensor(TensorData::from_raw(
                    dtype,
                    vec![1],
                    literal.to_le_bytes().to_vec(),
                )),
            );
        }
        graph.insert_node(node);
        graph.add_output(output);
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let low = literal as u32;
    let high = (literal >> 32) as u32;
    let mut values = vec![vec![0.0; 72], vec![1.0; 36]];
    host_run(&executable, &mut values, &[], &[0, 1])?;
    assert!(
        values[0]
            .chunks_exact(2)
            .all(|words| { [words[0].to_bits(), words[1].to_bits()] == [low, high] })
    );
    assert_eq!(values[1], vec![0.0; 36]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_packed_expert_mixture_preserves_token_routes() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};
    use nxrt_ir::{RUNTIME_DOMAIN, quantized_grouped::PACKED_EXPERT_MLP_OP};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut bank = vec![0_u8; 2 * 256 * 144];
    for (row, block) in bank.chunks_exact_mut(144).enumerate() {
        block[..2].copy_from_slice(&[0, 0x3c]);
        block[4] = 1;
        block[16] = if row < 256 { 1 } else { 2 };
    }
    let mut activation = [0_f32; 512];
    activation[0] = 1.;
    activation[256] = 2.;
    let routes = [0_i64, 1, 1, 0];
    let coefficients = [0.25_f32, 0.75, 0.125, 0.875];
    let run = |tokens: usize, first: usize| -> anyhow::Result<Vec<f32>> {
        let mut graph = ir();
        graph.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = graph.create_value(DataType::Float32, static_shape([tokens, 256]));
        let gate = graph.create_value(DataType::Uint8, static_shape([bank.len()]));
        let indices = graph.create_value(DataType::Int64, static_shape([tokens, 2]));
        let up = graph.create_value(DataType::Uint8, static_shape([bank.len()]));
        let down = graph.create_value(DataType::Uint8, static_shape([bank.len()]));
        let weights = graph.create_value(DataType::Float32, static_shape([tokens, 2]));
        let output = graph.create_value(DataType::Float32, static_shape([tokens, 256]));
        let ids = [x, gate, indices, up, down, weights];
        for id in ids {
            graph.add_input(id);
        }
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            PACKED_EXPERT_MLP_OP,
            ids.map(Some).to_vec(),
            vec![output],
        );
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        for name in ["format", "up_format", "down_format"] {
            let format = nxrt_ir::dequantize_packed::Format::Q4K.name();
            node.attributes
                .insert(name.into(), Attribute::String(format.into()));
        }
        for name in ["shape", "down_shape"] {
            node.attributes
                .insert(name.into(), Attribute::Ints(vec![2, 256, 256]));
        }
        node.attributes
            .insert("mixture_selections".into(), Attribute::Int(2));
        graph.insert_node(node);
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

        let activations = [tokens, 256];
        let selections = [tokens, 2];
        let bytes = [bank.len()];
        let cpu = DeviceId::cpu();
        let bank_view = || {
            TensorView::new(
                DevicePtr(bank.as_ptr().cast()),
                DataType::Uint8,
                &bytes,
                &[1],
                cpu,
            )
        };
        let inputs = [
            TensorView::new(
                DevicePtr(activation[first * 256..].as_ptr().cast()),
                DataType::Float32,
                &activations,
                &[256, 1],
                cpu,
            ),
            bank_view(),
            TensorView::new(
                DevicePtr(routes[first * 2..].as_ptr().cast()),
                DataType::Int64,
                &selections,
                &[2, 1],
                cpu,
            ),
            bank_view(),
            bank_view(),
            TensorView::new(
                DevicePtr(coefficients[first * 2..].as_ptr().cast()),
                DataType::Float32,
                &selections,
                &[2, 1],
                cpu,
            ),
        ];
        let mut result = vec![0_f32; tokens * 256];
        kernel.execute(
            &inputs,
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &activations,
                &[256, 1],
                cpu,
            )],
        )?;
        Ok(result)
    };
    let batched = run(2, 0)?;
    assert!(batched[0] > 0. && batched[0] != batched[256]);
    for (row, batched) in batched.chunks_exact(256).enumerate() {
        assert_eq!(batched, run(1, row)?);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_stream_tail_preserves_shared_projection() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, TensorData, WeightRef,
        dequantize_packed::Format,
        packed_matmul::{HALF_OP, OP},
        static_shape,
    };

    let device = metal_device()?;
    let x = shared(&device, &[1.0; 256])?;
    let residual = shared(&device, &[1.0, 2.0, 3.0, 4.0, 0.5, -2.0, 1.0, -4.0])?;
    for dtype in [DataType::BFloat16, DataType::Float16, DataType::Uint8] {
        let mut graph = ir();
        graph.set_opset_import(RUNTIME_DOMAIN, 1);
        let activation = graph.create_value(DataType::Float32, static_shape([1, 256]));
        let q8 = dtype == DataType::Uint8;
        let weight_dims = if q8 { vec![8 * 8 * 34] } else { vec![8, 256] };
        let weights = graph.create_value(dtype, static_shape(weight_dims));
        let streams = graph.create_value(DataType::Float32, static_shape([1, 8]));
        for input in [activation, weights, streams] {
            graph.add_input(input);
        }
        let projected = graph.create_value(DataType::Float32, static_shape([1, 8]));
        let gate = graph.create_value(DataType::Float32, static_shape([1, 8]));
        let product = graph.create_value(DataType::Float32, static_shape([1, 8]));
        let grouped = graph.create_value(DataType::Float32, static_shape([1, 2, 4]));
        let output = graph.create_value(DataType::Float32, static_shape([1, 4]));
        let mut constant = |data: &[i64]| {
            let shape = vec![data.len()];
            let id = graph.create_value(DataType::Int64, static_shape(shape.iter().copied()));
            let bytes = data.iter().copied().flat_map(i64::to_le_bytes).collect();
            graph.set_initializer(
                id,
                WeightRef::Inline(TensorData::from_raw(DataType::Int64, shape, bytes).into()),
            );
            id
        };
        let reshape = constant(&[0, 2, 4]);
        let axes = constant(&[-2]);
        let mut node = Node::new(
            NodeId(0),
            if q8 { OP } else { HALF_OP },
            vec![Some(activation), Some(weights)],
            vec![projected],
        );
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![8, 256]));
        if q8 {
            node.attributes.insert(
                "format".into(),
                Attribute::String(Format::Q8_0.name().into()),
            );
        } else {
            node.attributes
                .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
        }
        graph.insert_node(node);
        graph.insert_node(Node::new(
            NodeId(1),
            "Sigmoid",
            vec![Some(projected)],
            vec![gate],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "Mul",
            vec![Some(gate), Some(streams)],
            vec![product],
        ));
        graph.insert_node(Node::new(
            NodeId(3),
            "Reshape",
            vec![Some(product), Some(reshape)],
            vec![grouped],
        ));
        let mut mean = Node::new(
            NodeId(4),
            "ReduceMean",
            vec![Some(grouped), Some(axes)],
            vec![output],
        );
        mean.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(mean);
        graph.add_output(output);

        let weights_bytes: Vec<u8> = (0..8)
            .flat_map(|column| {
                let w = (column as f32 - 3.0) / 256.0;
                if q8 {
                    let mut block = [((column - 3) as i8) as u8; 34];
                    block[..2]
                        .copy_from_slice(&half::f16::from_f32(1.0 / 256.0).to_bits().to_le_bytes());
                    return block.repeat(8);
                }
                let bits = if dtype == DataType::BFloat16 {
                    half::bf16::from_f32(w).to_bits()
                } else {
                    half::f16::from_f32(w).to_bits()
                };
                bits.to_le_bytes().repeat(256)
            })
            .collect();
        let mut weights = device.allocate(weights_bytes.len(), true)?;
        weights.host_bytes()?.copy_from_slice(&weights_bytes);
        let mut y = device.allocate(16, true)?;
        let mut projection = device.allocate(32, true)?;
        let stream_values = [1.0, 2.0, 3.0, 4.0, 0.5, -2.0, 1.0, -4.0];
        let sigmoid = |column: usize| 1.0 / (1.0 + (3.0 - column as f32).exp());
        let expected: Vec<_> = (0..4)
            .map(|i| (stream_values[i] * sigmoid(i) + stream_values[i + 4] * sigmoid(i + 4)) / 2.0)
            .collect();

        for shared in [false, true] {
            if shared {
                graph.add_output(projected);
            }
            let session = nxrt_ir::pattern::MatchSession::new(&graph)?;
            let matches = crate::drift::stream_writeback::projection_tail(
                &graph,
                &session,
                graph.node(NodeId(4)),
            )
            .is_some();
            assert_eq!(matches, !shared);
            let executable = crate::drift::graph::compile(&device, &graph)?;
            let mut outputs = vec![y.span(0..16)?];
            if shared {
                outputs.push(projection.span(0..32)?);
            }
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[
                    x.span(0..1024)?,
                    weights.span(0..weights_bytes.len())?,
                    residual.span(0..32)?,
                ],
                outputs: &outputs,
            }])?;
            assert!(max_abs_difference(y.host_bytes()?, &expected) < 1e-5);
            if shared {
                let expected_projection: Vec<_> = (0..8).map(|i| i as f32 - 3.0).collect();
                assert_eq!(
                    max_abs_difference(projection.host_bytes()?, &expected_projection),
                    0.0
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_gated_rms_matches_observable_intermediate() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let shape = static_shape([1, 1, 2, 128]);
    let x = graph.create_value(DataType::Float32, shape.clone());
    let scale = graph.create_value(DataType::Float32, static_shape([128]));
    let gate = graph.create_value(DataType::Float32, shape.clone());
    let normalized = graph.create_value(DataType::Float32, shape.clone());
    let activation = graph.create_value(DataType::Float32, shape.clone());
    let output = graph.create_value(DataType::Float32, shape);
    for input in [x, scale, gate] {
        graph.add_input(input);
    }
    for (id, op, inputs, output) in [
        (0, "RMSNormalization", vec![x, scale], normalized),
        (1, "Sigmoid", vec![gate], activation),
        (2, "Mul", vec![normalized, activation], output),
    ] {
        graph.insert_node(Node::new(
            NodeId(id),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        ));
    }
    graph.add_output(output);
    let fused = crate::drift::graph::compile(&device, &graph)?;
    graph.add_output(normalized);
    let reference = crate::drift::graph::compile(&device, &graph)?;

    let mut values = vec![
        (0..256).map(|i| (i % 23) as f32 / 13.0 - 0.8).collect(),
        (0..128).map(|i| 0.5 + (i % 7) as f32 / 11.0).collect(),
        (0..256).map(|i| (i % 61) as f32 / 9.0 - 4.0).collect(),
        vec![0.0; 256],
        vec![0.0; 256],
        vec![0.0; 256],
    ];
    host_run(&fused, &mut values, &[0, 1, 2], &[3])?;
    host_run(&reference, &mut values, &[0, 1, 2], &[4, 5])?;
    assert_eq!(values[3], values[4]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_orders_shared_and_reused_intermediates() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let shape = static_shape([4, 4]);
    let input = graph.create_value(DataType::Float32, shape.clone());
    let permutation = graph.create_value(DataType::Float32, shape.clone());
    graph.add_input(input);
    graph.add_input(permutation);

    let mut a = input;
    let mut b = input;
    let mut node = 0;
    for i in 0..143 {
        let next = graph.create_value(DataType::Float32, shape.clone());
        let branch = if i % 3 == 0 { &mut b } else { &mut a };
        graph.insert_node(Op::MatMul.node(node, vec![*branch, permutation], next));
        *branch = next;
        node += 1;
    }
    let output = graph.create_value(DataType::Float32, shape);
    graph.insert_node(Op::Add.node(node, vec![a, b], output));
    graph.add_output(output);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        (0..16).map(|i| i as f32).collect(),
        vec![
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        vec![0.0; 16],
    ];
    host_run(&executable, &mut values, &[0, 1], &[2])?;
    // The 48-step branch returns its input. The 95-step branch shifts
    // the first three columns twice.
    let expected: Vec<_> = values[0]
        .chunks_exact(4)
        .flat_map(|row| {
            [
                row[0] + row[1],
                row[1] + row[2],
                row[2] + row[0],
                2.0 * row[3],
            ]
        })
        .collect();
    assert_eq!(values[2], expected);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_flat_rms_matches_observable_grouped_norm() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_value(DataType::Float32, static_shape([1, 256]));
    let scale = graph.create_value(DataType::Float32, static_shape([2, 128]));
    let groups = graph.create_value(DataType::Float32, static_shape([1, 2, 128]));
    let norm = graph.create_value(DataType::Float32, static_shape([1, 2, 128]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 256]));
    for input in [x, scale] {
        graph.add_input(input);
    }
    let mut shape = |dims: &[i64]| {
        let value = graph.create_value(DataType::Int64, static_shape([dims.len()]));
        let data = dims.iter().flat_map(|dim| dim.to_le_bytes()).collect();
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![dims.len()],
                data,
            ))),
        );
        value
    };
    let grouped_shape = shape(&[1, 2, 128]);
    let flat_shape = shape(&[1, 256]);
    for (id, op, inputs, output) in [
        (0, "Reshape", [x, grouped_shape], groups),
        (1, "RMSNormalization", [groups, scale], norm),
        (2, "Reshape", [norm, flat_shape], output),
    ] {
        let mut node = Node::new(
            NodeId(id),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        );
        if op == "RMSNormalization" {
            node.attributes.insert("axis".into(), Attribute::Int(-1));
        }
        graph.insert_node(node);
    }
    graph.add_output(output);
    let fused = crate::drift::graph::compile(&device, &graph)?;
    graph.add_output(norm);
    let reference = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        (0..256).map(|i| (i % 23) as f32 / 13.0 - 0.8).collect(),
        (0..256).map(|i| 0.5 + (i % 7) as f32 / 11.0).collect(),
        vec![0.0; 256],
        vec![0.0; 256],
        vec![0.0; 256],
    ];
    host_run(&fused, &mut values, &[0, 1], &[2])?;
    host_run(&reference, &mut values, &[0, 1], &[3, 4])?;
    for (&actual, &expected) in values[2].iter().zip(&values[3]) {
        assert!((actual - expected).abs() <= 2e-6 * (1.0 + expected.abs()));
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_pairs_stream_projection_slices() -> anyhow::Result<()> {
    check_projection_slices(Some(metal_device()?))
}

#[test]
fn stream_fuses_complementary_projection_slices() -> anyhow::Result<()> {
    check_projection_slices(None)
}

fn check_projection_slices(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::graph_rewrite::OptimizationPass;
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let input = graph.create_value(DataType::Float32, static_shape([12]));
    graph.add_input(input);
    let mut constant = |dtype, dims: Vec<usize>, bytes| {
        let id = graph.create_value(dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, bytes))),
        );
        id
    };
    let zero = constant(DataType::Int64, vec![1], 0i64.to_le_bytes().to_vec());
    let eight = constant(DataType::Int64, vec![1], 8i64.to_le_bytes().to_vec());
    let twelve = constant(DataType::Int64, vec![1], 12i64.to_le_bytes().to_vec());
    let axis = constant(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec());
    let divisor = constant(DataType::Float32, vec![], 4f32.to_le_bytes().to_vec());
    let multiplier = constant(DataType::Float32, vec![], 2f32.to_le_bytes().to_vec());
    let low = graph.create_value(DataType::Float32, static_shape([8]));
    let low_scaled = graph.create_value(DataType::Float32, static_shape([8]));
    let activated = graph.create_value(DataType::Float32, static_shape([8]));
    let high = graph.create_value(DataType::Float32, static_shape([4]));
    let high_scaled = graph.create_value(DataType::Float32, static_shape([4]));
    let sig = graph.create_value(DataType::Float32, static_shape([4]));
    let gate = graph.create_value(DataType::Float32, static_shape([4]));
    for (i, (op, inputs, output)) in [
        ("Slice", vec![input, zero, eight, axis], low),
        ("Div", vec![low, divisor], low_scaled),
        ("Swish", vec![low_scaled], activated),
        ("Slice", vec![input, eight, twelve, axis], high),
        ("Div", vec![high, divisor], high_scaled),
        ("Sigmoid", vec![high_scaled], sig),
        ("Mul", vec![sig, multiplier], gate),
    ]
    .into_iter()
    .enumerate()
    {
        graph.insert_node(Node::new(
            NodeId(i as u32),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        ));
    }
    graph.add_output(activated);
    graph.add_output(gate);
    let pass = crate::drift::stream_writeback::FuseProjectionSlices;
    let replacements = pass.closed_replacements(&graph)?;
    assert_eq!(replacements.len(), 1);
    assert_eq!(
        replacements[0].replacement.domain(),
        crate::drift::DRIFT_DOMAIN
    );
    assert_eq!(
        replacements[0].replacement.op_type,
        crate::drift::stream_writeback::PROJECTION_SLICES_OP
    );
    assert_eq!(
        replacements[0]
            .replacement
            .output_values()
            .collect::<Vec<_>>(),
        [activated, gate]
    );
    let mut observable = graph.clone();
    observable.add_output(low);
    assert!(pass.closed_replacements(&observable)?.is_empty());
    let Some(device) = device else {
        return super::assert_single_shader(&graph);
    };
    let fused = crate::drift::graph::compile(&device, &graph)?;
    let reference = crate::drift::graph::compile(&device, &observable)?;
    let mut values = vec![
        (0..12).map(|i| (i as f32 - 5.0) * 0.71).collect(),
        vec![0.0; 8],
        vec![0.0; 4],
        vec![0.0; 8],
        vec![0.0; 4],
        vec![0.0; 8],
    ];
    host_run(&fused, &mut values, &[0], &[1, 2])?;
    host_run(&reference, &mut values, &[0], &[3, 4, 5])?;
    for (&actual, &expected) in values[1]
        .iter()
        .chain(&values[2])
        .zip(values[3].iter().chain(&values[4]))
    {
        assert!((actual - expected).abs() <= 2e-6 * (1.0 + expected.abs()));
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_flat_tail_state_reuse_and_reset() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let past = graph.create_value(DataType::Float32, static_shape([1, 4, 256]));
    let next = graph.create_value(DataType::Float32, static_shape([1, 1, 256]));
    let joined = graph.create_value(DataType::Float32, static_shape([1, 5, 256]));
    let present = graph.create_value(DataType::Float32, static_shape([1, 4, 256]));
    graph
        .value_mut(past)
        .set_name(Some("past_state.0.tail".into()));
    graph
        .value_mut(present)
        .set_name(Some("present_state.0.tail".into()));
    graph.add_input(past);
    graph.add_input(next);
    graph.add_output(present);
    let mut cat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(next)],
        vec![joined],
    );
    cat.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(cat);
    let mut constant = |n: i64| {
        let id = graph.create_value(DataType::Int64, static_shape([1]));
        let data = TensorData::from_raw(DataType::Int64, vec![1], n.to_le_bytes().to_vec());
        graph.set_initializer(id, WeightRef::Inline(data.into()));
        Some(id)
    };
    let slice_inputs = vec![Some(joined), constant(1), constant(5), constant(1)];
    graph.insert_node(Node::new(NodeId(1), "Slice", slice_inputs, vec![present]));
    let left = crate::drift::graph::compile(&device, &graph)?;
    let right = crate::drift::graph::compile(&device, &graph)?;
    assert_eq!(left.inputs[0].shape(), [1, 1, 1, 1024]);
    assert_eq!(left.outputs[0].shape(), [1, 1, 1, 1024]);

    let step = |exec: &Executable, past: Vec<f32>, row: Vec<f32>| -> anyhow::Result<Vec<f32>> {
        let mut expected = past[256..].to_vec();
        expected.extend_from_slice(&row);
        let mut io = vec![past, row, vec![0.; 1024]];
        host_run(exec, &mut io, &[0, 1], &[2])?;
        let output = io.pop().unwrap();
        assert_eq!(output, expected);
        Ok(output)
    };
    let seed: Vec<_> = (0..1024).map(|i| i as f32).collect();
    let row: Vec<_> = (1024..1280).map(|i| i as f32).collect();
    let first = step(&left, seed.clone(), row.clone())?;
    step(&right, vec![-1.; 1024], vec![-2.; 256])?;
    step(&left, first.clone(), vec![17.; 256])?;
    assert_eq!(step(&left, seed, row)?, first);
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_prologue_fusions() -> anyhow::Result<()> {
    let device = metal_device()?;
    check_ngram_hash(Some(&device))?;
    check_ngram_gate_and_residual(Some(&device))
}

#[test]
fn ngram_hash_fuses_history_and_indices() -> anyhow::Result<()> {
    check_ngram_hash(None)
}

#[test]
fn ngram_gate_and_residual_each_fuse_with_grouped_rms() -> anyhow::Result<()> {
    check_ngram_gate_and_residual(None)
}

fn prologue_ports(graph: &nxrt_ir::Graph) -> anyhow::Result<Vec<(usize, usize)>> {
    super::record_shader_ports(|api| {
        let device = Device::open_device(api, 0)?;
        crate::drift::graph::compile(&device, graph)?;
        Ok(())
    })
}

fn check_ngram_hash(device: Option<&Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    // FusedNgramHash: single-token NGramLookup INT64 history shift + EOS mask + XOR + floor Mod + Add.
    let eos = 151645_i64;
    let mults = [1_000_003_i64, 2_000_003_i64, 3_000_017_i64];
    let vocab = [97_i64, 101, 103, 107, 109, 113, 127, 131];
    let offsets = [0_i64, 97, 198, 301, 408, 517, 630, 757];
    let mut g_ng = ir();
    g_ng.set_opset_import(String::new(), 29);
    let past_toks = g_ng.create_value(DataType::Int64, static_shape([1, 2]));
    let tok_ids = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
    g_ng.add_input(past_toks);
    g_ng.add_input(tok_ids);
    let add_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64], dims: Vec<usize>| {
        let id = g.create_value(DataType::Int64, static_shape(dims.iter().copied()));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, dims, bytes).into()),
        );
        id
    };
    let hist = g_ng.create_value(DataType::Int64, static_shape([1, 3]));
    let mut cat_h = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past_toks), Some(tok_ids)],
        vec![hist],
    );
    cat_h.attributes.insert("axis".into(), Attribute::Int(1));
    g_ng.insert_node(cat_h);

    let q_sh = g_ng.create_value(DataType::Int64, static_shape([2]));
    let h_sh = g_ng.create_value(DataType::Int64, static_shape([2]));
    g_ng.insert_node(Node::new(
        NodeId(1),
        "Shape",
        vec![Some(tok_ids)],
        vec![q_sh],
    ));
    g_ng.insert_node(Node::new(
        NodeId(2),
        "Shape",
        vec![Some(past_toks)],
        vec![h_sh],
    ));

    let c_neg2 = add_i64(&mut g_ng, &[-2], vec![1]);
    let c_max = add_i64(&mut g_ng, &[i64::MAX], vec![1]);
    let c_ax1 = add_i64(&mut g_ng, &[1], vec![1]);
    let pres_sl = g_ng.create_value(DataType::Int64, static_shape([1, 2]));
    let pres_out = g_ng.create_value(DataType::Int64, static_shape([1, 2]));
    g_ng.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(hist), Some(c_neg2), Some(c_max), Some(c_ax1)],
        vec![pres_sl],
    ));
    g_ng.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(pres_sl), Some(h_sh)],
        vec![pres_out],
    ));

    let c_eos = add_i64(&mut g_ng, &[eos], vec![]);
    let mut nid = 5_u32;
    let mut shifts = vec![tok_ids];
    let mut prev_valid = None;
    for shift in 1..=2_i64 {
        let cs = add_i64(&mut g_ng, &[2 - shift], vec![1]);
        let ce = add_i64(&mut g_ng, &[-shift], vec![1]);
        let sl = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let pr = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let eq = g_ng.create_value(DataType::Bool, static_shape([1, 1]));
        let neq = g_ng.create_value(DataType::Bool, static_shape([1, 1]));
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Slice",
            vec![Some(hist), Some(cs), Some(ce), Some(c_ax1)],
            vec![sl],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Reshape",
            vec![Some(sl), Some(q_sh)],
            vec![pr],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Equal",
            vec![Some(pr), Some(c_eos)],
            vec![eq],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(NodeId(nid), "Not", vec![Some(eq)], vec![neq]));
        nid += 1;
        let cur_v = if let Some(pv) = prev_valid {
            let av = g_ng.create_value(DataType::Bool, static_shape([1, 1]));
            g_ng.insert_node(Node::new(
                NodeId(nid),
                "And",
                vec![Some(pv), Some(neq)],
                vec![av],
            ));
            nid += 1;
            av
        } else {
            neq
        };
        let shv = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Where",
            vec![Some(cur_v), Some(pr), Some(c_eos)],
            vec![shv],
        ));
        nid += 1;
        prev_valid = Some(cur_v);
        shifts.push(shv);
    }
    let cm0 = add_i64(&mut g_ng, &[mults[0]], vec![]);
    let mut mixed = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
    g_ng.insert_node(Node::new(
        NodeId(nid),
        "Mul",
        vec![Some(shifts[0]), Some(cm0)],
        vec![mixed],
    ));
    nid += 1;
    let c_ax_neg1 = add_i64(&mut g_ng, &[-1], vec![1]);
    let mut blocks = Vec::new();
    for ord in 1..=2usize {
        let cm = add_i64(&mut g_ng, &[mults[ord]], vec![]);
        let prod = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let next_m = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let unsq = g_ng.create_value(DataType::Int64, static_shape([1, 1, 1]));
        let rem = g_ng.create_value(DataType::Int64, static_shape([1, 1, 4]));
        let blk = g_ng.create_value(DataType::Int64, static_shape([1, 1, 4]));
        let cv = add_i64(&mut g_ng, &vocab[(ord - 1) * 4..ord * 4], vec![4]);
        let co = add_i64(&mut g_ng, &offsets[(ord - 1) * 4..ord * 4], vec![4]);
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Mul",
            vec![Some(shifts[ord]), Some(cm)],
            vec![prod],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "BitwiseXor",
            vec![Some(mixed), Some(prod)],
            vec![next_m],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Unsqueeze",
            vec![Some(next_m), Some(c_ax_neg1)],
            vec![unsq],
        ));
        nid += 1;
        let mut mn = Node::new(NodeId(nid), "Mod", vec![Some(unsq), Some(cv)], vec![rem]);
        mn.attributes.insert("fmod".into(), Attribute::Int(0));
        g_ng.insert_node(mn);
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Add",
            vec![Some(rem), Some(co)],
            vec![blk],
        ));
        nid += 1;
        mixed = next_m;
        blocks.push(Some(blk));
    }
    let idx_out = g_ng.create_value(DataType::Int64, static_shape([1, 1, 8]));
    let mut cat_i = Node::new(NodeId(nid), "Concat", blocks, vec![idx_out]);
    cat_i.attributes.insert("axis".into(), Attribute::Int(-1));
    g_ng.insert_node(cat_i);
    g_ng.add_output(pres_out);
    g_ng.add_output(idx_out);

    let Some(device) = device else {
        assert_eq!(prologue_ports(&g_ng)?, [(2, 2)]);
        return Ok(());
    };
    let exec_ng = crate::drift::graph::compile(device, &g_ng)?;
    for (past_vals, tok_val) in [
        ([100_i64, 200], 300_i64),
        ([eos, 42], 999_i64),
        ([7, eos], -5_i64),
    ] {
        let mut bp = device.allocate(16, true)?;
        let mut bt = device.allocate(8, true)?;
        let mut op = device.allocate(16, true)?;
        let mut oi = device.allocate(64, true)?;
        bp.host_bytes()?.copy_from_slice(
            &past_vals
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bt.host_bytes()?.copy_from_slice(&tok_val.to_le_bytes());
        device.execute(&[Dispatch {
            executable: &exec_ng,
            inputs: &[bp.span(0..16)?, bt.span(0..8)?],
            outputs: &[op.span(0..16)?, oi.span(0..64)?],
        }])?;
        let got_pres: Vec<i64> = op
            .host_bytes()?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let got_idx: Vec<i64> = oi
            .host_bytes()?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(got_pres, vec![past_vals[1], tok_val]);
        let s1_ok = past_vals[1] != eos;
        let s2_ok = s1_ok && past_vals[0] != eos;
        let sh = [
            tok_val,
            if s1_ok { past_vals[1] } else { eos },
            if s2_ok { past_vals[0] } else { eos },
        ];
        let m1 = sh[0].wrapping_mul(mults[0]) ^ sh[1].wrapping_mul(mults[1]);
        let m2 = m1 ^ sh[2].wrapping_mul(mults[2]);
        let exp_idx: Vec<i64> = (0..8)
            .map(|i| (if i < 4 { m1 } else { m2 }).rem_euclid(vocab[i]) + offsets[i])
            .collect();
        assert_eq!(
            got_idx, exp_idx,
            "FusedNgramHash mismatch for past={past_vals:?} tok={tok_val}"
        );
    }

    Ok(())
}

fn check_ngram_gate_and_residual(device: Option<&Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let (streams, width, eps) = (4usize, 16usize, 1e-6_f32);
    let flat = streams * width;
    let mut gg = ir();
    gg.set_opset_import(String::new(), 29);
    let k_raw = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let q_norm = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let vals_in = gg.create_value(DataType::Float32, static_shape([1, 1, width]));
    let hyper = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let conv_out = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let sc_k = gg.create_value(DataType::Float32, static_shape([streams, width]));
    let sc_c = gg.create_value(DataType::Float32, static_shape([streams, width]));
    let sc_0 = gg.create_value(DataType::Float32, static_shape([streams, width]));
    for id in [k_raw, q_norm, vals_in, hyper, conv_out, sc_k, sc_c, sc_0] {
        gg.add_input(id);
    }
    let add_f32 = |g: &mut nxrt_ir::Graph, v: f32| {
        let id = g.create_value(DataType::Float32, static_shape([1]));
        g.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![1], v.to_le_bytes().to_vec()).into(),
            ),
        );
        id
    };
    let sh_4d = add_i64(&mut gg, &[1, 1, streams as i64, width as i64]);
    let sh_3d = add_i64(&mut gg, &[1, 1, flat as i64]);
    let ax_neg1 = add_i64(&mut gg, &[-1]);
    let ax_neg2 = add_i64(&mut gg, &[-2]);
    let c_div = add_f32(&mut gg, (width as f32).sqrt());
    let c_flr = add_f32(&mut gg, 1e-6_f32);
    let mut id = 0_u32;
    let flat_rms = |g: &mut nxrt_ir::Graph, id: &mut u32, inp, sc| {
        let exp = g.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
        let nrm = g.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
        let out = g.create_value(DataType::Float32, static_shape([1, 1, flat]));
        g.insert_node(Node::new(
            NodeId(*id),
            "Reshape",
            vec![Some(inp), Some(sh_4d)],
            vec![exp],
        ));
        *id += 1;
        let mut rn = Node::new(
            NodeId(*id),
            "RMSNormalization",
            vec![Some(exp), Some(sc)],
            vec![nrm],
        );
        rn.attributes.insert("axis".into(), Attribute::Int(-1));
        rn.attributes
            .insert("epsilon".into(), Attribute::Float(eps));
        g.insert_node(rn);
        *id += 1;
        g.insert_node(Node::new(
            NodeId(*id),
            "Reshape",
            vec![Some(nrm), Some(sh_3d)],
            vec![out],
        ));
        *id += 1;
        out
    };
    let k_nrm = flat_rms(&mut gg, &mut id, k_raw, sc_k);
    let k4 = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let q4 = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    gg.insert_node(Node::new(
        NodeId(id),
        "Reshape",
        vec![Some(k_nrm), Some(sh_4d)],
        vec![k4],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Reshape",
        vec![Some(q_norm), Some(sh_4d)],
        vec![q4],
    ));
    id += 1;
    let dp = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let ds = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let dd = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let sg = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let ab = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let bd = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let rt = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let sr = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let gt = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let vu = gg.create_value(DataType::Float32, static_shape([1, 1, 1, width]));
    let r4 = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let raw = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    gg.insert_node(Node::new(
        NodeId(id),
        "Mul",
        vec![Some(k4), Some(q4)],
        vec![dp],
    ));
    id += 1;
    let mut rs = Node::new(
        NodeId(id),
        "ReduceSum",
        vec![Some(dp), Some(ax_neg1)],
        vec![ds],
    );
    rs.attributes.insert("keepdims".into(), Attribute::Int(1));
    gg.insert_node(rs);
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Div",
        vec![Some(ds), Some(c_div)],
        vec![dd],
    ));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Sign", vec![Some(dd)], vec![sg]));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Abs", vec![Some(dd)], vec![ab]));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Max",
        vec![Some(ab), Some(c_flr)],
        vec![bd],
    ));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Sqrt", vec![Some(bd)], vec![rt]));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Mul",
        vec![Some(rt), Some(sg)],
        vec![sr],
    ));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Sigmoid", vec![Some(sr)], vec![gt]));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Unsqueeze",
        vec![Some(vals_in), Some(ax_neg2)],
        vec![vu],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Mul",
        vec![Some(gt), Some(vu)],
        vec![r4],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Reshape",
        vec![Some(r4), Some(sh_3d)],
        vec![raw],
    ));
    id += 1;
    let norm_c = flat_rms(&mut gg, &mut id, raw, sc_c);
    let additive = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let hyper_out = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    gg.insert_node(Node::new(
        NodeId(id),
        "Add",
        vec![Some(raw), Some(conv_out)],
        vec![additive],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Add",
        vec![Some(hyper), Some(additive)],
        vec![hyper_out],
    ));
    id += 1;
    let norm_0 = flat_rms(&mut gg, &mut id, hyper_out, sc_0);
    gg.add_output(norm_c);
    gg.add_output(hyper_out);
    gg.add_output(norm_0);

    let Some(device) = device else {
        // The gate writes raw and normalized values. The residual consumes
        // the raw value and writes both the sum and its normalization.
        assert_eq!(prologue_ports(&gg)?, [(5, 2), (4, 2)]);
        return Ok(());
    };
    let exec_g = crate::drift::graph::compile(device, &gg)?;
    let v_k: Vec<f32> = (0..flat)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.2)
        .collect();
    let v_q: Vec<f32> = (0..flat)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.15)
        .collect();
    let v_v: Vec<f32> = (0..width)
        .map(|i| ((i * 3 % 13) as f32 - 6.0) * 0.25)
        .collect();
    let v_h: Vec<f32> = (0..flat)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.1)
        .collect();
    let v_cv: Vec<f32> = (0..flat)
        .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.12)
        .collect();
    let v_sk: Vec<f32> = (0..flat).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
    let v_sc: Vec<f32> = (0..flat).map(|i| 0.6 + (i % 7) as f32 * 0.08).collect();
    let v_s0: Vec<f32> = (0..flat).map(|i| 0.7 + (i % 3) as f32 * 0.15).collect();
    let (bk, bq, bv, bh, bcv, bsk, bsc, bs0) = (
        shared(device, &v_k)?,
        shared(device, &v_q)?,
        shared(device, &v_v)?,
        shared(device, &v_h)?,
        shared(device, &v_cv)?,
        shared(device, &v_sk)?,
        shared(device, &v_sc)?,
        shared(device, &v_s0)?,
    );
    let mut o_nc = device.allocate(flat * 4, true)?;
    let mut o_ho = device.allocate(flat * 4, true)?;
    let mut o_n0 = device.allocate(flat * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_g,
        inputs: &[
            bk.span(0..flat * 4)?,
            bq.span(0..flat * 4)?,
            bv.span(0..width * 4)?,
            bh.span(0..flat * 4)?,
            bcv.span(0..flat * 4)?,
            bsk.span(0..flat * 4)?,
            bsc.span(0..flat * 4)?,
            bs0.span(0..flat * 4)?,
        ],
        outputs: &[
            o_nc.span(0..flat * 4)?,
            o_ho.span(0..flat * 4)?,
            o_n0.span(0..flat * 4)?,
        ],
    }])?;

    let mut exp_nc = vec![0.0f32; flat];
    let mut exp_ho = vec![0.0f32; flat];
    let mut exp_n0 = vec![0.0f32; flat];
    for s in 0..streams {
        let base = s * width;
        let rk = (v_k[base..base + width].iter().map(|x| x * x).sum::<f32>() / width as f32 + eps)
            .sqrt();
        let dot: f32 = (0..width)
            .map(|j| ((v_k[base + j] / rk) * v_sk[base + j]) * v_q[base + j])
            .sum();
        let sc = dot / (width as f32).sqrt();
        let sgn = if sc > 0.0 {
            1.0
        } else if sc < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = 1.0 / (1.0 + (-(sc.abs().max(1e-6_f32).sqrt() * sgn)).exp());
        let raw_s: Vec<f32> = (0..width).map(|j| gate * v_v[j]).collect();
        let rc = (raw_s.iter().map(|x| x * x).sum::<f32>() / width as f32 + eps).sqrt();
        for j in 0..width {
            exp_nc[base + j] = (raw_s[j] / rc) * v_sc[base + j];
            exp_ho[base + j] = v_h[base + j] + (raw_s[j] + v_cv[base + j]);
        }
        let r0 = (exp_ho[base..base + width]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            / width as f32
            + eps)
            .sqrt();
        for j in 0..width {
            exp_n0[base + j] = (exp_ho[base + j] / r0) * v_s0[base + j];
        }
    }
    assert!(
        max_abs_difference(o_nc.host_bytes()?, &exp_nc) < 1e-5,
        "FusedConditionedNgramGate norm_c mismatch"
    );
    assert!(
        max_abs_difference(o_ho.host_bytes()?, &exp_ho) < 1e-5,
        "FusedResidualAddRms sum mismatch"
    );
    assert!(
        max_abs_difference(o_n0.host_bytes()?, &exp_n0) < 1e-5,
        "FusedResidualAddRms norm mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_swish_followed_by_mul_compiles_and_matches() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let shape = static_shape([1, 16, 64]);
    let x = graph.create_value(DataType::Float32, shape.clone());
    let y = graph.create_value(DataType::Float32, shape.clone());
    let sw = graph.create_value(DataType::Float32, shape.clone());
    let out = graph.create_value(DataType::Float32, shape);
    graph.add_input(x);
    graph.add_input(y);
    graph.insert_node(Node::new(NodeId(0), "Swish", vec![Some(x)], vec![sw]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Mul",
        vec![Some(sw), Some(y)],
        vec![out],
    ));
    graph.add_output(out);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let n = 16 * 64;
    let vx: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.25).collect();
    let vy: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.15).collect();
    let expected: Vec<f32> = vx
        .iter()
        .zip(&vy)
        .map(|(&a, &b)| (a / (1.0 + (-a).exp())) * b)
        .collect();
    let bx = shared(&device, &vx)?;
    let by = shared(&device, &vy)?;
    let mut bo = device.allocate(n * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[bx.span(0..n * 4)?, by.span(0..n * 4)?],
        outputs: &[bo.span(0..n * 4)?],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected) < 1e-5,
        "Swish -> Mul linked Metal output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_split_k_flash_decode_matches_reference() -> anyhow::Result<()> {
    // Four, two and one value groups per workgroup. Non-tile-aligned
    // splits exercise short final tiles and inactive value lanes.
    for (keys, dim) in [(260, 64), (512, 64), (516, 132), (524, 260)] {
        check_split_k_flash_decode(keys, dim)?;
    }
    Ok(())
}

fn check_split_k_flash_decode(keys: usize, dim: usize) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let (heads, kv_heads) = (4usize, 2usize);
    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    let q = graph.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    let k = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let v = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let mask_f32 = graph.create_value(DataType::Float32, static_shape([1, 1, 1, keys]));
    let zero = graph.create_value(DataType::Float32, static_shape([1]));
    graph.set_initializer(
        zero,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1],
                0.0f32.to_le_bytes().to_vec(),
            )
            .into(),
        ),
    );
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, keys]));
    let out = graph.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    for id in [q, k, v, mask_f32] {
        graph.add_input(id);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(mask_f32), Some(zero)],
        vec![mask],
    ));
    let node = Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![out],
    );
    graph.insert_node(node);
    graph.add_output(out);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let vq: Vec<f32> = (0..heads * dim)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vk: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.08)
        .collect();
    let vv: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.12)
        .collect();
    // Sparse mask touching multiple splits with gaps (empty 16-token tiles).
    let mask_bools: Vec<bool> = (0..keys)
        .map(|t| (t < 37) || (160..210).contains(&t) || (410..465).contains(&t))
        .collect();
    let mask_words: Vec<f32> = mask_bools
        .iter()
        .map(|&b| if b { 1.0 } else { 0.0 })
        .collect();

    let mut expected = vec![0.0f32; heads * dim];
    let group = heads / kv_heads;
    for h in 0..heads {
        let kh = h / group;
        let q_row = &vq[h * dim..(h + 1) * dim];
        let mut scores = vec![f32::NEG_INFINITY; keys];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..keys {
            if !mask_bools[t] {
                continue;
            }
            let k_row = &vk[(kh * keys + t) * dim..(kh * keys + t + 1) * dim];
            let s: f32 = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut denom = 0.0f32;
        let mut probs = vec![0.0f32; keys];
        for t in 0..keys {
            if mask_bools[t] {
                let p = (scores[t] - max_s).exp();
                probs[t] = p;
                denom += p;
            }
        }
        for d in 0..dim {
            let mut acc = 0.0f32;
            for t in 0..keys {
                if probs[t] != 0.0 {
                    acc += (probs[t] / denom) * vv[(kh * keys + t) * dim + d];
                }
            }
            expected[h * dim + d] = acc;
        }
    }

    let bq = shared(&device, &vq)?;
    let bk = shared(&device, &vk)?;
    let bv = shared(&device, &vv)?;
    let bm = shared(&device, &mask_words)?;
    let mut bo = device.allocate(heads * dim * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bq.span(0..vq.len() * 4)?,
            bk.span(0..vk.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bm.span(0..mask_words.len() * 4)?,
        ],
        outputs: &[bo.span(0..heads * dim * 4)?],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected) < 1e-4,
        "Split-K FlashDecoding output mismatch for {keys} keys and head width {dim}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_q8_prefill_gemm_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, dequantize_packed::Format,
        packed_matmul::OP, static_shape,
    };

    let device = metal_device()?;
    let depth = 128usize;
    let blocks = depth / 32;
    let cols = 40usize; // Non-multiple of 32 to cover tail masking in 32x32 simdgroup GEMM.

    let mut weights_bytes = Vec::with_capacity(cols * blocks * 34);
    let mut weights_f32 = vec![0.0f32; cols * depth];
    for c in 0..cols {
        for b in 0..blocks {
            let scale = half::f16::from_f32(0.02 + ((c * 7 + b * 3) % 11) as f32 * 0.005);
            weights_bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
            let scale_f = scale.to_f32();
            for i in 0..32 {
                let q = (((c * 13 + b * 17 + i * 5) % 21) as i8) - 10;
                weights_bytes.push(q as u8);
                weights_f32[c * depth + b * 32 + i] = q as f32 * scale_f;
            }
        }
    }
    let mut bw = device.allocate(weights_bytes.len(), true)?;
    bw.host_bytes()?.copy_from_slice(&weights_bytes);

    // Exercise both tile_m=8 (rows=16) and simdgroup_float8x8 32x32 with tail rows (rows=100).
    for rows in [16usize, 100usize] {
        let mut graph = ir();
        graph.set_opset_import(RUNTIME_DOMAIN, 1);
        let x_id = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
        let w_id = graph.create_value(DataType::Uint8, static_shape([weights_bytes.len()]));
        let y_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
        graph.add_input(x_id);
        graph.add_input(w_id);
        graph.add_output(y_id);
        let mut node = Node::new(NodeId(0), OP, vec![Some(x_id), Some(w_id)], vec![y_id]);
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![cols as i64, depth as i64]),
        );
        node.attributes.insert(
            "format".into(),
            Attribute::String(Format::Q8_0.name().into()),
        );
        graph.insert_node(node);

        let executable = crate::drift::graph::compile(&device, &graph)?;
        let vx: Vec<f32> = (0..rows * depth)
            .map(|i| (((i * 37) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let mut expected = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut acc = 0.0f32;
                for k in 0..depth {
                    acc += vx[r * depth + k] * weights_f32[c * depth + k];
                }
                expected[r * cols + c] = acc;
            }
        }
        let bx = shared(&device, &vx)?;
        let mut by = device.allocate(rows * cols * 4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[bx.span(0..vx.len() * 4)?, bw.span(0..weights_bytes.len())?],
            outputs: &[by.span(0..rows * cols * 4)?],
        }])?;
        let tensor_ops = device.supports_tensor_ops()?;
        let diff = max_abs_difference(by.host_bytes()?, &expected);
        let tol = if tensor_ops { 5e-3 } else { 1e-4 };
        assert!(
            diff < tol,
            "Q8_0 prefill GEMM mismatch for rows={rows}: max_abs={diff} (tol={tol}, tensor_ops={tensor_ops})"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_half_prefill_gemm_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, packed_matmul::HALF_OP, static_shape,
    };

    let device = metal_device()?;
    let depth = 128usize;

    for dtype in [DataType::BFloat16, DataType::Float16] {
        // Exercise both simdgroup_64x32 (rows=70, cols=40: tail rows & cols)
        // and narrow prefill (rows=11, cols=1 and cols=5).
        for (rows, cols) in [(70usize, 40usize), (11usize, 1usize), (11usize, 5usize)] {
            let mut weights_bytes = Vec::with_capacity(cols * depth * 2);
            let mut weights_f32 = vec![0.0f32; cols * depth];
            for c in 0..cols {
                for k in 0..depth {
                    let raw = (((c * 17 + k * 13) % 23) as f32 - 11.0) * 0.05;
                    let (bits, exact) = if dtype == DataType::BFloat16 {
                        let b = half::bf16::from_f32(raw);
                        (b.to_bits(), b.to_f32())
                    } else {
                        let h = half::f16::from_f32(raw);
                        (h.to_bits(), h.to_f32())
                    };
                    weights_bytes.extend_from_slice(&bits.to_le_bytes());
                    weights_f32[c * depth + k] = exact;
                }
            }
            let mut bw = device.allocate(weights_bytes.len(), true)?;
            bw.host_bytes()?.copy_from_slice(&weights_bytes);

            let mut graph = ir();
            graph.set_opset_import(RUNTIME_DOMAIN, 1);
            let x_id = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
            let w_id = graph.create_value(dtype, static_shape([cols, depth]));
            let y_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
            graph.add_input(x_id);
            graph.add_input(w_id);
            graph.add_output(y_id);
            let mut node = Node::new(NodeId(0), HALF_OP, vec![Some(x_id), Some(w_id)], vec![y_id]);
            node.set_domain(RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![cols as i64, depth as i64]),
            );
            node.attributes
                .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
            graph.insert_node(node);

            let executable = crate::drift::graph::compile(&device, &graph)?;
            let vx: Vec<f32> = (0..rows * depth)
                .map(|i| (((i * 29 + 3) % 19) as f32 - 9.0) * 0.1)
                .collect();
            let mut expected = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let mut acc = 0.0f32;
                    for k in 0..depth {
                        acc += vx[r * depth + k] * weights_f32[c * depth + k];
                    }
                    expected[r * cols + c] = acc;
                }
            }
            let bx = shared(&device, &vx)?;
            let mut by = device.allocate(rows * cols * 4, true)?;
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[bx.span(0..vx.len() * 4)?, bw.span(0..weights_bytes.len())?],
                outputs: &[by.span(0..rows * cols * 4)?],
            }])?;
            let tensor_ops = device.supports_tensor_ops()?;
            let diff = max_abs_difference(by.host_bytes()?, &expected);
            let tol = if !tensor_ops {
                1e-4
            } else if dtype == DataType::BFloat16 {
                3e-2
            } else {
                5e-3
            };
            assert!(
                diff < tol,
                "half prefill GEMM mismatch for dtype={dtype:?} rows={rows} cols={cols}: max_abs={diff} (tol={tol}, tensor_ops={tensor_ops})"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_linear_attention_prefill_tiled_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let (seq, heads, dk, dv) = (16usize, 4usize, 128usize, 128usize);
    let scale = 1.0f32 / (dk as f32).sqrt();

    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    graph.set_opset_import("com.microsoft", 1);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dk]));
    let k_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dk]));
    let v_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dv]));
    let past_id = graph.create_value(DataType::Float32, static_shape([1, heads, dk, dv]));
    let decay_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads]));
    let beta_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dv]));
    let present_id = graph.create_value(DataType::Float32, static_shape([1, heads, dk, dv]));
    for id in [q_id, k_id, v_id, past_id, decay_id, beta_id] {
        graph.add_input(id);
    }
    graph.add_output(out_id);
    graph.add_output(present_id);
    let mut la = Node::new(
        NodeId(0),
        "LinearAttention",
        vec![
            Some(q_id),
            Some(k_id),
            Some(v_id),
            Some(past_id),
            Some(decay_id),
            Some(beta_id),
        ],
        vec![out_id, present_id],
    );
    la.set_domain("com.microsoft");
    la.version = Some(1);
    la.attributes
        .insert("q_num_heads".into(), Attribute::Int(heads as i64));
    la.attributes
        .insert("kv_num_heads".into(), Attribute::Int(heads as i64));
    la.attributes.insert(
        "update_rule".into(),
        Attribute::String("gated_delta".into()),
    );
    la.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(la);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vq: Vec<f32> = (0..seq * heads * dk)
        .map(|i| (((i * 17) % 13) as f32 - 6.0) * 0.04)
        .collect();
    let vk: Vec<f32> = (0..seq * heads * dk)
        .map(|i| (((i * 23) % 11) as f32 - 5.0) * 0.04)
        .collect();
    let vv: Vec<f32> = (0..seq * heads * dv)
        .map(|i| (((i * 29) % 15) as f32 - 7.0) * 0.05)
        .collect();
    let vpast: Vec<f32> = (0..heads * dk * dv)
        .map(|i| (((i * 31) % 9) as f32 - 4.0) * 0.02)
        .collect();
    let vdecay: Vec<f32> = (0..seq * heads)
        .map(|i| -0.05 - ((i * 7) % 5) as f32 * 0.03)
        .collect();
    let vbeta: Vec<f32> = (0..seq * heads)
        .map(|i| 0.1 + ((i * 11) % 7) as f32 * 0.05)
        .collect();

    let mut expected_state = vpast.clone();
    let mut expected_out = vec![0.0f32; seq * heads * dv];
    for t in 0..seq {
        for h in 0..heads {
            let factor = vdecay[t * heads + h].exp();
            let beta = vbeta[t * heads + h];
            let st_base = h * dk * dv;
            let mut retrieved = vec![0.0f32; dv];
            for d in 0..dk {
                let k = vk[(t * heads + h) * dk + d];
                for j in 0..dv {
                    let s = expected_state[st_base + d * dv + j] * factor;
                    expected_state[st_base + d * dv + j] = s;
                    retrieved[j] += s * k;
                }
            }
            let mut update = vec![0.0f32; dv];
            for j in 0..dv {
                update[j] = (vv[(t * heads + h) * dv + j] - retrieved[j]) * beta;
            }
            for d in 0..dk {
                let k = vk[(t * heads + h) * dk + d];
                let q = vq[(t * heads + h) * dk + d];
                for j in 0..dv {
                    let s = expected_state[st_base + d * dv + j] + update[j] * k;
                    expected_state[st_base + d * dv + j] = s;
                    expected_out[(t * heads + h) * dv + j] += s * q;
                }
            }
            for j in 0..dv {
                expected_out[(t * heads + h) * dv + j] *= scale;
            }
        }
    }

    let bq = shared(&device, &vq)?;
    let bk = shared(&device, &vk)?;
    let bv = shared(&device, &vv)?;
    let bp = shared(&device, &vpast)?;
    let bd = shared(&device, &vdecay)?;
    let bb = shared(&device, &vbeta)?;
    let mut bo = device.allocate(expected_out.len() * 4, true)?;
    let mut bpres = device.allocate(expected_state.len() * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bq.span(0..vq.len() * 4)?,
            bk.span(0..vk.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bp.span(0..vpast.len() * 4)?,
            bd.span(0..vdecay.len() * 4)?,
            bb.span(0..vbeta.len() * 4)?,
        ],
        outputs: &[
            bo.span(0..expected_out.len() * 4)?,
            bpres.span(0..expected_state.len() * 4)?,
        ],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected_out) < 1e-4,
        "Tiled LinearAttention prefill output mismatch"
    );
    assert!(
        max_abs_difference(bpres.host_bytes()?, &expected_state) < 1e-4,
        "Tiled LinearAttention prefill present state mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_topk_rolling_large_channels_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    for (channels, k, masked_from) in [
        (4096usize, 512usize, 2600usize),
        (8192, 1024, 4100),
        (65_536, 512, 65_536),
    ] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 23);
        let src_id = graph.create_value(DataType::Float32, static_shape([1, 1, channels]));
        let k_id = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            k_id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], (k as i64).to_le_bytes().to_vec())
                    .into(),
            ),
        );
        let val_id = graph.create_value(DataType::Float32, static_shape([1, 1, k]));
        let idx_id = graph.create_value(DataType::Int64, static_shape([1, 1, k]));
        graph.add_input(src_id);
        graph.add_output(val_id);
        graph.add_output(idx_id);
        let mut topk = Node::new(
            NodeId(0),
            "TopK",
            vec![Some(src_id), Some(k_id)],
            vec![val_id, idx_id],
        );
        topk.attributes.insert("axis".into(), Attribute::Int(-1));
        topk.attributes.insert("largest".into(), Attribute::Int(1));
        topk.attributes.insert("sorted".into(), Attribute::Int(1));
        graph.insert_node(topk);

        let executable = crate::drift::graph::compile(&device, &graph)?;
        // Include exact ties and a masked -inf suffix to exercise tie-breaking
        // and multi-chunk bitonic rolling merges.
        let scores: Vec<f32> = (0..channels)
            .map(|i| {
                if i >= masked_from {
                    f32::NEG_INFINITY
                } else {
                    (((i * 97 + 13) % 251) as f32 - 125.0) * 0.25
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..channels).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
        let expected_vals: Vec<f32> = order[..k].iter().map(|&i| scores[i]).collect();
        let expected_idx: Vec<i64> = order[..k].iter().map(|&i| i as i64).collect();

        let bsrc = shared(&device, &scores)?;
        let mut bval = device.allocate(k * 4, true)?;
        let mut bidx = device.allocate(k * 8, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[bsrc.span(0..scores.len() * 4)?],
            outputs: &[bval.span(0..k * 4)?, bidx.span(0..k * 8)?],
        }])?;
        assert_eq!(
            max_abs_difference(bval.host_bytes()?, &expected_vals),
            0.0,
            "rolling TopK values mismatch for channels={channels}, k={k}"
        );
        let got_idx: Vec<i64> = bidx
            .host_bytes()?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(
            got_idx, expected_idx,
            "rolling TopK indices mismatch for channels={channels}, k={k}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_q4k_grouped_prefill_matches_single_token_decode() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, dequantize_packed::Format,
        quantized_grouped::PACKED_EXPERT_MLP_OP, static_shape,
    };

    let _ = metal_device()?;
    let (tokens, groups, selections, k, inter, width) =
        (40usize, 8usize, 2usize, 256usize, 256usize, 72usize);

    let make_q4k_bank = |n_experts: usize, rows: usize, cols: usize, seed: usize| {
        let blocks_per_row = cols / 256;
        let mut out = vec![0_u8; n_experts * rows * blocks_per_row * 144];
        for (i, blk) in out.chunks_exact_mut(144).enumerate() {
            let d = 0.05 * (1.0 + ((i + seed) % 5) as f32 * 0.2);
            let dm = 0.025 * (1.0 + ((i + seed) % 3) as f32 * 0.3);
            blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(dm).to_bits().to_le_bytes());
            for (j, slot) in blk[4..16].iter_mut().enumerate() {
                *slot = ((i * 7 + (j + 3) * 5 + seed) % 41) as u8;
            }
            for (j, slot) in blk[16..144].iter_mut().enumerate() {
                *slot = (((i * 11 + (j + 13) * 9 + seed) % 251) & 0xff) as u8;
            }
        }
        out
    };
    let p_gate = make_q4k_bank(groups, inter, k, 1);
    let p_up = make_q4k_bank(groups, inter, k, 2);
    let p_down = make_q4k_bank(groups, width, inter, 3);

    let build_graph = |n_tok: usize| {
        let mut g = ir();
        g.set_opset_import(String::new(), 29);
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = g.create_value(DataType::Float32, static_shape([n_tok, k]));
        let w_gate = g.create_value(DataType::Uint8, static_shape([p_gate.len()]));
        let w_up = g.create_value(DataType::Uint8, static_shape([p_up.len()]));
        let w_down = g.create_value(DataType::Uint8, static_shape([p_down.len()]));
        let routes = g.create_value(DataType::Int64, static_shape([n_tok, selections]));
        let coeffs = g.create_value(DataType::Float32, static_shape([n_tok, selections]));
        let y = g.create_value(DataType::Float32, static_shape([n_tok, width]));
        for id in [x, w_gate, routes, w_up, w_down, coeffs] {
            g.add_input(id);
        }
        g.add_output(y);
        let mut mlp = Node::new(
            NodeId(0),
            PACKED_EXPERT_MLP_OP,
            vec![
                Some(x),
                Some(w_gate),
                Some(routes),
                Some(w_up),
                Some(w_down),
                Some(coeffs),
            ],
            vec![y],
        );
        mlp.set_domain(RUNTIME_DOMAIN);
        mlp.version = Some(1);
        mlp.attributes.insert(
            "format".into(),
            Attribute::String(Format::Q4K.name().into()),
        );
        mlp.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![groups as i64, inter as i64, k as i64]),
        );
        mlp.attributes.insert(
            "up_format".into(),
            Attribute::String(Format::Q4K.name().into()),
        );
        mlp.attributes.insert(
            "down_format".into(),
            Attribute::String(Format::Q4K.name().into()),
        );
        mlp.attributes.insert(
            "down_shape".into(),
            Attribute::Ints(vec![groups as i64, width as i64, inter as i64]),
        );
        mlp.attributes.insert(
            "mixture_selections".into(),
            Attribute::Int(selections as i64),
        );
        g.insert_node(mlp);
        g
    };

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel_batched =
        crate::drift::graph::prepare(backend.primitive_api.clone(), &build_graph(tokens))?;
    let kernel_single =
        crate::drift::graph::prepare(backend.primitive_api.clone(), &build_graph(1))?;

    let vx: Vec<f32> = (0..tokens * k)
        .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();
    // Route tokens with intentional hot experts (>32 hits on expert 0 -> multi-tile!)
    // and empty experts (0 hits on expert 7).
    let mut vroutes = Vec::with_capacity(tokens * selections);
    let mut vcoeffs = Vec::with_capacity(tokens * selections);
    for t in 0..tokens {
        let e0 = if t < 35 { 0i64 } else { ((t % 6) + 1) as i64 };
        let e1 = ((t % 6) + 1) as i64;
        vroutes.push(e0);
        vroutes.push(e1);
        let c0 = 0.6 + (t % 5) as f32 * 0.05;
        vcoeffs.push(c0);
        vcoeffs.push(1.0 - c0);
    }

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let cpu = DeviceId::cpu();
    let s_pg = [p_gate.len()];
    let s_pu = [p_up.len()];
    let s_pd = [p_down.len()];
    let mut actual = vec![0.0_f32; tokens * width];
    kernel_batched.execute(
        &[
            TensorView::new(
                DevicePtr(vx.as_ptr().cast()),
                DataType::Float32,
                &[tokens, k],
                &[k as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(p_gate.as_ptr().cast()),
                DataType::Uint8,
                &s_pg,
                &[1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vroutes.as_ptr().cast()),
                DataType::Int64,
                &[tokens, selections],
                &[selections as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(p_up.as_ptr().cast()),
                DataType::Uint8,
                &s_pu,
                &[1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(p_down.as_ptr().cast()),
                DataType::Uint8,
                &s_pd,
                &[1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vcoeffs.as_ptr().cast()),
                DataType::Float32,
                &[tokens, selections],
                &[selections as i64, 1],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[tokens, width],
            &[width as i64, 1],
            cpu,
        )],
    )?;

    // Compare every token against single-token decode path.
    let mut expected = vec![0.0_f32; tokens * width];
    for t in 0..tokens {
        kernel_single.execute(
            &[
                TensorView::new(
                    DevicePtr(vx[t * k..].as_ptr().cast()),
                    DataType::Float32,
                    &[1, k],
                    &[k as i64, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(p_gate.as_ptr().cast()),
                    DataType::Uint8,
                    &s_pg,
                    &[1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(vroutes[t * selections..].as_ptr().cast()),
                    DataType::Int64,
                    &[1, selections],
                    &[selections as i64, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(p_up.as_ptr().cast()),
                    DataType::Uint8,
                    &s_pu,
                    &[1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(p_down.as_ptr().cast()),
                    DataType::Uint8,
                    &s_pd,
                    &[1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(vcoeffs[t * selections..].as_ptr().cast()),
                    DataType::Float32,
                    &[1, selections],
                    &[selections as i64, 1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(expected[t * width..].as_mut_ptr().cast()),
                DataType::Float32,
                &[1, width],
                &[width as i64, 1],
                cpu,
            )],
        )?;
    }
    let mut max_rel = 0.0_f32;
    let mut worst = (0usize, 0usize, 0.0_f32, 0.0_f32);
    for t in 0..tokens {
        for j in 0..width {
            let a = actual[t * width + j];
            let b = expected[t * width + j];
            let rel = (a - b).abs() / (1.0 + b.abs());
            if rel > max_rel {
                max_rel = rel;
                worst = (t, j, a, b);
            }
        }
    }
    let tensor_ops = metal_device()?.supports_tensor_ops()?;
    let tol = if tensor_ops { 1.5e-2 } else { 1e-5 };
    assert!(
        max_rel < tol,
        "Grouped Q4_K MoE prefill mismatch vs single-token decode: max_rel={max_rel} (tol={tol}, tensor_ops={tensor_ops}) at tok={} col={} got={} exp={} (routes={:?})",
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        &vroutes[worst.0 * selections..(worst.0 + 1) * selections],
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_flash_prefill_attention_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (heads, kv_heads, queries, keys, dim) = (4usize, 2usize, 18usize, 64usize, 128usize);
    let scale = 1.0f32 / (dim as f32).sqrt();

    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, dim]));
    let k_id = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let v_id = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let m_f32_id = graph.create_value(DataType::Float32, static_shape([1, 1, queries, keys]));
    let zero_id = graph.create_value(DataType::Float32, static_shape([1]));
    graph.set_initializer(
        zero_id,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![1], 0.0f32.to_le_bytes().to_vec()).into(),
        ),
    );
    let m_bool_id = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, dim]));
    for id in [q_id, k_id, v_id, m_f32_id] {
        graph.add_input(id);
    }
    graph.add_output(out_id);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(m_f32_id), Some(zero_id)],
        vec![m_bool_id],
    ));
    let mut attn = Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q_id), Some(k_id), Some(v_id), Some(m_bool_id)],
        vec![out_id],
    );
    attn.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(attn);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vq: Vec<f32> = (0..heads * queries * dim)
        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.06)
        .collect();
    let vk: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| (((i * 23 + 7) % 17) as f32 - 8.0) * 0.06)
        .collect();
    let vv: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| (((i * 29 + 11) % 21) as f32 - 10.0) * 0.05)
        .collect();
    // Causal + sparse holes + one fully-masked query row (q=0 has 0 valid keys -> 0 output).
    let mut mask_f32 = vec![0.0f32; queries * keys];
    for q in 1..queries {
        for t in 0..keys {
            if t <= q * 3 && (t % 5 != 3) {
                mask_f32[q * keys + t] = 1.0;
            }
        }
    }

    let mut expected = vec![0.0f32; heads * queries * dim];
    for h in 0..heads {
        let kh = (h * kv_heads) / heads;
        for q in 0..queries {
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = vec![f32::NEG_INFINITY; keys];
            for t in 0..keys {
                if mask_f32[q * keys + t] == 0.0 {
                    continue;
                }
                let q_row = &vq[(h * queries + q) * dim..][..dim];
                let k_row = &vk[(kh * keys + t) * dim..][..dim];
                let s: f32 = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            let mut probs = vec![0.0f32; keys];
            for t in 0..keys {
                if mask_f32[q * keys + t] != 0.0 {
                    let p = (scores[t] - max_s).exp();
                    probs[t] = p;
                    denom += p;
                }
            }
            if denom > 0.0 {
                for d in 0..dim {
                    let mut acc = 0.0f32;
                    for t in 0..keys {
                        if probs[t] != 0.0 {
                            acc += (probs[t] / denom) * vv[(kh * keys + t) * dim + d];
                        }
                    }
                    expected[(h * queries + q) * dim + d] = acc;
                }
            }
        }
    }

    let bq = shared(&device, &vq)?;
    let bk = shared(&device, &vk)?;
    let bv = shared(&device, &vv)?;
    let bm = shared(&device, &mask_f32)?;
    let mut bo = device.allocate(expected.len() * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bq.span(0..vq.len() * 4)?,
            bk.span(0..vk.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bm.span(0..mask_f32.len() * 4)?,
        ],
        outputs: &[bo.span(0..expected.len() * 4)?],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected) < 1e-4,
        "FlashAttention prefill output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_sample_logits_greedy_and_topk_topp_matches_cpu() -> anyhow::Result<()> {
    use nxrt_ir::{
        DataType, Node, NodeId, RUNTIME_DOMAIN,
        sample_logits::{self, PARAMS_LEN, RESULT_LEN},
        static_shape,
    };

    let device = metal_device()?;
    let vocab = 248_320usize; // Exact Qwen4-35B-A3B vocab size!

    let mut graph = ir();
    graph.set_opset_import(RUNTIME_DOMAIN, 1);
    let l_id = graph.create_value(DataType::Float32, static_shape([1, vocab]));
    let p_id = graph.create_value(DataType::Float32, static_shape([PARAMS_LEN]));
    let r_id = graph.create_value(DataType::Int32, static_shape([RESULT_LEN]));
    graph.add_input(l_id);
    graph.add_input(p_id);
    graph.add_output(r_id);
    let mut n = Node::new(
        NodeId(0),
        sample_logits::OP,
        vec![Some(l_id), Some(p_id)],
        vec![r_id],
    );
    n.set_domain(RUNTIME_DOMAIN);
    n.version = Some(1);
    graph.insert_node(n);

    let executable = crate::drift::graph::compile(&device, &graph)?;

    // Build realistic 248K logits with a sharp top cluster + an exact tie for greedy.
    let mut logits: Vec<f32> = (0..vocab)
        .map(|i| (((i * 37 + 13) % 1009) as f32) * 0.01 - 5.0)
        .collect();
    // Plant exact peak tie at 12_345 and 199_999 (smallest index 12_345 must win!).
    logits[12_345] = 18.5;
    logits[199_999] = 18.5;
    logits[50_000] = 18.1;
    logits[77_777] = 17.8;
    logits[240_000] = 17.4;

    let bl = shared(&device, &logits)?;
    let mut bp = device.allocate(PARAMS_LEN * 4, true)?;
    let mut br = device.allocate(RESULT_LEN * 4, true)?;

    let mut run = |params: [f32; PARAMS_LEN]| -> anyhow::Result<(i32, i32)> {
        bp.host_bytes()?.copy_from_slice(
            &params
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[bl.span(0..logits.len() * 4)?, bp.span(0..PARAMS_LEN * 4)?],
            outputs: &[br.span(0..RESULT_LEN * 4)?],
        }])?;
        let out = br.host_bytes()?;
        let tok = i32::from_le_bytes(out[0..4].try_into().unwrap());
        let nf = i32::from_le_bytes(out[4..8].try_into().unwrap());
        Ok((tok, nf))
    };

    // 1. Greedy argmax + tie-break (lowest index 12_345 wins).
    let (tok, nf) = run(sample_logits::encode_params(
        0.0, 0, 1.0, 0.0, true, 0.5, false,
    ))?;
    assert_eq!((tok, nf), (12_345, 0), "greedy argmax mismatch");

    // 2. Stochastic Temperature=0.7, TopK=40, TopP=0.95, MinP=0.05 across multiple RNG values
    //    for both TemperatureFirst and llama.cpp default (TemperatureLast) orders.
    let (temp, top_k, top_p, min_p) = (0.7_f32, 40usize, 0.95_f32, 0.05_f32);
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    for temp_last in [false, true] {
        let top: Vec<(usize, f32)> = order[..top_k]
            .iter()
            .map(|&i| {
                (
                    i,
                    if temp_last {
                        logits[i]
                    } else {
                        logits[i] / temp
                    },
                )
            })
            .collect();
        let max_v = top[0].1;
        let w: Vec<f32> = top.iter().map(|&(_, v)| (v - max_v).exp()).collect();
        let sum_w: f32 = w.iter().sum();
        let mut p_count = top.len();
        let mut cum = 0.0_f32;
        for (i, &wi) in w.iter().enumerate() {
            cum += wi / sum_w;
            if cum >= top_p {
                p_count = i + 1;
                break;
            }
        }
        let p_sum: f32 = w[..p_count].iter().sum();
        let min_p_thresh = min_p.min(1.0) * (w[0] / p_sum);
        let mut surv: Vec<(usize, f32, f32)> = top[..p_count]
            .iter()
            .zip(&w[..p_count])
            .enumerate()
            .filter(|&(i, (_, &wi))| (wi / p_sum) >= min_p_thresh || i == 0)
            .map(|(_, (&(id, v), &wi))| (id, v, wi))
            .collect();
        if temp_last {
            let max_s = surv[0].1 / temp;
            for item in &mut surv {
                item.2 = (item.1 / temp - max_s).exp();
            }
        }
        surv.sort_by_key(|&(id, _, _)| id);
        let final_sum: f32 = surv.iter().map(|&(_, _, wi)| wi).sum();

        for rng in [0.0_f32, 0.15, 0.45, 0.72, 0.99] {
            let mut c = 0.0_f32;
            let mut expected_tok = surv.last().unwrap().0 as i32;
            for &(id, _, wi) in &surv {
                c += wi / final_sum;
                if rng < c {
                    expected_tok = id as i32;
                    break;
                }
            }
            let (got_tok, got_nf) = run(sample_logits::encode_params(
                temp, top_k, top_p, min_p, false, rng, temp_last,
            ))?;
            assert_eq!(
                (got_tok, got_nf),
                (expected_tok, 0),
                "stochastic SampleLogits mismatch at temp_last={temp_last} rng={rng}"
            );
        }
    }

    // 3. Non-finite detection.
    drop(run);
    logits[123_456] = f32::NAN;
    let bl_nan = shared(&device, &logits)?;
    bp.host_bytes()?.copy_from_slice(
        &sample_logits::encode_params(0.7, 40, 0.95, 0.05, false, 0.5, true)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bl_nan.span(0..logits.len() * 4)?,
            bp.span(0..PARAMS_LEN * 4)?,
        ],
        outputs: &[br.span(0..RESULT_LEN * 4)?],
    }])?;
    let nf_nan = i32::from_le_bytes(br.host_bytes()?[4..8].try_into().unwrap());
    assert_eq!(nf_nan, 1, "NaN logit must set non_finite flag");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_scatter_shared_1d_inverse_map_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, static_shape};

    let device = metal_device()?;
    let (heads, extent, length, width) = (2usize, 32usize, 12usize, 16usize);
    let shape_data = [1, heads, extent, width];
    let shape_upd = [1, heads, length, width];
    let shape_idx_1d = [1, 1, length, 1];

    // Cover both reduction="none" (overwrite with negative & duplicate indices: last writer wins)
    // and reduction="add" (duplicate indices sum in order, unique hits use O(1) path).
    let indices_ok: Vec<i64> = vec![0, 5, -1, 5, 12, 0, 31, 7, 5, 19, 12, 2];
    let indices_oob: Vec<i64> = vec![0, 5, 32, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let data_f32: Vec<f32> = (0..heads * extent * width)
        .map(|i| ((i * 7 + 3) % 29) as f32 * 0.25 - 2.0)
        .collect();
    let upd_f32: Vec<f32> = (0..heads * length * width)
        .map(|i| ((i * 11 + 5) % 19) as f32 * 0.5 - 3.0)
        .collect();

    for (reduction, is_add) in [("none", false), ("add", true)] {
        let mut graph = ir();
        let d_id = graph.create_value(DataType::Float32, static_shape(shape_data));
        let i_id = graph.create_value(DataType::Int64, static_shape(shape_idx_1d));
        let u_id = graph.create_value(DataType::Float32, static_shape(shape_upd));
        let exp_shape_id = graph.create_value(DataType::Int64, static_shape([4]));
        graph.set_initializer(
            exp_shape_id,
            nxrt_ir::WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![4],
                    [1i64, heads as i64, length as i64, width as i64]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                )
                .into(),
            ),
        );
        let i_exp = graph.create_value(DataType::Int64, static_shape(shape_upd));
        let out_id = graph.create_value(DataType::Float32, static_shape(shape_data));
        graph.add_input(d_id);
        graph.add_input(i_id);
        graph.add_input(u_id);
        graph.add_output(out_id);
        graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(i_id), Some(exp_shape_id)],
            vec![i_exp],
        ));
        let mut scatter = Node::new(
            NodeId(1),
            "ScatterElements",
            vec![Some(d_id), Some(i_exp), Some(u_id)],
            vec![out_id],
        );
        scatter.attributes.insert("axis".into(), Attribute::Int(2));
        scatter.attributes.insert(
            "reduction".into(),
            Attribute::String(reduction.as_bytes().to_vec()),
        );
        graph.insert_node(scatter);

        let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::DeviceId;
        let cpu = DeviceId::cpu();
        let stride_d = [
            (heads * extent * width) as i64,
            (extent * width) as i64,
            width as i64,
            1,
        ];
        let stride_u = [
            (heads * length * width) as i64,
            (length * width) as i64,
            width as i64,
            1,
        ];
        let stride_i = [length as i64, length as i64, 1, 1];
        let mut actual = vec![0.0_f32; data_f32.len()];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(data_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_data,
                    &stride_d,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(indices_ok.as_ptr().cast()),
                    DataType::Int64,
                    &shape_idx_1d,
                    &stride_i,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(upd_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_upd,
                    &stride_u,
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &shape_data,
                &stride_d,
                cpu,
            )],
        )?;

        let mut expected = data_f32.clone();
        for h in 0..heads {
            for (i, &raw) in indices_ok.iter().enumerate() {
                let dst = if raw < 0 {
                    (raw + extent as i64) as usize
                } else {
                    raw as usize
                };
                for c in 0..width {
                    let doff = (h * extent + dst) * width + c;
                    let uoff = (h * length + i) * width + c;
                    if is_add {
                        expected[doff] += upd_f32[uoff];
                    } else {
                        expected[doff] = upd_f32[uoff];
                    }
                }
            }
        }
        let max_diff = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "O(1) shared-1D ScatterElements ({reduction}) max_diff={max_diff}"
        );

        // Out-of-bounds index must fail execution.
        let oob = kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(data_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_data,
                    &stride_d,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(indices_oob.as_ptr().cast()),
                    DataType::Int64,
                    &shape_idx_1d,
                    &stride_i,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(upd_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_upd,
                    &stride_u,
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &shape_data,
                &stride_d,
                cpu,
            )],
        );
        assert!(oob.is_err(), "out-of-bounds index must fail ({reduction})");
    }
    let _ = device;
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_packed_rhs_prefill_lightning_indexer_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (queries, heads, keys, depth) = (24usize, 4usize, 32usize, 128usize);
    let scale = (depth as f32).sqrt();

    let mut graph = ir();
    let q_id = graph.create_value(DataType::Float32, static_shape([1, queries, heads, depth]));
    let pool_id = graph.create_value(DataType::Float16, static_shape([1, keys, depth]));
    let mask_i64 = graph.create_value(DataType::Int64, static_shape([1, queries, keys]));
    let zero_i64 = graph.create_value(DataType::Int64, static_shape([]));
    let mask_id = graph.create_value(DataType::Bool, static_shape([1, queries, keys]));
    let widened = graph.create_value(DataType::Float32, static_shape([1, keys, depth]));
    let transposed = graph.create_value(DataType::Float32, static_shape([1, depth, keys]));
    let rhs = graph.create_value(DataType::Float32, static_shape([1, 1, depth, keys]));
    let dots = graph.create_value(DataType::Float32, static_shape([1, queries, heads, keys]));
    let relu = graph.create_value(DataType::Float32, static_shape([1, queries, heads, keys]));
    let sum = graph.create_value(DataType::Float32, static_shape([1, queries, keys]));
    let scaled = graph.create_value(DataType::Float32, static_shape([1, queries, keys]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, queries, keys]));

    let axes1 = graph.create_value(DataType::Int64, static_shape([1]));
    let axes2 = graph.create_value(DataType::Int64, static_shape([1]));
    let scale_id = graph.create_value(DataType::Float32, static_shape([]));
    let ninf_id = graph.create_value(DataType::Float32, static_shape([]));
    graph.set_initializer(
        zero_i64,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        axes1,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 1i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        axes2,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 2i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        scale_id,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![], scale.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        ninf_id,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![],
                f32::NEG_INFINITY.to_le_bytes().to_vec(),
            )
            .into(),
        ),
    );
    graph.add_input(q_id);
    graph.add_input(pool_id);
    graph.add_input(mask_i64);
    graph.add_output(out_id);

    graph.insert_node(Node::new(
        NodeId(8),
        "Greater",
        vec![Some(mask_i64), Some(zero_i64)],
        vec![mask_id],
    ));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(pool_id)], vec![widened]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    let mut tr = Node::new(
        NodeId(1),
        "Transpose",
        vec![Some(widened)],
        vec![transposed],
    );
    tr.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(tr);
    graph.insert_node(Node::new(
        NodeId(2),
        "Unsqueeze",
        vec![Some(transposed), Some(axes1)],
        vec![rhs],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(q_id), Some(rhs)],
        vec![dots],
    ));
    graph.insert_node(Node::new(NodeId(4), "Relu", vec![Some(dots)], vec![relu]));
    let mut rsum = Node::new(
        NodeId(5),
        "ReduceSum",
        vec![Some(relu), Some(axes2)],
        vec![sum],
    );
    rsum.attributes.insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(rsum);
    graph.insert_node(Node::new(
        NodeId(6),
        "Div",
        vec![Some(sum), Some(scale_id)],
        vec![scaled],
    ));
    graph.insert_node(Node::new(
        NodeId(7),
        "Where",
        vec![Some(mask_id), Some(scaled), Some(ninf_id)],
        vec![out_id],
    ));

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

    let vq: Vec<f32> = (0..queries * heads * depth)
        .map(|i| (((i * 19 + 7) % 29) as f32 - 14.0) * 0.08)
        .collect();
    let vk_f16: Vec<u16> = (0..keys * depth)
        .map(|i| half::f16::from_f32((((i * 13 + 5) % 23) as f32 - 11.0) * 0.07).to_bits())
        .collect();
    // Causal mask with empty tail keys >= 20 to exercise early-exit fast path.
    let vmask: Vec<i64> = (0..queries * keys)
        .map(|idx| {
            let q = idx / keys;
            let k = idx % keys;
            i64::from(k < 20 && k <= q)
        })
        .collect();

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let cpu = DeviceId::cpu();
    let mut actual = vec![0.0_f32; queries * keys];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(vq.as_ptr().cast()),
                DataType::Float32,
                &[1, queries, heads, depth],
                &[
                    (queries * heads * depth) as i64,
                    (heads * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vk_f16.as_ptr().cast()),
                DataType::Float16,
                &[1, keys, depth],
                &[(keys * depth) as i64, depth as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vmask.as_ptr().cast()),
                DataType::Int64,
                &[1, queries, keys],
                &[(queries * keys) as i64, keys as i64, 1],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, queries, keys],
            &[(queries * keys) as i64, keys as i64, 1],
            cpu,
        )],
    )?;

    for q in 0..queries {
        for k in 0..keys {
            let got = actual[q * keys + k];
            if vmask[q * keys + k] == 0 {
                assert!(
                    got == f32::NEG_INFINITY,
                    "masked ({q},{k}) expected -inf, got {got}"
                );
            } else {
                let mut total = 0.0_f32;
                for h in 0..heads {
                    let mut dot = 0.0_f32;
                    for d in 0..depth {
                        let qv = vq[((q * heads) + h) * depth + d];
                        let kv = half::f16::from_bits(vk_f16[k * depth + d]).to_f32();
                        dot += qv * kv;
                    }
                    total += dot.max(0.0);
                }
                let expected = total / scale;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "lightning indexer mismatch at ({q},{k}): got={got} expected={expected}"
                );
            }
        }
    }
    let _ = device;
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_causal_conv_token_major_prefill_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let (seq, channels, taps, history) = (12usize, 32usize, 4usize, 3usize);

    let mut graph = ir();
    graph.set_opset_import("com.microsoft", 1);
    let src_id = graph.create_value(DataType::Float32, static_shape([1, seq, channels]));
    let w_id = graph.create_value(DataType::Float32, static_shape([channels, 1, taps]));
    let past_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let x_t = graph.create_value(DataType::Float32, static_shape([1, channels, seq]));
    let y_t = graph.create_value(DataType::Float32, static_shape([1, channels, seq]));
    let present_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, seq, channels]));
    graph.add_input(src_id);
    graph.add_input(w_id);
    graph.add_input(past_id);
    graph.add_output(out_id);
    graph.add_output(present_id);

    let mut t_in = Node::new(NodeId(0), "Transpose", vec![Some(src_id)], vec![x_t]);
    t_in.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_in);

    let mut conv = Node::new(
        NodeId(1),
        "CausalConvWithState",
        vec![Some(x_t), Some(w_id), None, Some(past_id)],
        vec![y_t, present_id],
    );
    conv.set_domain("com.microsoft");
    conv.version = Some(1);
    conv.attributes
        .insert("activation".into(), Attribute::String("silu".into()));
    conv.attributes.insert("ndim".into(), Attribute::Int(1));
    graph.insert_node(conv);

    let mut t_out = Node::new(NodeId(2), "Transpose", vec![Some(y_t)], vec![out_id]);
    t_out
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_out);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vsrc: Vec<f32> = (0..seq * channels)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vw: Vec<f32> = (0..channels * taps)
        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.08)
        .collect();
    let vpast: Vec<f32> = (0..channels * history)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.09)
        .collect();

    let mut exp_y = vec![0.0f32; seq * channels];
    let mut exp_pres = vec![0.0f32; channels * history];
    for c in 0..channels {
        for t in 0..seq {
            let mut acc = 0.0f32;
            for k in 0..taps {
                let pos = t as isize + k as isize - history as isize;
                let sample = if pos < 0 {
                    vpast[c * history + (pos + history as isize) as usize]
                } else {
                    vsrc[pos as usize * channels + c]
                };
                acc += sample * vw[c * taps + k];
            }
            exp_y[t * channels + c] = acc / (1.0 + (-acc).exp());
        }
        for h in 0..history {
            exp_pres[c * history + h] = vsrc[(seq - history + h) * channels + c];
        }
    }

    let bsrc = shared(&device, &vsrc)?;
    let bw = shared(&device, &vw)?;
    let bpast = shared(&device, &vpast)?;
    let mut by = device.allocate(exp_y.len() * 4, true)?;
    let mut bpres = device.allocate(exp_pres.len() * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bsrc.span(0..vsrc.len() * 4)?,
            bw.span(0..vw.len() * 4)?,
            bpast.span(0..vpast.len() * 4)?,
        ],
        outputs: &[
            by.span(0..exp_y.len() * 4)?,
            bpres.span(0..exp_pres.len() * 4)?,
        ],
    }])?;
    assert!(
        max_abs_difference(by.host_bytes()?, &exp_y) < 1e-5,
        "token-major CausalConv output mismatch"
    );
    assert!(
        max_abs_difference(bpres.host_bytes()?, &exp_pres) < 1e-6,
        "token-major CausalConv present_state mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_causal_conv_token_major_valid_tokens_matches_unpadded_state() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (bucket, valid_len, channels, taps, history) = (16usize, 7usize, 32usize, 4usize, 3usize);

    let mut graph = ir();
    graph.set_opset_import("com.microsoft", 1);
    let src_id = graph.create_value(DataType::Float32, static_shape([1, bucket, channels]));
    let w_id = graph.create_value(DataType::Float32, static_shape([channels, 1, taps]));
    let past_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let vt_id = graph.create_value(DataType::Int64, static_shape([1]));
    graph.value_mut(vt_id).set_name(Some("valid_tokens".into()));
    let offs_id = graph.create_value(DataType::Int64, static_shape([history]));
    graph.set_initializer(
        offs_id,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![history],
                [0i64, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
            .into(),
        ),
    );
    let x_t = graph.create_value(DataType::Float32, static_shape([1, channels, bucket]));
    let y_t = graph.create_value(DataType::Float32, static_shape([1, channels, bucket]));
    let conv_pres_unused =
        graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, bucket, channels]));
    let combined_id = graph.create_value(
        DataType::Float32,
        static_shape([1, channels, history + bucket]),
    );
    let idx_id = graph.create_value(DataType::Int64, static_shape([history]));
    let present_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    graph.add_input(src_id);
    graph.add_input(w_id);
    graph.add_input(past_id);
    graph.add_input(vt_id);
    graph.add_output(out_id);
    graph.add_output(present_id);

    let mut t_in = Node::new(NodeId(0), "Transpose", vec![Some(src_id)], vec![x_t]);
    t_in.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_in);

    let mut conv = Node::new(
        NodeId(1),
        "CausalConvWithState",
        vec![Some(x_t), Some(w_id), None, Some(past_id)],
        vec![y_t, conv_pres_unused],
    );
    conv.set_domain("com.microsoft");
    conv.version = Some(1);
    conv.attributes
        .insert("activation".into(), Attribute::String("silu".into()));
    conv.attributes.insert("ndim".into(), Attribute::Int(1));
    graph.insert_node(conv);

    let mut t_out = Node::new(NodeId(2), "Transpose", vec![Some(y_t)], vec![out_id]);
    t_out
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_out);

    let mut concat = Node::new(
        NodeId(3),
        "Concat",
        vec![Some(past_id), Some(x_t)],
        vec![combined_id],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(concat);

    graph.insert_node(Node::new(
        NodeId(4),
        "Add",
        vec![Some(vt_id), Some(offs_id)],
        vec![idx_id],
    ));

    let mut gather = Node::new(
        NodeId(5),
        "Gather",
        vec![Some(combined_id), Some(idx_id)],
        vec![present_id],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(gather);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vsrc: Vec<f32> = (0..bucket * channels)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vw: Vec<f32> = (0..channels * taps)
        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.08)
        .collect();
    let vpast: Vec<f32> = (0..channels * history)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.09)
        .collect();

    for vlen in [1usize, 2, valid_len, bucket] {
        let mut exp_pres = vec![0.0f32; channels * history];
        for c in 0..channels {
            for h in 0..history {
                let pos = vlen as isize - history as isize + h as isize;
                exp_pres[c * history + h] = if pos < 0 {
                    vpast[c * history + (pos + history as isize) as usize]
                } else {
                    vsrc[pos as usize * channels + c]
                };
            }
        }
        let bsrc = shared(&device, &vsrc)?;
        let bw = shared(&device, &vw)?;
        let bpast = shared(&device, &vpast)?;
        let vt_bytes = (vlen as i64).to_le_bytes();
        let mut bvt = device.allocate(8, true)?;
        bvt.host_bytes()?[..8].copy_from_slice(&vt_bytes);
        let by = device.allocate(bucket * channels * 4, true)?;
        let mut bpres = device.allocate(exp_pres.len() * 4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                bsrc.span(0..vsrc.len() * 4)?,
                bw.span(0..vw.len() * 4)?,
                bpast.span(0..vpast.len() * 4)?,
                bvt.span(0..8)?,
            ],
            outputs: &[
                by.span(0..bucket * channels * 4)?,
                bpres.span(0..exp_pres.len() * 4)?,
            ],
        }])?;
        assert!(
            max_abs_difference(bpres.host_bytes()?, &exp_pres) < 1e-6,
            "valid_tokens={vlen} CausalConv present_state mismatch"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_flat_stream_rms_prefill_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (tokens, streams, width) = (16usize, 4usize, 64usize);
    let total = streams * width;
    let eps = 1e-6_f32;

    let mut graph = ir();
    graph.set_opset_import("", 23);
    let x_id = graph.create_value(DataType::Float32, static_shape([1, tokens, total]));
    let scale_id = graph.create_value(DataType::Float32, static_shape([streams, width]));
    let exp_id = graph.create_value(DataType::Float32, static_shape([1, tokens, streams, width]));
    let norm_id = graph.create_value(DataType::Float32, static_shape([1, tokens, streams, width]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, tokens, total]));
    let sh_exp = graph.create_value(DataType::Int64, static_shape([4]));
    let sh_flat = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_initializer(
        sh_exp,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![4],
                [1i64, tokens as i64, streams as i64, width as i64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    graph.set_initializer(
        sh_flat,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [1i64, tokens as i64, total as i64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    graph.add_input(x_id);
    graph.add_input(scale_id);
    graph.add_output(out_id);

    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(x_id), Some(sh_exp)],
        vec![exp_id],
    ));
    let mut rms = Node::new(
        NodeId(1),
        "RMSNormalization",
        vec![Some(exp_id), Some(scale_id)],
        vec![norm_id],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    graph.insert_node(rms);
    graph.insert_node(Node::new(
        NodeId(2),
        "Reshape",
        vec![Some(norm_id), Some(sh_flat)],
        vec![out_id],
    ));

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vx: Vec<f32> = (0..tokens * total)
        .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.1)
        .collect();
    let vs: Vec<f32> = (0..total)
        .map(|i| 0.5 + ((i * 7) % 13) as f32 * 0.05)
        .collect();
    let mut expected = vec![0.0f32; tokens * total];
    for t in 0..tokens {
        for st in 0..streams {
            let base = t * total + st * width;
            let mean_sq = vx[base..base + width].iter().map(|&v| v * v).sum::<f32>() / width as f32;
            let denom = (mean_sq + eps).sqrt();
            for j in 0..width {
                expected[base + j] = (vx[base + j] / denom) * vs[st * width + j];
            }
        }
    }
    let bx = shared(&device, &vx)?;
    let bs = shared(&device, &vs)?;
    let mut by = device.allocate(expected.len() * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[bx.span(0..vx.len() * 4)?, bs.span(0..vs.len() * 4)?],
        outputs: &[by.span(0..expected.len() * 4)?],
    }])?;
    assert!(
        max_abs_difference(by.host_bytes()?, &expected) < 1e-5,
        "multi-token FlatStreamRms mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_attention_prefill_m4_packed_f16_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (heads, kv_heads, queries, keys, depth) = (4usize, 2usize, 20usize, 64usize, 64usize);
    let scale = 1.0f32 / (depth as f32).sqrt();

    let mut graph = ir();
    graph.set_opset_import("", 23);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    let k_f16 = graph.create_value(DataType::Float16, static_shape([1, kv_heads, keys, depth]));
    let v_f16 = graph.create_value(DataType::Float16, static_shape([1, kv_heads, keys, depth]));
    let mask_i64 = graph.create_value(DataType::Int64, static_shape([1, 1, queries, keys]));
    let zero_i64 = graph.create_value(DataType::Int64, static_shape([]));
    let mask_bool = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
    let k_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let v_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    graph.set_initializer(
        zero_i64,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.add_input(q_id);
    graph.add_input(k_f16);
    graph.add_input(v_f16);
    graph.add_input(mask_i64);
    graph.add_output(out_id);

    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(mask_i64), Some(zero_i64)],
        vec![mask_bool],
    ));
    let mut ck = Node::new(NodeId(1), "Cast", vec![Some(k_f16)], vec![k_f32]);
    ck.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(ck);
    let mut cv = Node::new(NodeId(2), "Cast", vec![Some(v_f16)], vec![v_f32]);
    cv.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cv);
    let mut attn = Node::new(
        NodeId(3),
        "Attention",
        vec![Some(q_id), Some(k_f32), Some(v_f32), Some(mask_bool)],
        vec![out_id],
    );
    attn.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(attn);

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

    let vq: Vec<f32> = (0..heads * queries * depth)
        .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.08)
        .collect();
    let vk: Vec<u16> = (0..kv_heads * keys * depth)
        .map(|i| half::f16::from_f32((((i * 13 + 7) % 19) as f32 - 9.0) * 0.07).to_bits())
        .collect();
    let vv: Vec<u16> = (0..kv_heads * keys * depth)
        .map(|i| half::f16::from_f32((((i * 17 + 3) % 21) as f32 - 10.0) * 0.06).to_bits())
        .collect();
    // Causal mask over keys < 20, leaving keys 32..64 empty to test 32-key tile skipping.
    let vmask: Vec<i64> = (0..queries * keys)
        .map(|idx| i64::from((idx % keys) <= (idx / keys)))
        .collect();

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let cpu = DeviceId::cpu();
    let mut actual = vec![0.0_f32; heads * queries * depth];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(vq.as_ptr().cast()),
                DataType::Float32,
                &[1, heads, queries, depth],
                &[
                    (heads * queries * depth) as i64,
                    (queries * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vk.as_ptr().cast()),
                DataType::Float16,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vv.as_ptr().cast()),
                DataType::Float16,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vmask.as_ptr().cast()),
                DataType::Int64,
                &[1, 1, queries, keys],
                &[
                    (queries * keys) as i64,
                    (queries * keys) as i64,
                    keys as i64,
                    1,
                ],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, heads, queries, depth],
            &[
                (heads * queries * depth) as i64,
                (queries * depth) as i64,
                depth as i64,
                1,
            ],
            cpu,
        )],
    )?;

    let mut expected = vec![0.0f32; heads * queries * depth];
    for h in 0..heads {
        let kh = (h * kv_heads) / heads;
        for q in 0..queries {
            let mut scores = vec![f32::NEG_INFINITY; keys];
            let mut max_s = f32::NEG_INFINITY;
            for k in 0..keys {
                if vmask[q * keys + k] == 0 {
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..depth {
                    let qv = vq[(h * queries + q) * depth + d];
                    let kv = half::f16::from_bits(vk[(kh * keys + k) * depth + d]).to_f32();
                    dot += qv * kv;
                }
                let s = dot * scale;
                scores[k] = s;
                max_s = max_s.max(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                } else {
                    *s = 0.0;
                }
            }
            for d in 0..depth {
                let mut acc = 0.0f32;
                for (k, &w) in scores.iter().enumerate() {
                    if w > 0.0 {
                        let vv_f = half::f16::from_bits(vv[(kh * keys + k) * depth + d]).to_f32();
                        acc += (w / sum) * vv_f;
                    }
                }
                expected[(h * queries + q) * depth + d] = acc;
            }
        }
    }
    let tensor_ops = device.supports_tensor_ops()?;
    let tol = if tensor_ops { 2e-3 } else { 1e-4 };
    let max_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < tol,
        "PackedF16 prefill Attention mismatch: max_diff={max_diff} (tol={tol}, tensor_ops={tensor_ops})"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_fp8_e4m3fn_cast_and_attention_prefill_matches_reference() -> anyhow::Result<()> {
    use nxrt_ep_api::float8_cast::{CastAttributes, Float8};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let device = metal_device()?;
    let opts =
        CastAttributes::defaults(19).resolve("Cast", DataType::Float32, DataType::Float8E4M3FN)?;

    // 1. Exhaustive bit-exact Float32 -> Float8E4M3FN -> Float32 round-trip across
    //    all 256 FP8 codes plus saturation, +/-Inf, ties-to-even, and NaN.
    let mut inputs_f32: Vec<f32> = (0u8..=255u8)
        .map(|code| Float8::E4M3FN.decode(code) as f32)
        .collect();
    inputs_f32.extend_from_slice(&[
        500.0,
        -500.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0009765625, // exact 2^-10 halfway to smallest subnormal -> ties to 0
        0.0009766,    // slightly above 2^-10 -> rounds to 0x01
        464.0,        // saturates to 448.0 (0x7e)
    ]);
    while !inputs_f32.len().is_multiple_of(16) {
        inputs_f32.push(0.0);
    }
    let n = inputs_f32.len();
    let mut cast_graph = ir();
    cast_graph.set_opset_import("", 23);
    let x_id = cast_graph.create_value(DataType::Float32, static_shape([1, n]));
    let f8_id = cast_graph.create_value(DataType::Float8E4M3FN, static_shape([1, n]));
    let y_id = cast_graph.create_value(DataType::Float32, static_shape([1, n]));
    cast_graph.add_input(x_id);
    cast_graph.add_output(f8_id);
    cast_graph.add_output(y_id);
    let mut c_pack = Node::new(NodeId(0), "Cast", vec![Some(x_id)], vec![f8_id]);
    c_pack
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float8E4M3FN as i64));
    cast_graph.insert_node(c_pack);
    let mut c_unpack = Node::new(NodeId(1), "Cast", vec![Some(f8_id)], vec![y_id]);
    c_unpack
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    cast_graph.insert_node(c_unpack);

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let cast_kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &cast_graph)?;
    let cpu = DeviceId::cpu();
    let mut got_f8 = vec![0u8; n];
    let mut got_f32 = vec![0.0f32; n];
    cast_kernel.execute(
        &[TensorView::new(
            DevicePtr(inputs_f32.as_ptr().cast()),
            DataType::Float32,
            &[1, n],
            &[n as i64, 1],
            cpu,
        )],
        &mut [
            TensorMut::new(
                DevicePtrMut(got_f8.as_mut_ptr().cast()),
                DataType::Float8E4M3FN,
                &[1, n],
                &[n as i64, 1],
                cpu,
            ),
            TensorMut::new(
                DevicePtrMut(got_f32.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, n],
                &[n as i64, 1],
                cpu,
            ),
        ],
    )?;
    for (idx, &v) in inputs_f32.iter().enumerate() {
        let exp_code = Float8::E4M3FN.encode(v as f64, opts);
        let exp_f32 = Float8::E4M3FN.decode(exp_code) as f32;
        if exp_f32.is_nan() {
            assert_eq!(got_f8[idx] & 0x7f, 0x7f, "NaN code mismatch at {idx}");
            assert!(got_f32[idx].is_nan(), "NaN unpack mismatch at {idx}");
        } else {
            assert_eq!(
                got_f8[idx], exp_code,
                "FP8 pack mismatch at {idx} (input={v}): got=0x{:02x} exp=0x{:02x}",
                got_f8[idx], exp_code
            );
            assert_eq!(
                got_f32[idx].to_bits(),
                exp_f32.to_bits(),
                "FP8 unpack mismatch at {idx} (code=0x{exp_code:02x}): got={} exp={}",
                got_f32[idx],
                exp_f32
            );
        }
    }

    // 2. PackedF8E4M3 Metal 4 FlashAttention-2 prefill (queries=20, keys=64, depth=64).
    let (heads, kv_heads, queries, keys, depth) = (4usize, 2usize, 20usize, 64usize, 64usize);
    let scale = 1.0f32 / (depth as f32).sqrt();
    let mut graph = ir();
    graph.set_opset_import("", 23);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    let k_f8 = graph.create_value(
        DataType::Float8E4M3FN,
        static_shape([1, kv_heads, keys, depth]),
    );
    let v_f8 = graph.create_value(
        DataType::Float8E4M3FN,
        static_shape([1, kv_heads, keys, depth]),
    );
    let mask_i64 = graph.create_value(DataType::Int64, static_shape([1, 1, queries, keys]));
    let zero_i64 = graph.create_value(DataType::Int64, static_shape([]));
    let mask_bool = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
    let k_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let v_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    graph.set_initializer(
        zero_i64,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.add_input(q_id);
    graph.add_input(k_f8);
    graph.add_input(v_f8);
    graph.add_input(mask_i64);
    graph.add_output(out_id);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(mask_i64), Some(zero_i64)],
        vec![mask_bool],
    ));
    let mut ck = Node::new(NodeId(1), "Cast", vec![Some(k_f8)], vec![k_f32]);
    ck.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(ck);
    let mut cv = Node::new(NodeId(2), "Cast", vec![Some(v_f8)], vec![v_f32]);
    cv.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cv);
    let mut attn = Node::new(
        NodeId(3),
        "Attention",
        vec![Some(q_id), Some(k_f32), Some(v_f32), Some(mask_bool)],
        vec![out_id],
    );
    attn.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(attn);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let vq: Vec<f32> = (0..heads * queries * depth)
        .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.08)
        .collect();
    let vk: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 13 + 7) % 19) as f64 - 9.0) * 0.07, opts))
        .collect();
    let vv: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 17 + 3) % 21) as f64 - 10.0) * 0.06, opts))
        .collect();
    let vmask: Vec<i64> = (0..queries * keys)
        .map(|idx| i64::from((idx % keys) <= (idx / keys)))
        .collect();
    let mut actual = vec![0.0_f32; heads * queries * depth];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(vq.as_ptr().cast()),
                DataType::Float32,
                &[1, heads, queries, depth],
                &[
                    (heads * queries * depth) as i64,
                    (queries * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vk.as_ptr().cast()),
                DataType::Float8E4M3FN,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vv.as_ptr().cast()),
                DataType::Float8E4M3FN,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vmask.as_ptr().cast()),
                DataType::Int64,
                &[1, 1, queries, keys],
                &[
                    (queries * keys) as i64,
                    (queries * keys) as i64,
                    keys as i64,
                    1,
                ],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, heads, queries, depth],
            &[
                (heads * queries * depth) as i64,
                (queries * depth) as i64,
                depth as i64,
                1,
            ],
            cpu,
        )],
    )?;
    let mut expected = vec![0.0f32; heads * queries * depth];
    for h in 0..heads {
        let kh = (h * kv_heads) / heads;
        for q in 0..queries {
            let mut scores = vec![f32::NEG_INFINITY; keys];
            let mut max_s = f32::NEG_INFINITY;
            for k in 0..keys {
                if vmask[q * keys + k] == 0 {
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..depth {
                    let qv = vq[(h * queries + q) * depth + d];
                    let kv = Float8::E4M3FN.decode(vk[(kh * keys + k) * depth + d]) as f32;
                    dot += qv * kv;
                }
                let s = dot * scale;
                scores[k] = s;
                max_s = max_s.max(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                } else {
                    *s = 0.0;
                }
            }
            for d in 0..depth {
                let mut acc = 0.0f32;
                for (k, &w) in scores.iter().enumerate() {
                    if w > 0.0 {
                        let vv_f = Float8::E4M3FN.decode(vv[(kh * keys + k) * depth + d]) as f32;
                        acc += (w / sum) * vv_f;
                    }
                }
                expected[(h * queries + q) * depth + d] = acc;
            }
        }
    }
    let tensor_ops = device.supports_tensor_ops()?;
    let tol = if tensor_ops { 2e-3 } else { 1e-4 };
    let max_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < tol,
        "PackedF8E4M3 prefill Attention mismatch: max_diff={max_diff} (tol={tol}, tensor_ops={tensor_ops})"
    );
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_visibility_large_width_zero_sram_matches_reference() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let (_path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;

    // Width > 65_536 forces the zero-SRAM direct device-memory visibility path
    // used for 128K..1M fixed-capacity sparse attention masks.
    let rows = 2usize;
    let width = 131_072usize;
    let count = 6usize;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let indices = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    graph.add_input(indices);

    let add_i64_scalar = |g: &mut Graph, val: i64| {
        let id = g.create_value(DataType::Int64, static_shape([]));
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![],
                val.to_le_bytes().to_vec(),
            ))),
        );
        id
    };
    let zero = add_i64_scalar(&mut graph, 0);
    let width_c = add_i64_scalar(&mut graph, width as i64);
    let last_c = add_i64_scalar(&mut graph, (width - 1) as i64);

    let shape_val = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_initializer(
        shape_val,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![3],
            [1i64, rows as i64, width as i64]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    let empty = graph.create_value(DataType::Int64, static_shape([1, rows, width]));
    let mut cos = Node::new(
        NodeId(0),
        "ConstantOfShape",
        vec![Some(shape_val)],
        vec![empty],
    );
    cos.attributes.insert(
        "value".into(),
        Attribute::Tensor(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            0i64.to_le_bytes().to_vec(),
        )),
    );
    graph.insert_node(cos);

    let low = graph.create_value(DataType::Bool, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(1),
        "GreaterOrEqual",
        vec![Some(indices), Some(zero)],
        vec![low],
    ));
    let high = graph.create_value(DataType::Bool, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Less",
        vec![Some(indices), Some(width_c)],
        vec![high],
    ));
    let valid = graph.create_value(DataType::Bool, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(3),
        "And",
        vec![Some(low), Some(high)],
        vec![valid],
    ));
    let updates = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    let mut cast = Node::new(NodeId(4), "Cast", vec![Some(valid)], vec![updates]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
    graph.insert_node(cast);

    let clamped_lo = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(5),
        "Max",
        vec![Some(indices), Some(zero)],
        vec![clamped_lo],
    ));
    let safe = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(6),
        "Min",
        vec![Some(clamped_lo), Some(last_c)],
        vec![safe],
    ));
    let counts = graph.create_value(DataType::Int64, static_shape([1, rows, width]));
    let mut scatter = Node::new(
        NodeId(7),
        "ScatterElements",
        vec![Some(empty), Some(safe), Some(updates)],
        vec![counts],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(-1));
    scatter
        .attributes
        .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    graph.insert_node(scatter);

    let mask_bool = graph.create_value(DataType::Bool, static_shape([1, rows, width]));
    graph.insert_node(Node::new(
        NodeId(8),
        "Greater",
        vec![Some(counts), Some(zero)],
        vec![mask_bool],
    ));
    let output = graph.create_value(DataType::Float32, static_shape([1, rows, width]));
    let mut out_cast = Node::new(NodeId(9), "Cast", vec![Some(mask_bool)], vec![output]);
    out_cast
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(out_cast);
    graph.add_output(output);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    // Row 0: boundary indices (0, 65535, 65536, 131071) + negative & OOB.
    // Row 1: duplicate indices + 1 + 99999 + OOB.
    let host_indices: Vec<i64> = vec![
        0, -1, 65_535, 65_536, 131_071, 131_072, // row 0
        1, 99_999, 99_999, 131_070, -42, 200_000, // row 1
    ];
    let mut actual = vec![0.0f32; rows * width];
    let cpu = DeviceId::cpu();
    kernel.execute(
        &[TensorView::new(
            DevicePtr(host_indices.as_ptr().cast()),
            DataType::Int64,
            &[1, rows, count],
            &[(rows * count) as i64, count as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, rows, width],
            &[(rows * width) as i64, width as i64, 1],
            cpu,
        )],
    )?;

    let mut expected = vec![0.0f32; rows * width];
    for r in 0..rows {
        for c in 0..count {
            let idx = host_indices[r * count + c];
            if idx >= 0 && (idx as usize) < width {
                expected[r * width + idx as usize] = 1.0;
            }
        }
    }
    assert_eq!(
        actual, expected,
        "large-width zero-SRAM visibility mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_scatter_in_place_host_alias_single_and_multi_row_matches_reference()
-> anyhow::Result<()> {
    use nxrt_ep_api::float8_cast::{CastAttributes, Float8};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Dim, Graph, Node, NodeId, TensorData, WeightRef,
        static_shape,
    };

    let (path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    // SAFETY: test-configured Drift Metal backend library.
    let shared = unsafe { crate::shared_tensor::SharedBackend::load(&path) }?;
    let opts =
        CastAttributes::defaults(19).resolve("Cast", DataType::Float32, DataType::Float8E4M3FN)?;

    // Use 2 * 64 * 64 = 8192 bytes (>= 4 KiB kMinBorrowableInputBytes) so
    // Metal registers both FP8 caches as zero-copy external mutable ports.
    let heads = 2usize;
    let capacity = 64usize;
    let width = 64usize;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let seq_sym = graph.intern_symbol("seq");
    let past_k = graph.create_named_value(
        "past_key",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let past_v = graph.create_named_value(
        "past_value",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let positions = graph.create_named_value(
        "positions",
        DataType::Int64,
        vec![Dim::Static(1), Dim::Symbolic(seq_sym)],
    );
    let upd_k_f32 = graph.create_named_value(
        "upd_k",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let upd_v_f32 = graph.create_named_value(
        "upd_v",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    graph.add_input(past_k);
    graph.add_input(past_v);
    graph.add_input(positions);
    graph.add_input(upd_k_f32);
    graph.add_input(upd_v_f32);

    let axes = graph.create_value(DataType::Int64, static_shape([2]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [1i64, 3i64]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    let unsq = graph.create_value(
        DataType::Int64,
        vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(seq_sym),
            Dim::Static(1),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(positions), Some(axes)],
        vec![unsq],
    ));
    let shape_k = graph.create_value(DataType::Int64, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Shape",
        vec![Some(upd_k_f32)],
        vec![shape_k],
    ));
    let indices = graph.create_value(
        DataType::Int64,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(2),
        "Expand",
        vec![Some(unsq), Some(shape_k)],
        vec![indices],
    ));
    let upd_k = graph.create_value(
        DataType::Float8E4M3FN,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let mut cast_k = Node::new(NodeId(3), "Cast", vec![Some(upd_k_f32)], vec![upd_k]);
    cast_k
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float8E4M3FN as i64));
    graph.insert_node(cast_k);

    let upd_v = graph.create_value(
        DataType::Float8E4M3FN,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let mut cast_v = Node::new(NodeId(4), "Cast", vec![Some(upd_v_f32)], vec![upd_v]);
    cast_v
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float8E4M3FN as i64));
    graph.insert_node(cast_v);

    let present_k = graph.create_named_value(
        "present_key",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let mut sc_k = Node::new(
        NodeId(5),
        "ScatterElements",
        vec![Some(past_k), Some(indices), Some(upd_k)],
        vec![present_k],
    );
    sc_k.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(sc_k);

    let present_v = graph.create_named_value(
        "present_value",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let mut sc_v = Node::new(
        NodeId(6),
        "ScatterElements",
        vec![Some(past_v), Some(indices), Some(upd_v)],
        vec![present_v],
    );
    sc_v.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(sc_v);

    graph.add_output(present_k);
    graph.add_output(present_v);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let symbolic = kernel
        .as_any()
        .downcast_ref::<crate::drift::graph::SymbolicGraph>()
        .expect("prepare returns SymbolicGraph for symbolic input dims");
    assert!(symbolic.supports_host_alias("past_key", "present_key", "positions", 2, 1));
    assert!(symbolic.supports_host_alias("past_value", "present_value", "positions", 2, 4));
    assert!(!symbolic.supports_host_alias("past_key", "present_key", "positions", 2, 0));
    assert!(!symbolic.supports_host_alias("past_key", "present_key", "positions", 1, 1));
    assert!(!symbolic.supports_host_alias("past_key", "present_key", "other", 2, 1));

    let numel = heads * capacity * width;
    let alloc_k = shared.allocate(vec![numel / 4])?;
    let alloc_v = shared.allocate(vec![numel / 4])?;
    let ptr_k = alloc_k.as_ptr().cast::<u8>();
    let ptr_v = alloc_v.as_ptr().cast::<u8>();
    let _scratch_k = crate::shared_tensor::SharedScratch::new(alloc_k);
    let _scratch_v = crate::shared_tensor::SharedScratch::new(alloc_v);

    // Seed sentinel bytes in both aliased MetalSharedTensor buffers.
    let mut expected_k: Vec<u8> = (0..numel).map(|i| ((i * 7 + 3) % 120) as u8).collect();
    let mut expected_v: Vec<u8> = (0..numel).map(|i| ((i * 11 + 5) % 120) as u8).collect();
    // SAFETY: exclusive test ownership of live MetalSharedTensor buffers.
    unsafe {
        std::ptr::copy_nonoverlapping(expected_k.as_ptr(), ptr_k, numel);
        std::ptr::copy_nonoverlapping(expected_v.as_ptr(), ptr_v, numel);
    }

    let cpu = DeviceId::cpu();
    let cache_shape = [1, heads, capacity, width];
    let cache_strides = [
        (heads * capacity * width) as i64,
        (capacity * width) as i64,
        width as i64,
        1,
    ];
    let run_step = |pos: &[i64], uk: &[f32], uv: &[f32]| -> anyhow::Result<()> {
        let seq = pos.len();
        let upd_shape = [1, heads, seq, width];
        let upd_strides = [
            (heads * seq * width) as i64,
            (seq * width) as i64,
            width as i64,
            1,
        ];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(ptr_k.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(ptr_v.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(pos.as_ptr().cast()),
                    DataType::Int64,
                    &[1, seq],
                    &[seq as i64, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uk.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uv.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    cpu,
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(ptr_k.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
                TensorMut::new(
                    DevicePtrMut(ptr_v.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
            ],
        )?;
        Ok(())
    };

    // 1) Multi-row prefill (S = 4) at rows [2, 3, 4, 5].
    let prefill_pos = [2i64, 3, 4, 5];
    let prefill_uk: Vec<f32> = (0..heads * 4 * width)
        .map(|i| ((i as f32 * 0.13).sin()) * 6.0)
        .collect();
    let prefill_uv: Vec<f32> = (0..heads * 4 * width)
        .map(|i| ((i as f32 * 0.17).cos()) * 4.0)
        .collect();
    run_step(&prefill_pos, &prefill_uk, &prefill_uv)?;
    for h in 0..heads {
        for (u, &row) in prefill_pos.iter().enumerate() {
            for d in 0..width {
                let src = (h * 4 + u) * width + d;
                let dst = (h * capacity + row as usize) * width + d;
                expected_k[dst] = Float8::E4M3FN.encode(f64::from(prefill_uk[src]), opts);
                expected_v[dst] = Float8::E4M3FN.encode(f64::from(prefill_uv[src]), opts);
            }
        }
    }
    // SAFETY: synchronous execution finished; compare full buffers including untouched rows.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_k, numel) },
        expected_k
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_v, numel) },
        expected_v
    );

    // 2) Single-row decode (S = 1) at row 6.
    let decode_pos = [6i64];
    let decode_uk: Vec<f32> = (0..heads * width)
        .map(|i| ((i as f32 * 0.29).sin()) * 3.5)
        .collect();
    let decode_uv: Vec<f32> = (0..heads * width)
        .map(|i| ((i as f32 * 0.31).cos()) * 2.5)
        .collect();
    run_step(&decode_pos, &decode_uk, &decode_uv)?;
    for h in 0..heads {
        for d in 0..width {
            let src = h * width + d;
            let dst = (h * capacity + 6) * width + d;
            expected_k[dst] = Float8::E4M3FN.encode(f64::from(decode_uk[src]), opts);
            expected_v[dst] = Float8::E4M3FN.encode(f64::from(decode_uv[src]), opts);
        }
    }
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_k, numel) },
        expected_k
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_v, numel) },
        expected_v
    );

    // 3) Out-of-bounds single-row index must error and leave every byte untouched.
    assert!(run_step(&[capacity as i64], &decode_uk, &decode_uv).is_err());
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_k, numel) },
        expected_k
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_v, numel) },
        expected_v
    );
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_sparse_indexed_attention_decode_and_prefill_matches_reference() -> anyhow::Result<()> {
    use nxrt_ep_api::float8_cast::{CastAttributes, Float8};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let (_path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    let device = metal_device()?;
    let tensor_ops = device.supports_tensor_ops()?;
    let opts =
        CastAttributes::defaults(19).resolve("Cast", DataType::Float32, DataType::Float8E4M3FN)?;
    let cpu = DeviceId::cpu();

    // Test both single-query decode (S=1) and multi-query prefill (S=6, including
    // an all-invalid row, duplicate indices, negative & OOB indices, and Qwen4's
    // exact W=2052, D=256 geometry exercising slot_w=4096 and multi-item chunks).
    let (heads, kv_heads, keys, depth, count) = (16usize, 2usize, 16_384usize, 256usize, 2052usize);
    let scale = 1.0f32 / (depth as f32).sqrt();

    let vk: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 13 + 7) % 19) as f64 - 9.0) * 0.07, opts))
        .collect();
    let vv: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 17 + 3) % 21) as f64 - 10.0) * 0.06, opts))
        .collect();

    for queries in [1usize, 6usize] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
        let k_f8 = graph.create_value(
            DataType::Float8E4M3FN,
            static_shape([1, kv_heads, keys, depth]),
        );
        let v_f8 = graph.create_value(
            DataType::Float8E4M3FN,
            static_shape([1, kv_heads, keys, depth]),
        );
        let idx_id = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        graph.add_input(q_id);
        graph.add_input(k_f8);
        graph.add_input(v_f8);
        graph.add_input(idx_id);

        let add_i64_scalar = |g: &mut Graph, val: i64| {
            let id = g.create_value(DataType::Int64, static_shape([]));
            g.set_initializer(
                id,
                WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![],
                    val.to_le_bytes().to_vec(),
                ))),
            );
            id
        };
        let zero = add_i64_scalar(&mut graph, 0);
        let width_c = add_i64_scalar(&mut graph, keys as i64);
        let last_c = add_i64_scalar(&mut graph, (keys - 1) as i64);
        let shape_val = graph.create_value(DataType::Int64, static_shape([3]));
        graph.set_initializer(
            shape_val,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [1i64, queries as i64, keys as i64]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            ))),
        );
        let unsq_axes = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            unsq_axes,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                1i64.to_le_bytes().to_vec(),
            ))),
        );

        let empty = graph.create_value(DataType::Int64, static_shape([1, queries, keys]));
        let mut cos = Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(shape_val)],
            vec![empty],
        );
        cos.attributes.insert(
            "value".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                0i64.to_le_bytes().to_vec(),
            )),
        );
        graph.insert_node(cos);
        let low = graph.create_value(DataType::Bool, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(1),
            "GreaterOrEqual",
            vec![Some(idx_id), Some(zero)],
            vec![low],
        ));
        let high = graph.create_value(DataType::Bool, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(2),
            "Less",
            vec![Some(idx_id), Some(width_c)],
            vec![high],
        ));
        let valid = graph.create_value(DataType::Bool, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(3),
            "And",
            vec![Some(low), Some(high)],
            vec![valid],
        ));
        let updates = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        let mut c_upd = Node::new(NodeId(4), "Cast", vec![Some(valid)], vec![updates]);
        c_upd
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
        graph.insert_node(c_upd);
        let clo = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(5),
            "Max",
            vec![Some(idx_id), Some(zero)],
            vec![clo],
        ));
        let safe = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(6),
            "Min",
            vec![Some(clo), Some(last_c)],
            vec![safe],
        ));
        let counts = graph.create_value(DataType::Int64, static_shape([1, queries, keys]));
        let mut sc = Node::new(
            NodeId(7),
            "ScatterElements",
            vec![Some(empty), Some(safe), Some(updates)],
            vec![counts],
        );
        sc.attributes.insert("axis".into(), Attribute::Int(-1));
        sc.attributes
            .insert("reduction".into(), Attribute::String(b"add".to_vec()));
        graph.insert_node(sc);
        let vis = graph.create_value(DataType::Bool, static_shape([1, queries, keys]));
        graph.insert_node(Node::new(
            NodeId(8),
            "Greater",
            vec![Some(counts), Some(zero)],
            vec![vis],
        ));
        let mask_4d = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
        graph.insert_node(Node::new(
            NodeId(9),
            "Unsqueeze",
            vec![Some(vis), Some(unsq_axes)],
            vec![mask_4d],
        ));

        let k_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
        let mut ck = Node::new(NodeId(10), "Cast", vec![Some(k_f8)], vec![k_f32]);
        ck.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(ck);
        let v_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
        let mut cv = Node::new(NodeId(11), "Cast", vec![Some(v_f8)], vec![v_f32]);
        cv.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cv);

        let out_id =
            graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
        let mut attn = Node::new(
            NodeId(12),
            "Attention",
            vec![Some(q_id), Some(k_f32), Some(v_f32), Some(mask_4d)],
            vec![out_id],
        );
        attn.attributes
            .insert("scale".into(), Attribute::Float(scale));
        graph.insert_node(attn);
        graph.add_output(out_id);

        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        let vq: Vec<f32> = (0..heads * queries * depth)
            .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let mut host_idx = vec![-1i64; queries * count];
        for q in 0..queries {
            if q == 3 {
                // All-invalid row must produce exact zeros.
                continue;
            }
            for c in 0..count {
                host_idx[q * count + c] = if c % 11 == 0 {
                    -5
                } else if c % 13 == 0 {
                    keys as i64 + 7
                } else if c % 7 == 0 {
                    // Duplicate an earlier index
                    ((q * 37 + (c / 2) * 19) % keys) as i64
                } else {
                    ((q * 53 + (count - 1 - c) * 29) % keys) as i64
                };
            }
        }
        let mut actual = vec![0.0f32; heads * queries * depth];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(vq.as_ptr().cast()),
                    DataType::Float32,
                    &[1, heads, queries, depth],
                    &[
                        (heads * queries * depth) as i64,
                        (queries * depth) as i64,
                        depth as i64,
                        1,
                    ],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(vk.as_ptr().cast()),
                    DataType::Float8E4M3FN,
                    &[1, kv_heads, keys, depth],
                    &[
                        (kv_heads * keys * depth) as i64,
                        (keys * depth) as i64,
                        depth as i64,
                        1,
                    ],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(vv.as_ptr().cast()),
                    DataType::Float8E4M3FN,
                    &[1, kv_heads, keys, depth],
                    &[
                        (kv_heads * keys * depth) as i64,
                        (keys * depth) as i64,
                        depth as i64,
                        1,
                    ],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(host_idx.as_ptr().cast()),
                    DataType::Int64,
                    &[1, queries, count],
                    &[(queries * count) as i64, count as i64, 1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, heads, queries, depth],
                &[
                    (heads * queries * depth) as i64,
                    (queries * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            )],
        )?;

        let mut expected = vec![0.0f32; heads * queries * depth];
        for q in 0..queries {
            let mut uniq: Vec<usize> = host_idx[q * count..(q + 1) * count]
                .iter()
                .copied()
                .filter(|&k| k >= 0 && (k as usize) < keys)
                .map(|k| k as usize)
                .collect();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.is_empty() {
                continue;
            }
            for h in 0..heads {
                let kh = (h * kv_heads) / heads;
                let mut scores = Vec::with_capacity(uniq.len());
                let mut max_s = f32::NEG_INFINITY;
                for &k in &uniq {
                    let mut dot = 0.0f32;
                    for d in 0..depth {
                        let qv = vq[(h * queries + q) * depth + d];
                        let kv = Float8::E4M3FN.decode(vk[(kh * keys + k) * depth + d]) as f32;
                        dot += qv * kv;
                    }
                    let s = dot * scale;
                    scores.push(s);
                    max_s = max_s.max(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..depth {
                    let mut acc = 0.0f32;
                    for (&k, &w) in uniq.iter().zip(&exps) {
                        let vv_f = Float8::E4M3FN.decode(vv[(kh * keys + k) * depth + d]) as f32;
                        acc += (w / sum) * vv_f;
                    }
                    expected[(h * queries + q) * depth + d] = acc;
                }
            }
        }
        let tol = if queries > 1 && tensor_ops {
            2e-3
        } else {
            1e-4
        };
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "sparse-indexed Attention produced nonfinite output (queries={queries}, tensor_ops={tensor_ops})"
        );
        let max_diff = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < tol,
            "sparse-indexed Attention mismatch (queries={queries}, tensor_ops={tensor_ops}): max_diff={max_diff} (tol={tol})"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_half_direct_and_splitk_gemm_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, packed_matmul::HALF_OP, static_shape,
    };

    let device = metal_device()?;
    let tensor_ops = device.supports_tensor_ops()?;

    // Covers:
    // - (32, 32) tile with odd rows & odd columns (cols % 4 != 0)
    // - (64, 32) tile with tail rows & tail cols + shared activation packing reuse
    // - (64, 64) tile with tail rows & tail cols
    // - Split-K3 (depth=12288, rows=37, cols=64) and Split-K4 (depth=8192, rows=64, cols=32)
    let cases = [
        (17usize, 19usize, 128usize, false),
        (55, 45, 128, true),
        (135, 70, 128, false),
        (37, 64, 12288, false),
        (64, 32, 8192, false),
    ];

    for dtype in [DataType::BFloat16, DataType::Float16] {
        for &(rows, cols, depth, dual_projection) in &cases {
            let make_weights = |seed: usize| -> (Vec<u8>, Vec<f32>) {
                let mut bytes = Vec::with_capacity(cols * depth * 2);
                let mut f32s = vec![0.0f32; cols * depth];
                for c in 0..cols {
                    for k in 0..depth {
                        let raw = (((c * 17 + k * 13 + seed * 7) % 19) as f32 - 9.0) * 0.02;
                        let (bits, exact) = if dtype == DataType::BFloat16 {
                            let b = half::bf16::from_f32(raw);
                            (b.to_bits(), b.to_f32())
                        } else {
                            let h = half::f16::from_f32(raw);
                            (h.to_bits(), h.to_f32())
                        };
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        f32s[c * depth + k] = exact;
                    }
                }
                (bytes, f32s)
            };

            let (w0_bytes, w0_f32) = make_weights(1);
            let mut bw0 = device.allocate(w0_bytes.len(), true)?;
            bw0.host_bytes()?.copy_from_slice(&w0_bytes);

            let mut graph = ir();
            graph.set_opset_import(RUNTIME_DOMAIN, 1);
            let x_id = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
            let w0_id = graph.create_value(dtype, static_shape([cols, depth]));
            let y0_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
            graph.add_input(x_id);
            graph.add_input(w0_id);
            graph.add_output(y0_id);
            let mut n0 = Node::new(
                NodeId(0),
                HALF_OP,
                vec![Some(x_id), Some(w0_id)],
                vec![y0_id],
            );
            n0.set_domain(RUNTIME_DOMAIN);
            n0.version = Some(1);
            n0.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![cols as i64, depth as i64]),
            );
            n0.attributes
                .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
            graph.insert_node(n0);

            let second = if dual_projection {
                let (w1_bytes, w1_f32) = make_weights(2);
                let mut bw1 = device.allocate(w1_bytes.len(), true)?;
                bw1.host_bytes()?.copy_from_slice(&w1_bytes);
                let w1_id = graph.create_value(dtype, static_shape([cols, depth]));
                let y1_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
                graph.add_input(w1_id);
                graph.add_output(y1_id);
                let mut n1 = Node::new(
                    NodeId(1),
                    HALF_OP,
                    vec![Some(x_id), Some(w1_id)],
                    vec![y1_id],
                );
                n1.set_domain(RUNTIME_DOMAIN);
                n1.version = Some(1);
                n1.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![cols as i64, depth as i64]),
                );
                n1.attributes
                    .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
                graph.insert_node(n1);
                Some((bw1, w1_bytes.len(), w1_f32))
            } else {
                None
            };

            let executable = crate::drift::graph::compile(&device, &graph)?;
            let vx: Vec<f32> = (0..rows * depth)
                .map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.02)
                .collect();
            let vx_quant: Vec<f32> = vx
                .iter()
                .map(|&v| {
                    if dtype == DataType::BFloat16 {
                        half::bf16::from_f32(v).to_f32()
                    } else {
                        half::f16::from_f32(v).to_f32()
                    }
                })
                .collect();
            let bx = shared(&device, &vx)?;
            let mut by0 = shared(&device, &vec![f32::NAN; rows * cols])?;
            let mut by1 = if second.is_some() {
                Some(shared(&device, &vec![f32::NAN; rows * cols])?)
            } else {
                None
            };

            if let (Some((bw1, w1_len, _)), Some(by1_buf)) = (&second, &mut by1) {
                device.execute(&[Dispatch {
                    executable: &executable,
                    inputs: &[
                        bx.span(0..vx.len() * 4)?,
                        bw0.span(0..w0_bytes.len())?,
                        bw1.span(0..*w1_len)?,
                    ],
                    outputs: &[
                        by0.span(0..rows * cols * 4)?,
                        by1_buf.span(0..rows * cols * 4)?,
                    ],
                }])?;
            } else {
                device.execute(&[Dispatch {
                    executable: &executable,
                    inputs: &[bx.span(0..vx.len() * 4)?, bw0.span(0..w0_bytes.len())?],
                    outputs: &[by0.span(0..rows * cols * 4)?],
                }])?;
            }

            let compute_ref = |w_f32: &[f32]| -> Vec<f32> {
                let mut expected = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        let mut acc = 0.0f32;
                        for k in 0..depth {
                            acc += vx_quant[r * depth + k] * w_f32[c * depth + k];
                        }
                        expected[r * cols + c] = acc;
                    }
                }
                expected
            };

            let tol = if depth >= 8192 {
                2e-2
            } else if dtype == DataType::BFloat16 {
                5e-3
            } else {
                2e-3
            };
            let exp0 = compute_ref(&w0_f32);
            let diff0 = max_abs_difference(by0.host_bytes()?, &exp0);
            assert!(
                diff0.is_finite() && diff0 < tol,
                "direct/splitK GEMM mismatch (dtype={dtype:?}, rows={rows}, cols={cols}, depth={depth}, tensor_ops={tensor_ops}): max_abs={diff0} (tol={tol})"
            );
            if let (Some((_, _, w1_f32)), Some(by1_buf)) = (&second, &mut by1) {
                let exp1 = compute_ref(w1_f32);
                let diff1 = max_abs_difference(by1_buf.host_bytes()?, &exp1);
                assert!(
                    diff1.is_finite() && diff1 < tol,
                    "dual-projection cached pack_half_rowmajor mismatch (dtype={dtype:?}): max_abs={diff1} (tol={tol})"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_tensor_scatter_whole_graph_linear_circular_and_in_place_kv() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, static_shape};

    let (path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    // SAFETY: test-configured Drift Metal backend library.
    let shared = unsafe { crate::shared_tensor::SharedBackend::load(&path) }?;
    let cpu = nxrt_ep_api::DeviceId::cpu();

    // 1. Out-of-place linear & circular with batch=2, sequence=3, capacity=8 (FP32) + OOB rejection.
    for circular in [false, true] {
        let (batch, heads, capacity, seq, width) = (2usize, 2usize, 8usize, 3usize, 4usize);
        let mut graph = ir();
        graph.set_opset_import(String::new(), 24);
        let past = graph.create_value(
            DataType::Float32,
            static_shape([batch, heads, capacity, width]),
        );
        let upd = graph.create_value(DataType::Float32, static_shape([batch, heads, seq, width]));
        let idx = graph.create_value(DataType::Int64, static_shape([batch]));
        let present = graph.create_value(
            DataType::Float32,
            static_shape([batch, heads, capacity, width]),
        );
        for id in [past, upd, idx] {
            graph.add_input(id);
        }
        graph.add_output(present);
        let mut ts = Node::new(
            NodeId(0),
            "TensorScatter",
            vec![Some(past), Some(upd), Some(idx)],
            vec![present],
        );
        ts.attributes.insert("axis".into(), Attribute::Int(-2));
        ts.attributes.insert(
            "mode".into(),
            Attribute::String(if circular { "circular" } else { "linear" }.into()),
        );
        graph.insert_node(ts);

        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        let past_data: Vec<f32> = (0..batch * heads * capacity * width)
            .map(|i| i as f32 * 0.25)
            .collect();
        let upd_data: Vec<f32> = (0..batch * heads * seq * width)
            .map(|i| 100.0 + i as f32)
            .collect();
        let write_idx: [i64; 2] = if circular { [6, 17] } else { [2, 5] };
        let mut out_data = vec![f32::NAN; past_data.len()];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(past_data.as_ptr().cast()),
                    DataType::Float32,
                    &[batch, heads, capacity, width],
                    &[
                        (heads * capacity * width) as i64,
                        (capacity * width) as i64,
                        width as i64,
                        1,
                    ],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(upd_data.as_ptr().cast()),
                    DataType::Float32,
                    &[batch, heads, seq, width],
                    &[
                        (heads * seq * width) as i64,
                        (seq * width) as i64,
                        width as i64,
                        1,
                    ],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(write_idx.as_ptr().cast()),
                    DataType::Int64,
                    &[batch],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out_data.as_mut_ptr().cast()),
                DataType::Float32,
                &[batch, heads, capacity, width],
                &[
                    (heads * capacity * width) as i64,
                    (capacity * width) as i64,
                    width as i64,
                    1,
                ],
                cpu,
            )],
        )?;
        let mut expected = past_data.clone();
        for (b, &w_idx) in write_idx.iter().enumerate() {
            let start = (w_idx as usize) % capacity;
            for h in 0..heads {
                for u in 0..seq {
                    let pos = if circular {
                        (start + u) % capacity
                    } else {
                        start + u
                    };
                    for d in 0..width {
                        let dst = (((b * heads + h) * capacity + pos) * width) + d;
                        let src = (((b * heads + h) * seq + u) * width) + d;
                        expected[dst] = upd_data[src];
                    }
                }
            }
        }
        assert_eq!(
            out_data, expected,
            "TensorScatter mismatch (circular={circular})"
        );

        // A failed checked graph must recover the full-width index diagnostic
        // from the original host input without publishing staged output.
        let invalid_linear = [(capacity - seq + 1) as i64, i64::MAX];
        let invalid_indices: &[i64] = if circular {
            &[i64::MIN]
        } else {
            &invalid_linear
        };
        let committed = out_data.clone();
        for &invalid in invalid_indices {
            let bad_idx = [0_i64, invalid];
            let err = kernel.execute(
                &[
                    TensorView::new(
                        DevicePtr(past_data.as_ptr().cast()),
                        DataType::Float32,
                        &[batch, heads, capacity, width],
                        &[
                            (heads * capacity * width) as i64,
                            (capacity * width) as i64,
                            width as i64,
                            1,
                        ],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(upd_data.as_ptr().cast()),
                        DataType::Float32,
                        &[batch, heads, seq, width],
                        &[
                            (heads * seq * width) as i64,
                            (seq * width) as i64,
                            width as i64,
                            1,
                        ],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(bad_idx.as_ptr().cast()),
                        DataType::Int64,
                        &[batch],
                        &[1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(out_data.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[batch, heads, capacity, width],
                    &[
                        (heads * capacity * width) as i64,
                        (capacity * width) as i64,
                        width as i64,
                        1,
                    ],
                    cpu,
                )],
            );
            let error = err.expect_err("invalid TensorScatter index must fail");
            assert!(
                error
                    .to_string()
                    .contains(&format!("write_indices[1]={invalid}")),
                "expected the full write index {invalid} for circular={circular}: {error}"
            );
            assert_eq!(
                out_data, committed,
                "invalid write index {invalid} published output (circular={circular})"
            );
        }
    }

    // 2. Symbolic paired FP16 K+V TensorScatter with Cast(FP32->FP16) fusion
    //    and zero-copy in-place MetalSharedTensor host aliasing (prefill S=4 + decode S=1).
    let (heads, capacity, width) = (2usize, 64usize, 64usize);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let seq_sym = graph.intern_symbol("seq");
    let past_k = graph.create_named_value(
        "past_key",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    let past_v = graph.create_named_value(
        "past_value",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    let upd_k_f32 = graph.create_value(
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let upd_v_f32 = graph.create_value(
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let write_pos = graph.create_named_value("write_indices", DataType::Int64, static_shape([1]));
    let upd_k_f16 = graph.create_value(
        DataType::Float16,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let upd_v_f16 = graph.create_value(
        DataType::Float16,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let present_k = graph.create_named_value(
        "present_key",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    let present_v = graph.create_named_value(
        "present_value",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    for id in [past_k, past_v, upd_k_f32, upd_v_f32, write_pos] {
        graph.add_input(id);
    }
    graph.set_outputs(vec![present_k, present_v]);

    let mut ck = Node::new(NodeId(0), "Cast", vec![Some(upd_k_f32)], vec![upd_k_f16]);
    ck.attributes
        .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
    graph.insert_node(ck);
    let mut cv = Node::new(NodeId(1), "Cast", vec![Some(upd_v_f32)], vec![upd_v_f16]);
    cv.attributes
        .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
    graph.insert_node(cv);
    let mut tsk = Node::new(
        NodeId(2),
        "TensorScatter",
        vec![Some(past_k), Some(upd_k_f16), Some(write_pos)],
        vec![present_k],
    );
    tsk.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(tsk);
    let mut tsv = Node::new(
        NodeId(3),
        "TensorScatter",
        vec![Some(past_v), Some(upd_v_f16), Some(write_pos)],
        vec![present_v],
    );
    tsv.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(tsv);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let symbolic = kernel
        .as_any()
        .downcast_ref::<crate::drift::graph::SymbolicGraph>()
        .expect("prepare returns SymbolicGraph");
    assert!(symbolic.supports_host_alias("past_key", "present_key", "write_indices", 2, 1));
    assert!(symbolic.supports_host_alias("past_value", "present_value", "write_indices", 2, 4));

    let numel = heads * capacity * width;
    let alloc_k = shared.allocate(vec![numel / 2])?; // FP16 words in u32 -> 2 f16 per u32
    let alloc_v = shared.allocate(vec![numel / 2])?;
    let ptr_k = alloc_k.as_ptr().cast::<u8>();
    let ptr_v = alloc_v.as_ptr().cast::<u8>();
    let _scratch_k = crate::shared_tensor::SharedScratch::new(alloc_k);
    let _scratch_v = crate::shared_tensor::SharedScratch::new(alloc_v);
    // SAFETY: newly allocated host-visible MetalSharedTensor buffers cover `numel * 2` bytes.
    let (buf_k, buf_v) = unsafe {
        (
            std::slice::from_raw_parts_mut(ptr_k.cast::<u16>(), numel),
            std::slice::from_raw_parts_mut(ptr_v.cast::<u16>(), numel),
        )
    };
    buf_k.fill(half::f16::from_f32(-1.0).to_bits());
    buf_v.fill(half::f16::from_f32(-2.0).to_bits());

    let kv_strides = [
        (heads * capacity * width) as i64,
        (capacity * width) as i64,
        width as i64,
        1,
    ];
    for (seq, start) in [(4usize, 0i64), (1usize, 4i64)] {
        let uk: Vec<f32> = (0..heads * seq * width)
            .map(|i| (i as f32) * 0.01 + start as f32)
            .collect();
        let uv: Vec<f32> = (0..heads * seq * width)
            .map(|i| (i as f32) * 0.02 + 10.0 + start as f32)
            .collect();
        let u_strides = [
            (heads * seq * width) as i64,
            (seq * width) as i64,
            width as i64,
            1,
        ];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(ptr_k.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(ptr_v.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uk.as_ptr().cast()),
                    DataType::Float32,
                    &[1, heads, seq, width],
                    &u_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uv.as_ptr().cast()),
                    DataType::Float32,
                    &[1, heads, seq, width],
                    &u_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr((&start as *const i64).cast()),
                    DataType::Int64,
                    &[1],
                    &[1],
                    cpu,
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(ptr_k.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
                TensorMut::new(
                    DevicePtrMut(ptr_v.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
            ],
        )?;
        for h in 0..heads {
            for u in 0..seq {
                for d in 0..width {
                    let dst = (h * capacity + start as usize + u) * width + d;
                    let src = (h * seq + u) * width + d;
                    assert_eq!(buf_k[dst], half::f16::from_f32(uk[src]).to_bits());
                    assert_eq!(buf_v[dst], half::f16::from_f32(uv[src]).to_bits());
                }
            }
            // Untouched slot 5 must retain its sentinel.
            assert_eq!(
                buf_k[(h * capacity + 5) * width],
                half::f16::from_f32(-1.0).to_bits()
            );
            assert_eq!(
                buf_v[(h * capacity + 5) * width],
                half::f16::from_f32(-2.0).to_bits()
            );
        }
    }

    // 3. Chained TensorScatter (second consumes first's output) must not be
    //    incorrectly paired and must produce the second overwrite cleanly.
    {
        let mut chain = Graph::new();
        chain.set_opset_import(String::new(), 24);
        let past = chain.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
        let u1 = chain.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
        let u2 = chain.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
        let idx = chain.create_value(DataType::Int64, static_shape([1]));
        let mid = chain.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
        let out = chain.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
        for id in [past, u1, u2, idx] {
            chain.add_input(id);
        }
        chain.add_output(out);
        let mut n0 = Node::new(
            NodeId(0),
            "TensorScatter",
            vec![Some(past), Some(u1), Some(idx)],
            vec![mid],
        );
        n0.attributes.insert("axis".into(), Attribute::Int(2));
        chain.insert_node(n0);
        let mut n1 = Node::new(
            NodeId(1),
            "TensorScatter",
            vec![Some(mid), Some(u2), Some(idx)],
            vec![out],
        );
        n1.attributes.insert("axis".into(), Attribute::Int(2));
        chain.insert_node(n1);
        let k = crate::drift::graph::prepare(backend.primitive_api.clone(), &chain)?;
        let past_v = [1.0f32; 64];
        let u1_v = [2.0f32; 8];
        let u2_v = [3.0f32; 8];
        let idx_v = [2i64];
        let mut out_v = vec![f32::NAN; 64];
        k.execute(
            &[
                TensorView::new(
                    DevicePtr(past_v.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 8, 4],
                    &[64, 32, 4, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(u1_v.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 1, 4],
                    &[8, 4, 4, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(u2_v.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 1, 4],
                    &[8, 4, 4, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(idx_v.as_ptr().cast()),
                    DataType::Int64,
                    &[1],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out_v.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 2, 8, 4],
                &[64, 32, 4, 1],
                cpu,
            )],
        )?;
        for h in 0..2 {
            for pos in 0..8 {
                let want = if pos == 2 { 3.0f32 } else { 1.0f32 };
                for d in 0..4 {
                    assert_eq!(out_v[(h * 8 + pos) * 4 + d], want);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn admits_source_allows_verified_gguf_model_functions_and_rejects_shadowed_primitives() {
    use nxrt_ir::{
        DataType, Graph, ModelFunction, ModelFunctionKey, Node, NodeId, onnx::FunctionProto,
        static_shape,
    };

    // Unused model_functions entry must not cause admits_source to reject a valid graph.
    let mut graph = Graph::new();
    graph.ensure_opset_import("", 24);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 4]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let unused_decl = FunctionProto {
        domain: "example.unused".into(),
        name: "Helper".into(),
        ..Default::default()
    };
    graph.model_functions.insert(
        ModelFunctionKey::from_function(&unused_decl),
        ModelFunction {
            declaration: unused_decl,
            body: Graph::new(),
        },
    );
    assert!(
        crate::drift::graph::admits_source(&graph),
        "unused model_functions should not fail admits_source"
    );

    // Shadowing a called primitive (Relu) in model_functions must fail closed.
    let shadow_decl = FunctionProto {
        domain: String::new(),
        name: "Relu".into(),
        ..Default::default()
    };
    graph.model_functions.insert(
        ModelFunctionKey::from_function(&shadow_decl),
        ModelFunction {
            declaration: shadow_decl,
            body: Graph::new(),
        },
    );
    assert!(
        !crate::drift::graph::admits_source(&graph),
        "shadowing a called primitive in model_functions must fail closed"
    );
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_q4k_and_q6k_simdgroup_gemv_match_cpu_reference() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef,
        dequantize_packed::Format, static_shape,
    };

    let (_, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    let cpu = DeviceId::cpu();

    // Non-multiple-of-4 N (13) and multi-superblock K (512 = 2 * 256) exercise
    // both the 4-column SIMD-group fast path and the tail-column guard.
    let n = 13usize;
    let k = 512usize;
    let x_f32: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.037).sin()) * 0.5).collect();

    for (fmt_name, fmt, blk_bytes) in [
        ("Q4_K", Format::Q4K, 144usize),
        ("Q6_K", Format::Q6K, 210usize),
    ] {
        let blocks_per_row = k / 256;
        let row_bytes = blocks_per_row * blk_bytes;
        let mut w_bytes = vec![0u8; n * row_bytes];
        for row in 0..n {
            for b in 0..blocks_per_row {
                let off = row * row_bytes + b * blk_bytes;
                if fmt_name == "Q4_K" {
                    // Valid positive FP16 d and dmin + varied scales & qs.
                    let d = half::f16::from_f32(0.05 + 0.01 * ((row + b) % 5) as f32).to_le_bytes();
                    let dmin = half::f16::from_f32(0.01 * ((row + 1) % 3) as f32).to_le_bytes();
                    w_bytes[off..off + 2].copy_from_slice(&d);
                    w_bytes[off + 2..off + 4].copy_from_slice(&dmin);
                    for i in 4..blk_bytes {
                        w_bytes[off + i] = ((row * 31 + b * 17 + i * 13) & 0xff) as u8;
                    }
                } else {
                    // Q6_K: ql[128], qh[64], scales[16], d[2] at offset 208.
                    for i in 0..208 {
                        w_bytes[off + i] = ((row * 29 + b * 19 + i * 7) & 0xff) as u8;
                    }
                    let d =
                        half::f16::from_f32(0.02 + 0.005 * ((row + b) % 4) as f32).to_le_bytes();
                    w_bytes[off + 208..off + 210].copy_from_slice(&d);
                }
            }
        }

        let mut graph = Graph::new();
        graph.ensure_opset_import("", 24);
        graph.ensure_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        let x_id = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, k]));
        let w_id = graph.create_named_value("w", DataType::Uint8, static_shape([n * row_bytes]));
        let y_id = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, n]));
        graph.add_input(x_id);
        graph.set_initializer(
            w_id,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![n * row_bytes],
                w_bytes.clone(),
            ))),
        );
        graph.add_output(y_id);
        let mut node = Node::new(
            NodeId(0),
            nxrt_ir::packed_matmul::OP,
            vec![Some(x_id), Some(w_id)],
            vec![y_id],
        );
        node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes.insert(
            "format".into(),
            Attribute::String(fmt.name().as_bytes().to_vec()),
        );
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        graph.insert_node(node);

        // Compute CPU reference directly via Native CPU EP on the exact same graph.
        let mut cpu_session = nxrt_session::InferenceSession::builder()
            .model_graph_with_keyed_weights(graph.clone(), Vec::new())
            .device(nxrt_session::DevicePreference::Cpu)
            .build()?;
        let x_tensor = nxrt_session::Tensor::from_f32(&[1, 1, k], &x_f32)?;
        let cpu_out = cpu_session.run(&[("x", &x_tensor)])?;
        let expected = cpu_out[0].to_vec_f32();

        assert!(
            crate::drift::graph::admits_source(&graph),
            "{fmt_name} whole-graph GEMV must be admitted"
        );
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        let mut actual = vec![f32::NAN; n];
        kernel.execute(
            &[TensorView::new(
                DevicePtr(x_f32.as_ptr().cast()),
                DataType::Float32,
                &[1, 1, k],
                &[k as i64, k as i64, 1],
                cpu,
            )],
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 1, n],
                &[n as i64, n as i64, 1],
                cpu,
            )],
        )?;

        let max_err = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(
            actual.iter().all(|v| v.is_finite()) && max_err < 1e-3,
            "{fmt_name} Metal SIMD-group GEMV mismatch: max_err={max_err} actual={actual:?} expected={expected:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_whole_graph_rotary_gelu_layernorm_and_grouped_conv_match_cpu_reference()
-> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let (_, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    let cpu = DeviceId::cpu();

    // 1. Whole-graph RotaryEmbedding (interleaved=0) -> LayerNormalization -> Gelu.
    let seq = 3usize;
    let heads = 2usize;
    let hd = 8usize;
    let x_vals: Vec<f32> = (0..seq * heads * hd)
        .map(|i| ((i as f32 * 0.13).cos()) * 0.7)
        .collect();
    let cos_vals: Vec<f32> = (0..seq * (hd / 2))
        .map(|i| (i as f32 * 0.21).cos())
        .collect();
    let sin_vals: Vec<f32> = (0..seq * (hd / 2))
        .map(|i| (i as f32 * 0.21).sin())
        .collect();
    let gamma: Vec<f32> = (0..hd).map(|i| 0.8 + 0.05 * i as f32).collect();
    let beta: Vec<f32> = (0..hd).map(|i| -0.1 + 0.03 * i as f32).collect();

    let mut graph = Graph::new();
    graph.ensure_opset_import("", 24);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, heads, seq, hd]));
    let cos = graph.create_named_value("cos", DataType::Float32, static_shape([1, seq, hd / 2]));
    let sin = graph.create_named_value("sin", DataType::Float32, static_shape([1, seq, hd / 2]));
    let g_id = graph.create_named_value("gamma", DataType::Float32, static_shape([hd]));
    let b_id = graph.create_named_value("beta", DataType::Float32, static_shape([hd]));
    let rot_y = graph.create_value(DataType::Float32, static_shape([1, heads, seq, hd]));
    let ln_y = graph.create_value(DataType::Float32, static_shape([1, heads, seq, hd]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1, heads, seq, hd]));
    graph.add_input(x);
    graph.add_input(cos);
    graph.add_input(sin);
    graph.set_initializer(
        g_id,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![hd],
            gamma.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    graph.set_initializer(
        b_id,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![hd],
            beta.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    graph.add_output(out);
    let mut rot = Node::new(
        NodeId(0),
        "RotaryEmbedding",
        vec![Some(x), Some(cos), Some(sin)],
        vec![rot_y],
    );
    rot.attributes
        .insert("interleaved".into(), Attribute::Int(0));
    graph.insert_node(rot);
    let mut ln = Node::new(
        NodeId(1),
        "LayerNormalization",
        vec![Some(rot_y), Some(g_id), Some(b_id)],
        vec![ln_y],
    );
    ln.attributes.insert("axis".into(), Attribute::Int(-1));
    ln.attributes
        .insert("epsilon".into(), Attribute::Float(1e-5));
    graph.insert_node(ln);
    let mut gelu = Node::new(NodeId(2), "Gelu", vec![Some(ln_y)], vec![out]);
    gelu.attributes
        .insert("approximate".into(), Attribute::String(b"none".to_vec()));
    graph.insert_node(gelu);

    assert!(crate::drift::graph::admits_source(&graph));
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let mut actual = vec![f32::NAN; x_vals.len()];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(x_vals.as_ptr().cast()),
                DataType::Float32,
                &[1, heads, seq, hd],
                &[(heads * seq * hd) as i64, (seq * hd) as i64, hd as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(cos_vals.as_ptr().cast()),
                DataType::Float32,
                &[1, seq, hd / 2],
                &[(seq * hd / 2) as i64, (hd / 2) as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(sin_vals.as_ptr().cast()),
                DataType::Float32,
                &[1, seq, hd / 2],
                &[(seq * hd / 2) as i64, (hd / 2) as i64, 1],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, heads, seq, hd],
            &[(heads * seq * hd) as i64, (seq * hd) as i64, hd as i64, 1],
            cpu,
        )],
    )?;

    // Scalar reference for RotaryEmbedding -> LayerNormalization -> Gelu.
    let mut expected = vec![0.0f32; x_vals.len()];
    for h in 0..heads {
        for s in 0..seq {
            let base = (h * seq + s) * hd;
            let mut r = vec![0.0f32; hd];
            for d in 0..hd / 2 {
                let c = cos_vals[s * (hd / 2) + d];
                let sn = sin_vals[s * (hd / 2) + d];
                let x0 = x_vals[base + d];
                let x1 = x_vals[base + hd / 2 + d];
                r[d] = x0 * c - x1 * sn;
                r[hd / 2 + d] = x0 * sn + x1 * c;
            }
            let mean: f32 = r.iter().sum::<f32>() / hd as f32;
            let var: f32 = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hd as f32;
            let inv = 1.0 / (var + 1e-5f32).sqrt();
            for d in 0..hd {
                let z = (r[d] - mean) * inv * gamma[d] + beta[d];
                let erf_arg = f64::from(z) / std::f64::consts::SQRT_2;
                // Abramowitz & Stegun erf approximation (error < 1.5e-7).
                let sign = erf_arg.signum();
                let ax = erf_arg.abs();
                let t = 1.0 / (1.0 + 0.3275911 * ax);
                let poly = t
                    * (0.254829592
                        + t * (-0.284496736
                            + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
                let erf = (sign * (1.0 - poly * (-ax * ax).exp())) as f32;
                expected[base + d] = 0.5 * z * (1.0 + erf);
            }
        }
    }
    let max_err = actual
        .iter()
        .zip(&expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        actual.iter().all(|v| v.is_finite()) && max_err < 1e-3,
        "RotaryEmbedding+LayerNorm+Gelu mismatch: max_err={max_err}"
    );

    // 2. Grouped 2D Conv (group=2, depthwise-style 4ch -> 4ch, 3x3).
    let (cin, cout, grp, h, w, kh, kw) = (4usize, 4usize, 2usize, 5usize, 6usize, 3usize, 3usize);
    let conv_x: Vec<f32> = (0..cin * h * w)
        .map(|i| ((i as f32 * 0.19).sin()) * 0.5)
        .collect();
    let conv_w: Vec<f32> = (0..cout * (cin / grp) * kh * kw)
        .map(|i| ((i as f32 * 0.23).cos()) * 0.4)
        .collect();
    let conv_b: Vec<f32> = vec![0.1, -0.2, 0.3, -0.05];
    let mut cg = Graph::new();
    cg.ensure_opset_import("", 24);
    let cx = cg.create_named_value("cx", DataType::Float32, static_shape([1, cin, h, w]));
    let cw = cg.create_named_value(
        "cw",
        DataType::Float32,
        static_shape([cout, cin / grp, kh, kw]),
    );
    let cb = cg.create_named_value("cb", DataType::Float32, static_shape([cout]));
    let cy = cg.create_named_value("cy", DataType::Float32, static_shape([1, cout, h, w]));
    cg.add_input(cx);
    cg.set_initializer(
        cw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![cout, cin / grp, kh, kw],
            conv_w.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    cg.set_initializer(
        cb,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![cout],
            conv_b.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    cg.add_output(cy);
    let mut cnode = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(cx), Some(cw), Some(cb)],
        vec![cy],
    );
    cnode
        .attributes
        .insert("group".into(), Attribute::Int(grp as i64));
    cnode
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    cg.insert_node(cnode);
    assert!(crate::drift::graph::admits_source(&cg));
    let ckernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &cg)?;
    let mut cactual = vec![f32::NAN; cout * h * w];
    ckernel.execute(
        &[TensorView::new(
            DevicePtr(conv_x.as_ptr().cast()),
            DataType::Float32,
            &[1, cin, h, w],
            &[(cin * h * w) as i64, (h * w) as i64, w as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(cactual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, cout, h, w],
            &[(cout * h * w) as i64, (h * w) as i64, w as i64, 1],
            cpu,
        )],
    )?;

    let mut cexpected = vec![0.0f32; cout * h * w];
    let cin_g = cin / grp;
    let cout_g = cout / grp;
    for oc in 0..cout {
        let g = oc / cout_g;
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = conv_b[oc];
                for ic_l in 0..cin_g {
                    let ic = g * cin_g + ic_l;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let iy = oy as isize + ky as isize - 1;
                            let ix = ox as isize + kx as isize - 1;
                            if iy >= 0 && iy < h as isize && ix >= 0 && ix < w as isize {
                                let xv = conv_x[(ic * h + iy as usize) * w + ix as usize];
                                let wv = conv_w[((oc * cin_g + ic_l) * kh + ky) * kw + kx];
                                acc += xv * wv;
                            }
                        }
                    }
                }
                cexpected[(oc * h + oy) * w + ox] = acc;
            }
        }
    }
    let cmax_err = cactual
        .iter()
        .zip(&cexpected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        cactual.iter().all(|v| v.is_finite()) && cmax_err < 1e-4,
        "grouped Conv2d mismatch: max_err={cmax_err}"
    );

    // 3. Whole-graph Gelu(-inf) must return 0.0 (never NaN) for both modes.
    for approx in ["none", "tanh"] {
        let mut gg = Graph::new();
        gg.ensure_opset_import("", 24);
        let gx = gg.create_named_value("gx", DataType::Float32, static_shape([1, 4]));
        let gy = gg.create_named_value("gy", DataType::Float32, static_shape([1, 4]));
        gg.add_input(gx);
        gg.add_output(gy);
        let mut gnode = Node::new(NodeId(0), "Gelu", vec![Some(gx)], vec![gy]);
        gnode.attributes.insert(
            "approximate".into(),
            Attribute::String(approx.as_bytes().to_vec()),
        );
        gg.insert_node(gnode);
        let gkernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &gg)?;
        let g_in = [f32::NEG_INFINITY, -1.0f32, 0.0, 2.0];
        let mut g_out = [f32::NAN; 4];
        gkernel.execute(
            &[TensorView::new(
                DevicePtr(g_in.as_ptr().cast()),
                DataType::Float32,
                &[1, 4],
                &[4, 1],
                cpu,
            )],
            &mut [TensorMut::new(
                DevicePtrMut(g_out.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 4],
                &[4, 1],
                cpu,
            )],
        )?;
        assert_eq!(
            g_out[0], 0.0,
            "Gelu(approximate={approx})(-inf) must return 0.0, got {}",
            g_out[0]
        );
        assert!(g_out.iter().all(|v| v.is_finite()));
    }

    // 4. Horizontally padded BF16 Conv2d (pads=[1,1,1,1], kw=3, width=40) exercises
    //    the simdgroup_bfloat8x8 MMA fast path with zero-clamped InRow loads AND
    //    verifies IEEE-754 border repair when an Inf weight sits on a padded tap.
    let (pic, poc, ph, pw, pkh, pkw) = (32usize, 32usize, 4usize, 40usize, 3usize, 3usize);
    let px: Vec<f32> = (0..pic * ph * pw)
        .map(|i| ((i as f32 * 0.11).sin()) * 0.5)
        .collect();
    let pw_f32: Vec<f32> = (0..poc * pic * pkh * pkw)
        .map(|i| ((i as f32 * 0.17).cos()) * 0.25)
        .collect();
    let pw_bf16: Vec<u16> = pw_f32
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_bits())
        .collect();
    let pb_bf16: Vec<u16> = (0..poc)
        .map(|i| half::bf16::from_f32((i as f32 - 16.0) * 0.02).to_bits())
        .collect();
    let mut pg = Graph::new();
    pg.ensure_opset_import("", 24);
    let px_id = pg.create_named_value("px", DataType::Float32, static_shape([1, pic, ph, pw]));
    let pw_raw = pg.create_named_value(
        "pw_raw",
        DataType::BFloat16,
        static_shape([poc, pic, pkh, pkw]),
    );
    let pw_f32_id = pg.create_value(DataType::Float32, static_shape([poc, pic, pkh, pkw]));
    let pb_raw = pg.create_named_value("pb_raw", DataType::BFloat16, static_shape([poc]));
    let pb_f32_id = pg.create_value(DataType::Float32, static_shape([poc]));
    let py_id = pg.create_named_value("py", DataType::Float32, static_shape([1, poc, ph, pw]));
    pg.add_input(px_id);
    pg.set_initializer(
        pw_raw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::BFloat16,
            vec![poc, pic, pkh, pkw],
            pw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    pg.set_initializer(
        pb_raw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::BFloat16,
            vec![poc],
            pb_bf16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    pg.add_output(py_id);
    let mut cast_w = Node::new(NodeId(0), "Cast", vec![Some(pw_raw)], vec![pw_f32_id]);
    cast_w.attributes.insert("to".into(), Attribute::Int(1));
    pg.insert_node(cast_w);
    let mut cast_b = Node::new(NodeId(1), "Cast", vec![Some(pb_raw)], vec![pb_f32_id]);
    cast_b.attributes.insert("to".into(), Attribute::Int(1));
    pg.insert_node(cast_b);
    let mut pconv = Node::new(
        NodeId(2),
        "Conv",
        vec![Some(px_id), Some(pw_f32_id), Some(pb_f32_id)],
        vec![py_id],
    );
    pconv
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    pg.insert_node(pconv);
    assert!(crate::drift::graph::admits_source(&pg));
    let pkernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &pg)?;
    let mut pactual = vec![f32::NAN; poc * ph * pw];
    pkernel.execute(
        &[TensorView::new(
            DevicePtr(px.as_ptr().cast()),
            DataType::Float32,
            &[1, pic, ph, pw],
            &[(pic * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(pactual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, poc, ph, pw],
            &[(poc * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
    )?;
    let mut pexpected = vec![0.0f32; poc * ph * pw];
    for oc in 0..poc {
        let bv = half::bf16::from_bits(pb_bf16[oc]).to_f32();
        for oy in 0..ph {
            for ox in 0..pw {
                let mut acc = bv;
                for ic in 0..pic {
                    for ky in 0..pkh {
                        let iy = oy as isize + ky as isize - 1;
                        if iy < 0 || iy >= ph as isize {
                            continue;
                        }
                        for kx in 0..pkw {
                            let ix = ox as isize + kx as isize - 1;
                            if ix < 0 || ix >= pw as isize {
                                continue;
                            }
                            let xv = px[(ic * ph + iy as usize) * pw + ix as usize];
                            let wv = half::bf16::from_bits(
                                pw_bf16[((oc * pic + ic) * pkh + ky) * pkw + kx],
                            )
                            .to_f32();
                            acc += xv * wv;
                        }
                    }
                }
                pexpected[(oc * ph + oy) * pw + ox] = acc;
            }
        }
    }
    let pmax_err = pactual
        .iter()
        .zip(&pexpected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        pactual.iter().all(|v| v.is_finite()) && pmax_err < 2e-2,
        "horizontally padded BF16 simdgroup Conv2d mismatch: max_err={pmax_err}"
    );

    // Verify padded-border IEEE-754 repair when an Inf weight sits on a skipped
    // left-pad tap (kx=0 at ox=0) while interior weights remain finite.
    let mut pw_inf = vec![half::bf16::from_f32(0.0).to_bits(); poc * pic * pkh * pkw];
    // At oc=0, ic=0, ky=1, kx=0 put +Inf (skipped at ox=0); at kx=1 put 2.0 (hits ox=0).
    pw_inf[pkw] = half::bf16::INFINITY.to_bits();
    pw_inf[pkw + 1] = half::bf16::from_f32(2.0).to_bits();
    let mut pg_inf = Graph::new();
    pg_inf.ensure_opset_import("", 24);
    let ix_id = pg_inf.create_named_value("ix", DataType::Float32, static_shape([1, pic, ph, pw]));
    let iw_raw = pg_inf.create_named_value(
        "iw_raw",
        DataType::BFloat16,
        static_shape([poc, pic, pkh, pkw]),
    );
    let iw_f32 = pg_inf.create_value(DataType::Float32, static_shape([poc, pic, pkh, pkw]));
    let iy_id = pg_inf.create_named_value("iy", DataType::Float32, static_shape([1, poc, ph, pw]));
    pg_inf.add_input(ix_id);
    pg_inf.set_initializer(
        iw_raw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::BFloat16,
            vec![poc, pic, pkh, pkw],
            pw_inf.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    pg_inf.add_output(iy_id);
    let mut cw_inf = Node::new(NodeId(0), "Cast", vec![Some(iw_raw)], vec![iw_f32]);
    cw_inf.attributes.insert("to".into(), Attribute::Int(1));
    pg_inf.insert_node(cw_inf);
    let mut c_inf = Node::new(
        NodeId(1),
        "Conv",
        vec![Some(ix_id), Some(iw_f32)],
        vec![iy_id],
    );
    c_inf
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    pg_inf.insert_node(c_inf);
    let k_inf = crate::drift::graph::prepare(backend.primitive_api.clone(), &pg_inf)?;
    let mut px_inf = vec![0.0f32; pic * ph * pw];
    px_inf[0] = 3.5; // ic=0, y=0, x=0
    let mut py_inf = vec![f32::NAN; poc * ph * pw];
    k_inf.execute(
        &[TensorView::new(
            DevicePtr(px_inf.as_ptr().cast()),
            DataType::Float32,
            &[1, pic, ph, pw],
            &[(pic * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(py_inf.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, poc, ph, pw],
            &[(poc * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
    )?;
    assert!(
        (py_inf[0] - 7.0).abs() < 1e-3,
        "padded border tap with Inf weight must skip 0*Inf and yield 7.0, got {}",
        py_inf[0]
    );
    Ok(())
}
#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_v5_host_copy_async_completes_before_returning_its_fence() -> anyhow::Result<()> {
    use crate::drift::row_host::test_storage::GovernedHost;
    use nxrt_ep_api::{DeviceBuffer, ExecutionProvider};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
    use std::sync::Arc;

    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let provider =
        crate::DriftProvider::new(crate::Backend::load(std::path::Path::new(&path))?, None)?;
    let leaf = provider.control_flow_leaf();
    assert!(Arc::ptr_eq(&provider.host_backing, &leaf.host_backing));
    assert!(Arc::ptr_eq(&provider.row_host, &leaf.row_host));
    let mut raw = provider.row_host.allocate(7, 64)?;
    assert_eq!(raw.len(), 7);
    assert_eq!(raw.as_ptr().addr() % 64, 0);
    provider.copy_from_host(&[1; 7], &mut raw)?;
    let mut readback = [0; 7];
    leaf.copy_to_host(&raw, &mut readback)?;
    raw.require_backing_release();
    leaf.deallocate(raw)?;
    assert_eq!(readback, [1; 7]);

    let manager = ProcessMemoryManager::new()?;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024,
        0,
    )));
    let memory = GovernedHost::new(&manager, governor.clone())?;
    let managed = memory.allocate(17, 64)?;
    assert!(managed.is_bound());
    assert_eq!(governor.used(Tier::Host), 17);
    leaf.deallocate(managed)?;
    assert_eq!(governor.used(Tier::Host), 0);

    let data = [0x01_u8, 0x02, 0x03];
    let mut output = [0xff_u8; 4];
    let device = provider.device_id();
    // SAFETY: Both arrays outlive the descriptors, no aliases write through
    // either descriptor, and the destination is writable.
    let (source, mut target) = unsafe {
        (
            DeviceBuffer::from_borrowed_parts(
                data.as_ptr().cast_mut().cast(),
                device,
                data.len(),
                1,
            ),
            DeviceBuffer::from_borrowed_mut_parts(
                output.as_mut_ptr().cast(),
                device,
                output.len(),
                1,
            )
            .unwrap(),
        )
    };
    let fence = provider.copy_async(&source, &mut target, data.len())?;
    assert!(fence.is_signalled());
    provider.deallocate(target)?;
    provider.deallocate(source)?;
    assert_eq!(output, [0x01, 0x02, 0x03, 0xff]);
    Ok(())
}
