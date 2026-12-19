#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::unusual_byte_groupings,
    clippy::doc_lazy_continuation,
    clippy::uninlined_format_args,
    clippy::cloned_ref_to_slice_refs,
    clippy::type_complexity,
    clippy::drop_non_drop,
    clippy::manual_repeat_n,
    clippy::manual_is_multiple_of,
    clippy::err_expect,
    clippy::clone_on_copy
)]
mod common;

use nxrt_ep_api::{
    DeviceBuffer, DevicePtr, DevicePtrMut, ExecutionProvider, KernelMatch, TensorMut, TensorView,
};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ep_cuda::CudaExecutionProvider;
use nxrt_ep_cuda::runtime::cuptr;
use nxrt_ir::{
    Attribute, DataType, DeviceId, Dim, Graph, Node, NodeId, SymbolId, compute_contiguous_strides,
    static_shape,
};
use nxrt_loader::Model;
use std::io::{Read, Seek, SeekFrom};

const DOMAIN: &str = "pkg.nxrt._private";

#[derive(Clone)]
struct HostTensor {
    dtype: DataType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl HostTensor {
    fn f32(shape: &[usize], values: &[f32]) -> Self {
        Self {
            dtype: DataType::Float32,
            shape: shape.to_vec(),
            bytes: values
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect(),
        }
    }

    fn u8(shape: &[usize], values: &[u8]) -> Self {
        Self {
            dtype: DataType::Uint8,
            shape: shape.to_vec(),
            bytes: values.to_vec(),
        }
    }

    fn i32(shape: &[usize], values: &[i32]) -> Self {
        Self {
            dtype: DataType::Int32,
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        }
    }

    fn i64(shape: &[usize], values: &[i64]) -> Self {
        Self {
            dtype: DataType::Int64,
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        }
    }
}

fn require_cuda() -> CudaExecutionProvider {
    match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => panic!(
            "CUDA test requires CUDA device/runtime; CPU-only runs must leave this test ignored: {error}"
        ),
        Err(_) => panic!(
            "CUDA test requires CUDA runtime libraries; CPU-only runs must leave this test ignored"
        ),
    }
}

fn model_node(
    format: &str,
    a_shape: &[usize],
    packed_shape: &[usize],
    output_shape: &[usize],
    k: usize,
    n: usize,
    with_bias: bool,
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(DOMAIN, 1);
    let a = graph.create_named_value(
        "A",
        DataType::Float32,
        static_shape(a_shape.iter().copied()),
    );
    let packed = graph.create_named_value(
        "packed_B",
        DataType::Uint8,
        static_shape(packed_shape.iter().copied()),
    );
    graph.add_input(a);
    graph.add_input(packed);
    let mut inputs = vec![Some(a), Some(packed)];
    if with_bias {
        let bias = graph.create_named_value("bias", DataType::Float32, static_shape([n]));
        graph.add_input(bias);
        inputs.push(Some(bias));
    }
    let output = graph.create_named_value(
        "Y",
        DataType::Float32,
        static_shape(output_shape.iter().copied()),
    );
    let mut node = Node::new(NodeId(0), "BlockQuantizedMatMul", inputs, vec![output]);
    node.set_domain(DOMAIN);
    node.attributes.insert("K".into(), Attribute::Int(k as i64));
    node.attributes.insert("N".into(), Attribute::Int(n as i64));
    node.attributes.insert(
        "format".into(),
        Attribute::String(format.as_bytes().to_vec()),
    );
    node.attributes
        .insert("block_layout_version".into(), Attribute::Int(1));
    let node = graph.insert_node(node);
    graph.add_output(output);
    (graph, node)
}

fn run_cpu(graph: &Graph, node: NodeId, inputs: &[HostTensor], output_shape: &[usize]) -> Vec<f32> {
    let model = Model::new(graph);
    let ep = CpuExecutionProvider::new().unwrap();
    let kernel = ep.get_kernel(model.graph.node(node), &[], 1).unwrap();
    let strides: Vec<_> = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect();
    let views: Vec<_> = inputs
        .iter()
        .zip(&strides)
        .map(|(input, strides)| {
            TensorView::new(
                DevicePtr(input.bytes.as_ptr().cast()),
                input.dtype,
                &input.shape,
                strides,
                DeviceId::cpu(),
            )
        })
        .collect();
    let output_strides = compute_contiguous_strides(output_shape)
        .expect("fixture shape has representable contiguous strides");
    let mut output = vec![0u8; output_shape.iter().product::<usize>() * 4];
    let output_view = TensorMut::new(
        DevicePtrMut(output.as_mut_ptr().cast()),
        DataType::Float32,
        output_shape,
        &output_strides,
        DeviceId::cpu(),
    );
    common::execute_cpu_kernel(&ep, kernel.as_ref(), &views, &mut [output_view]).unwrap();
    output
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn run_gpu(
    ep: &CudaExecutionProvider,
    graph: &Graph,
    node: NodeId,
    inputs: &[HostTensor],
    output_shape: &[usize],
) -> nxrt_ep_api::Result<Vec<f32>> {
    let model = Model::new(graph);
    let concrete_shapes: Vec<Vec<usize>> = inputs.iter().map(|input| input.shape.clone()).collect();
    let kernel = ep.get_kernel(model.graph.node(node), &concrete_shapes, 1)?;
    let runtime = ep.runtime();
    let mut buffers = Vec::<DeviceBuffer>::new();
    for input in inputs {
        let buffer = ep.allocate(input.bytes.len(), 256)?;
        // SAFETY: each allocation exactly covers its source tensor.
        unsafe { runtime.htod(&input.bytes, cuptr(buffer.as_ptr()))? };
        buffers.push(buffer);
    }
    let strides: Vec<_> = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect();
    let views: Vec<_> = inputs
        .iter()
        .zip(&buffers)
        .zip(&strides)
        .map(|((input, buffer), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                input.dtype,
                &input.shape,
                strides,
                ep.device_id(),
            )
        })
        .collect();
    let output_len = output_shape.iter().product::<usize>();
    let mut output_buffer = ep.allocate(output_len * 4, 256)?;
    let output_strides = compute_contiguous_strides(output_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_view = TensorMut::new(
        DevicePtrMut(output_buffer.as_mut_ptr()),
        DataType::Float32,
        output_shape,
        &output_strides,
        ep.device_id(),
    );
    kernel.execute(&views, &mut [output_view])?;
    let mut output = vec![0u8; output_len * 4];
    // SAFETY: the destination exactly covers the f32 output allocation.
    unsafe { runtime.dtoh(&mut output, cuptr(output_buffer.as_ptr()))? };
    drop(views);
    for buffer in buffers {
        ep.deallocate(buffer)?;
    }
    ep.deallocate(output_buffer)?;
    Ok(output
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
        .collect())
}

fn random_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 32) as u32
}

fn format_info(format: &str) -> (usize, usize) {
    match format {
        "mxfp4" | "gguf:mxfp4" => (32, 17),
        "iq4_nl" | "gguf:iq4_nl" => (32, 18),
        "iq4_xs" | "gguf:iq4_xs" => (256, 136),
        "iq2_xxs" | "gguf:iq2_xxs" => (256, 66),
        "iq3_xxs" | "gguf:iq3_xxs" => (256, 98),
        "iq2_xs" | "gguf:iq2_xs" => (256, 74),
        "iq2_s" | "gguf:iq2_s" => (256, 82),
        "iq3_s" | "gguf:iq3_s" => (256, 110),
        "iq1_s" | "gguf:iq1_s" => (256, 50),
        "iq1_m" | "gguf:iq1_m" => (256, 56),
        "q2_k" | "gguf:q2_k" => (256, 84),
        "q3_k" | "gguf:q3_k" => (256, 110),
        "gguf:q4_k" => (256, 144),
        "q5_k" | "gguf:q5_k" => (256, 176),
        "q6_k" | "gguf:q6_k" => (256, 210),
        "q8_0" | "gguf:q8_0" => (32, 34),
        "gguf:q4_0" => (32, 18),
        "gguf:q4_1" => (32, 20),
        "gguf:q5_0" => (32, 22),
        "gguf:q5_1" => (32, 24),
        other => panic!("unknown test format {other}"),
    }
}

fn random_case(format: &str, k: usize, n: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let mut state = 0x942e_81f5_c3a7_6d0bu64 ^ format.len() as u64;
    let activations = (0..k)
        .map(|_| (random_u32(&mut state) as f32 / u32::MAX as f32 - 0.5) * 3.0)
        .collect();
    let bias = (0..n)
        .map(|_| random_u32(&mut state) as f32 / u32::MAX as f32 - 0.5)
        .collect();
    let (qk, block_bytes) = format_info(format);
    let blocks = k.div_ceil(qk);
    let mut packed = vec![0u8; n * blocks * block_bytes];
    for block in packed.chunks_exact_mut(block_bytes) {
        if format == "mxfp4" || format == "gguf:mxfp4" {
            block[0] = 120 + (random_u32(&mut state) % 16) as u8;
            for byte in &mut block[1..] {
                *byte = random_u32(&mut state) as u8;
            }
        } else if format == "iq1_m" || format == "gguf:iq1_m" {
            for byte in &mut *block {
                *byte = random_u32(&mut state) as u8;
            }
            let scale =
                half::f16::from_f32(0.002 + random_u32(&mut state) as f32 / u32::MAX as f32 * 0.05);
            for index in 0..4 {
                let offset = 48 + index * 2;
                let packed = u16::from_le_bytes([block[offset], block[offset + 1]]);
                let scale_nibble = (scale.to_bits() >> (4 * index)) & 0x0f;
                block[offset..offset + 2]
                    .copy_from_slice(&((packed & 0x0fff) | (scale_nibble << 12)).to_le_bytes());
            }
        } else if format == "q2_k" || format == "gguf:q2_k" {
            for byte in &mut block[..80] {
                *byte = random_u32(&mut state) as u8;
            }
            block[80..82].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            block[82..84].copy_from_slice(&half::f16::from_f32(0.005).to_le_bytes());
        } else if format == "q3_k" || format == "gguf:q3_k" {
            for byte in &mut block[..108] {
                *byte = random_u32(&mut state) as u8;
            }
            block[108..110].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        } else if format == "gguf:q4_k" || format == "q5_k" || format == "gguf:q5_k" {
            block[..2].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            block[2..4].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
            for byte in &mut block[4..] {
                *byte = random_u32(&mut state) as u8;
            }
        } else if format == "q6_k" || format == "gguf:q6_k" {
            for byte in &mut block[..208] {
                *byte = random_u32(&mut state) as u8;
            }
            block[208..210].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
        } else if format == "gguf:q4_1" || format == "gguf:q5_1" {
            block[..2].copy_from_slice(&half::f16::from_f32(0.015).to_le_bytes());
            block[2..4].copy_from_slice(&half::f16::from_f32(-0.007).to_le_bytes());
            for byte in &mut block[4..] {
                *byte = random_u32(&mut state) as u8;
            }
        } else if format == "q8_0" || format == "gguf:q8_0" {
            block[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            for byte in &mut block[2..] {
                *byte = random_u32(&mut state) as u8;
            }
        } else {
            let scale =
                half::f16::from_f32(0.002 + random_u32(&mut state) as f32 / u32::MAX as f32 * 0.05);
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for byte in &mut block[2..] {
                *byte = random_u32(&mut state) as u8;
            }
        }
    }
    (activations, packed, bias)
}

fn random_gemm_case(format: &str, m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let (_, packed, bias) = random_case(format, k, n);
    let mut state = 0x6e2a_953d_b47c_018fu64 ^ m as u64 ^ ((k as u64) << 16);
    let activations = (0..m * k)
        .map(|_| (random_u32(&mut state) as f32 / u32::MAX as f32 - 0.5) * 3.0)
        .collect();
    (activations, packed, bias)
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 5e-3_f32.max(expected.abs() * 5e-5);
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: actual={actual}, expected={expected}, tolerance={tolerance}"
        );
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_gemv_random_supported_formats_match_cpu() {
    let ep = require_cuda();
    let (k, n) = (1003usize, 37usize);
    for format in [
        "mxfp4", "iq4_nl", "iq4_xs", "iq2_xxs", "iq3_xxs", "iq2_xs", "iq2_s", "iq3_s", "iq1_s",
        "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
    ] {
        let (qk, block_bytes) = format_info(format);
        let packed_shape = [n, k.div_ceil(qk), block_bytes];
        let (activations, packed, bias) = random_case(format, k, n);
        let inputs = [
            HostTensor::f32(&[1, k], &activations),
            HostTensor::u8(&packed_shape, &packed),
            HostTensor::f32(&[n], &bias),
        ];
        let (graph, node) = model_node(format, &[1, k], &packed_shape, &[1, n], k, n, true);
        let expected = run_cpu(&graph, node, &inputs, &[1, n]);
        let actual = run_gpu(&ep, &graph, node, &inputs, &[1, n]).unwrap();
        assert_close(&actual, &expected);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_gemm_prefill_matches_cpu_for_partial_and_grid_stride_tiles() {
    let ep = require_cuda();
    for (format, a_shape, k, n, with_bias) in [
        ("mxfp4", vec![3, 99], 99usize, 13usize, true),
        ("iq4_xs", vec![1, 7, 515], 515usize, 11usize, false),
        ("q2_k", vec![3, 512], 512usize, 7usize, false),
        ("q8_0", vec![5, 96], 96usize, 9usize, true),
        ("mxfp4", vec![32_769, 32], 32usize, 2usize, false),
    ] {
        let m = a_shape[..a_shape.len() - 1].iter().product();
        let (qk, block_bytes) = format_info(format);
        let packed_shape = [n, k.div_ceil(qk), block_bytes];
        let output_shape = [&a_shape[..a_shape.len() - 1], &[n]].concat();
        let (activations, packed, bias) = random_gemm_case(format, m, k, n);
        let mut inputs = vec![
            HostTensor::f32(&a_shape, &activations),
            HostTensor::u8(&packed_shape, &packed),
        ];
        if with_bias {
            inputs.push(HostTensor::f32(&[n], &bias));
        }
        let (graph, node) = model_node(
            format,
            &a_shape,
            &packed_shape,
            &output_shape,
            k,
            n,
            with_bias,
        );
        let expected = run_cpu(&graph, node, &inputs, &output_shape);
        let actual = run_gpu(&ep, &graph, node, &inputs, &output_shape).unwrap();
        assert_close(&actual, &expected);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn unimplemented_grouped_arithmetic_is_declined_at_claim() {
    let ep = require_cuda();
    let mut node = Node::new(NodeId(0), "PackedGroupedMatMul", vec![], vec![]);
    node.set_domain(DOMAIN);
    for (name, value) in [
        ("format", Attribute::String(b"gguf:q4_k".to_vec())),
        ("shape", Attribute::Ints(vec![4, 32, 256])),
        ("activation_arithmetic", Attribute::String(b"q8_0".to_vec())),
        ("block_layout_version", Attribute::Int(2)),
    ] {
        node.attributes.insert(name.into(), value);
    }
    let claim = ep.supports_op(
        &node,
        1,
        &[],
        &[DataType::Float32, DataType::Uint8, DataType::Int32],
        &[],
    );
    assert!(!claim.is_supported());
    let reason = claim.reason().unwrap_or_default();
    assert!(
        reason.contains("PackedGroupedMatMul") && reason.contains("activation_arithmetic"),
        "{reason}"
    );

    // An implemented format is claimed for [M, K] activations only, and a
    // dense-only format alias never reaches the grouped kernel.
    let dtypes = [DataType::Float32, DataType::Uint8, DataType::Int32];
    let packed_bytes = 4 * 32 * 144;
    let mut node = node.clone();
    for (name, value) in [
        ("activation_arithmetic", Attribute::String(b"q8_k".to_vec())),
        ("block_layout_version", Attribute::Int(3)),
    ] {
        node.attributes.insert(name.into(), value);
    }
    let claim = |node: &Node, activation: &[usize]| {
        ep.supports_op(
            node,
            1,
            &[
                static_shape(activation.iter().copied()),
                static_shape([packed_bytes]),
                static_shape([activation[0], 2]),
            ],
            &dtypes,
            &[],
        )
    };
    assert!(claim(&node, &[3, 256]).is_supported());
    let slots = claim(&node, &[3, 2, 256]);
    assert!(!slots.is_supported());
    assert!(
        slots.reason().unwrap_or_default().contains("rank-2"),
        "{:?}",
        slots.reason()
    );
    node.attributes
        .insert("format".into(), Attribute::String(b"q8_0".to_vec()));
    node.attributes.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"q8_0".to_vec()),
    );
    node.attributes
        .insert("block_layout_version".into(), Attribute::Int(2));
    assert!(!claim(&node, &[3, 256]).is_supported());
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_integer_arithmetic_matches_cpu_bit_for_bit() {
    let ep = require_cuda();
    let run_gpu_with_workspace = |graph: &Graph,
                                  node: NodeId,
                                  inputs: &[HostTensor],
                                  output_shape: &[usize]|
     -> nxrt_ep_api::Result<Vec<f32>> {
        let model = Model::new(graph);
        let shapes: Vec<Vec<usize>> = inputs.iter().map(|input| input.shape.clone()).collect();
        let kernel = ep.get_kernel(model.graph.node(node), &shapes, 1)?;
        let runtime = ep.runtime();
        let mut buffers = Vec::<DeviceBuffer>::new();
        for input in inputs {
            let buffer = ep.allocate(input.bytes.len().max(1), 256)?;
            // SAFETY: each allocation covers its source tensor.
            unsafe { runtime.htod(&input.bytes, cuptr(buffer.as_ptr()))? };
            buffers.push(buffer);
        }
        let strides: Vec<_> = inputs
            .iter()
            .map(|input| compute_contiguous_strides(&input.shape).unwrap())
            .collect();
        let views: Vec<_> = inputs
            .iter()
            .zip(&buffers)
            .zip(&strides)
            .map(|((input, buffer), strides)| {
                TensorView::new(
                    DevicePtr(buffer.as_ptr()),
                    input.dtype,
                    &input.shape,
                    strides,
                    ep.device_id(),
                )
            })
            .collect();
        let output_len = output_shape.iter().product::<usize>();
        let mut output_buffer = ep.allocate(output_len * 4, 256)?;
        let output_strides = compute_contiguous_strides(output_shape).unwrap();
        let mut outputs = [TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float32,
            output_shape,
            &output_strides,
            ep.device_id(),
        )];
        let requirement = common::runtime_workspace_requirement(
            kernel.as_ref(),
            &views,
            &[nxrt_ep_api::OutputMetadata::tensor(
                DataType::Float32,
                output_shape,
            )],
            &outputs,
        )?;
        assert!(
            requirement.capacity.minimum() > 0,
            "integer arithmetic must declare its activation workspace"
        );
        let mut workspace = None;
        let view = common::prepare_workspace(&ep, requirement, &mut workspace)?;
        kernel.execute_in_context(
            &views,
            &mut outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(view, None),
        )?;
        let mut output = vec![0u8; output_len * 4];
        // SAFETY: the destination exactly covers the f32 output allocation.
        unsafe { runtime.dtoh(&mut output, cuptr(output_buffer.as_ptr()))? };
        drop(views);
        for buffer in buffers {
            ep.deallocate(buffer)?;
        }
        ep.deallocate(output_buffer)?;
        Ok(output
            .chunks_exact(4)
            .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect())
    };

    // Rows cover decode and the warp-per-output kernel (1, 3), the tiled kernel
    // just above its threshold (9) and across two row tiles past the
    // persistent workspace bound (70); K=1000 ends in a partial block.
    for (arithmetic, version, format) in [
        ("q8_k", 3, "gguf:q4_k"),
        ("q8_k", 3, "gguf:q5_k"),
        ("q8_k", 3, "gguf:q6_k"),
        ("q8_0", 2, "gguf:q8_0"),
        ("q8_0", 2, "gguf:q4_0"),
        ("q8_0", 2, "gguf:q5_0"),
    ] {
        for (m, k, n, with_bias) in [
            (1usize, 768usize, 37usize, false),
            (3, 1000, 37, true),
            (9, 1000, 37, true),
            (70, 512, 9, false),
        ] {
            let (qk, block_bytes) = format_info(format);
            let packed_shape = [n, k.div_ceil(qk), block_bytes];
            let (mut activations, packed, bias) = random_gemm_case(format, m, k, n);
            // An all-zero super-block must quantize to the all-zero block.
            for value in &mut activations[..k.min(256)] {
                *value = 0.0;
            }
            let mut inputs = vec![
                HostTensor::f32(&[m, k], &activations),
                HostTensor::u8(&packed_shape, &packed),
            ];
            if with_bias {
                inputs.push(HostTensor::f32(&[n], &bias));
            }
            let (mut graph, node) =
                model_node(format, &[m, k], &packed_shape, &[m, n], k, n, with_bias);
            for mut node in graph.nodes_mut() {
                node.attributes_mut().insert(
                    "activation_arithmetic".into(),
                    Attribute::String(arithmetic.as_bytes().to_vec()),
                );
                node.attributes_mut()
                    .insert("block_layout_version".into(), Attribute::Int(version));
            }
            let expected = run_cpu(&graph, node, &inputs, &[m, n]);
            let actual = run_gpu_with_workspace(&graph, node, &inputs, &[m, n]).unwrap();
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{arithmetic} {format} m={m} k={k} n={n} bias={with_bias} [{index}]: cuda={actual} cpu={expected}"
                );
            }

            // Non-finite activations are rejected, never silently quantized.
            if m == 3 {
                let mut poisoned = inputs.clone();
                let mut values = activations.clone();
                values[k + 5] = f32::NAN;
                poisoned[0] = HostTensor::f32(&[m, k], &values);
                let prior_deferral = ep.runtime().eager_sync_deferred();
                ep.runtime().set_defer_eager_sync(false);
                let error = run_gpu_with_workspace(&graph, node, &poisoned, &[m, n])
                    .unwrap_err()
                    .to_string();
                ep.runtime().set_defer_eager_sync(prior_deferral);
                assert!(error.contains("non-finite"), "{error}");
            }
        }
    }
}

/// Routed `PackedGroupedMatMul` with integer activation arithmetic matches the
/// CPU EP bit for bit: every route is the dense q8 projection of its token's
/// activation row through the selected expert's weight rows.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn packed_grouped_integer_arithmetic_matches_cpu_bit_for_bit() {
    let ep = require_cuda();
    let grouped_node = |format: &str,
                        arithmetic: &str,
                        version: i64,
                        (m, k, n, groups, selections): (usize, usize, usize, usize, usize),
                        index_dtype: DataType,
                        packed_len: usize| {
        let mut graph = Graph::new();
        graph.set_opset_import(DOMAIN, 1);
        let a = graph.create_named_value("A", DataType::Float32, static_shape([m, k]));
        let packed =
            graph.create_named_value("packed", DataType::Uint8, static_shape([packed_len]));
        let indices = graph.create_named_value("I", index_dtype, static_shape([m, selections]));
        for value in [a, packed, indices] {
            graph.add_input(value);
        }
        let output =
            graph.create_named_value("Y", DataType::Float32, static_shape([m, selections, n]));
        let mut node = Node::new(
            NodeId(0),
            "PackedGroupedMatMul",
            vec![Some(a), Some(packed), Some(indices)],
            vec![output],
        );
        node.set_domain(DOMAIN);
        for (name, value) in [
            ("format", Attribute::String(format.as_bytes().to_vec())),
            (
                "shape",
                Attribute::Ints(vec![groups as i64, n as i64, k as i64]),
            ),
            (
                "activation_arithmetic",
                Attribute::String(arithmetic.as_bytes().to_vec()),
            ),
            ("block_layout_version", Attribute::Int(version)),
        ] {
            node.attributes.insert(name.into(), value);
        }
        let node = graph.insert_node(node);
        graph.add_output(output);
        (graph, node)
    };
    for (arithmetic, version, format) in [
        ("q8_k", 3, "gguf:q4_k"),
        ("q8_k", 3, "gguf:q5_k"),
        ("q8_k", 3, "gguf:q6_k"),
        ("q8_0", 2, "gguf:q8_0"),
        ("q8_0", 2, "gguf:q4_0"),
        ("q8_0", 2, "gguf:q5_0"),
    ] {
        for index_dtype in [DataType::Int32, DataType::Int64] {
            // 400 routes over 5 experts take the expert-grouped tensor-core tiles on
            // sm_80+ (several full and partial tiles per expert, partial columns).
            for (m, n, selections) in [(1usize, 37usize, 4usize), (3, 70, 2), (200, 70, 2)] {
                let (qk, block_bytes) = format_info(format);
                let (groups, k) = (5usize, 2 * qk);
                let (activations, packed, _) = random_gemm_case(format, m, k, groups * n);
                assert_eq!(packed.len(), groups * n * (k / qk) * block_bytes);
                let ids: Vec<i64> = (0..m * selections)
                    .map(|i| ((i * 3 + 1) % groups) as i64)
                    .collect();
                let index_tensor = |ids: &[i64]| {
                    if index_dtype == DataType::Int32 {
                        HostTensor::i32(
                            &[m, selections],
                            &ids.iter().map(|&id| id as i32).collect::<Vec<_>>(),
                        )
                    } else {
                        HostTensor::i64(&[m, selections], ids)
                    }
                };
                let inputs = [
                    HostTensor::f32(&[m, k], &activations),
                    HostTensor::u8(&[packed.len()], &packed),
                    index_tensor(&ids),
                ];
                let (graph, node) = grouped_node(
                    format,
                    arithmetic,
                    version,
                    (m, k, n, groups, selections),
                    index_dtype,
                    packed.len(),
                );
                let output_shape = [m, selections, n];
                let expected = run_cpu(&graph, node, &inputs, &output_shape);
                let actual =
                    run_gpu_with_workspace(&ep, &graph, node, &inputs, &output_shape).unwrap();
                for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{arithmetic} {format} {index_dtype:?} m={m} n={n} [{index}]: cuda={actual} cpu={expected}"
                    );
                }
                if m != 3 {
                    let mut bad = ids.clone();
                    bad[1] = groups as i64;
                    let mut nan = activations.clone();
                    nan[k / 2] = f32::INFINITY;
                    let prior_deferral = ep.runtime().eager_sync_deferred();
                    ep.runtime().set_defer_eager_sync(false);
                    let route_error = run_gpu_with_workspace(
                        &ep,
                        &graph,
                        node,
                        &[inputs[0].clone(), inputs[1].clone(), index_tensor(&bad)],
                        &output_shape,
                    );
                    let arithmetic_error = run_gpu_with_workspace(
                        &ep,
                        &graph,
                        node,
                        &[
                            HostTensor::f32(&[m, k], &nan),
                            inputs[1].clone(),
                            inputs[2].clone(),
                        ],
                        &output_shape,
                    );
                    ep.runtime().set_defer_eager_sync(prior_deferral);
                    let route_error = route_error.unwrap_err().to_string();
                    assert!(route_error.contains("outside [0, 5)"), "{route_error}");
                    let arithmetic_error = arithmetic_error.unwrap_err().to_string();
                    assert!(
                        arithmetic_error.contains("non-finite"),
                        "{arithmetic_error}"
                    );

                    // Sync-deferred runs report both violations into the one
                    // shared latch instead of reading status back.
                    let runtime = ep.runtime();
                    common::reset_capture_error_for_isolated_test(runtime).unwrap();
                    runtime.set_defer_eager_sync(true);
                    run_gpu_with_workspace(
                        &ep,
                        &graph,
                        node,
                        &[
                            HostTensor::f32(&[m, k], &nan),
                            inputs[1].clone(),
                            index_tensor(&bad),
                        ],
                        &output_shape,
                    )
                    .unwrap();
                    let latched = runtime.check_capture_error().unwrap();
                    runtime.set_defer_eager_sync(prior_deferral);
                    common::reset_capture_error_for_isolated_test(runtime).unwrap();
                    let expected = nxrt_ep_cuda::PACKED_GROUPED_CAPTURE_ERROR_ROUTE
                        | nxrt_ep_cuda::Q8_CAPTURE_ERROR_ARITHMETIC;
                    assert_eq!(latched & expected, expected, "latch {latched:#x}");
                }
            }
        }
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn plugin_owned_graph_replay_reports_integer_arithmetic_violations() {
    let ep = CudaExecutionProvider::new_for_ort_plugin()
        .expect("CUDA device for the ORT plugin provider");
    let runtime = ep.runtime();
    let (m, k, n) = (1usize, 512usize, 37usize);
    let format = "gguf:q4_k";
    let (qk, block_bytes) = format_info(format);
    let packed_shape = [n, k.div_ceil(qk), block_bytes];
    let (activations, packed, _) = random_gemm_case(format, m, k, n);
    let (mut graph, node) = model_node(format, &[m, k], &packed_shape, &[m, n], k, n, false);
    for mut node in graph.nodes_mut() {
        node.attributes_mut().insert(
            "activation_arithmetic".into(),
            Attribute::String(b"q8_k".to_vec()),
        );
        node.attributes_mut()
            .insert("block_layout_version".into(), Attribute::Int(3));
    }
    let model = Model::new(&graph);
    let kernel = ep
        .get_kernel(
            model.graph.node(node),
            &[vec![m, k], packed_shape.to_vec()],
            1,
        )
        .unwrap();
    let to_bytes = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect()
    };
    let activation = ep.allocate(m * k * 4, 256).unwrap();
    let weights = ep.allocate(packed.len(), 256).unwrap();
    let mut output = ep.allocate(m * n * 4, 256).unwrap();
    // SAFETY: each allocation covers the bytes written to it.
    unsafe {
        runtime
            .htod(&to_bytes(&activations), cuptr(activation.as_ptr()))
            .unwrap();
        runtime.htod(&packed, cuptr(weights.as_ptr())).unwrap();
    }
    let (a_shape, a_strides) = ([m, k], compute_contiguous_strides(&[m, k]).unwrap());
    let w_strides = compute_contiguous_strides(&packed_shape).unwrap();
    let views = [
        TensorView::new(
            DevicePtr(activation.as_ptr()),
            DataType::Float32,
            &a_shape,
            &a_strides,
            ep.device_id(),
        ),
        TensorView::new(
            DevicePtr(weights.as_ptr()),
            DataType::Uint8,
            &packed_shape,
            &w_strides,
            ep.device_id(),
        ),
    ];
    let y_shape = [m, n];
    let y_strides = compute_contiguous_strides(&y_shape).unwrap();
    let mut outputs = [TensorMut::new(
        DevicePtrMut(output.as_mut_ptr()),
        DataType::Float32,
        &y_shape,
        &y_strides,
        ep.device_id(),
    )];
    let mut workspace = None;
    common::execute_kernel(&ep, kernel.as_ref(), &views, &mut outputs, &mut workspace).unwrap();

    let owner = nxrt_ep_api::DeviceGraphOwner::new();
    let token = ep
        .begin_owned_device_graph_capture(
            owner,
            nxrt_ep_api::DeviceGraphSlot::Primary,
            None,
            &[kernel.as_ref()],
            Vec::new(),
        )
        .unwrap();
    common::execute_kernel(&ep, kernel.as_ref(), &views, &mut outputs, &mut workspace).unwrap();
    ep.end_owned_device_graph_capture(token).unwrap();

    ep.replay_owned_device_graph(token).unwrap();
    let mut poisoned = activations.clone();
    poisoned[7] = f32::NAN;
    // SAFETY: the activation allocation covers m*k floats.
    unsafe {
        runtime
            .htod(&to_bytes(&poisoned), cuptr(activation.as_ptr()))
            .unwrap();
    }
    let error = ep.replay_owned_device_graph(token).unwrap_err().to_string();
    assert!(
        error.contains("flags=0x10000") && error.contains("activation_arithmetic"),
        "{error}"
    );
    // The failed generation was consumed and cleared: valid input replays cleanly.
    // SAFETY: as above.
    unsafe {
        runtime
            .htod(&to_bytes(&activations), cuptr(activation.as_ptr()))
            .unwrap();
    }
    ep.replay_owned_device_graph(token).unwrap();

    assert!(ep.reset_owned_device_graph(token).unwrap());
    let error = ep.replay_owned_device_graph(token).unwrap_err().to_string();
    assert!(error.contains("not installed"), "{error}");
    ep.retire_owned_device_graphs(owner).unwrap();
    ep.deallocate(activation).unwrap();
    ep.deallocate(weights).unwrap();
    ep.deallocate(output).unwrap();
    if let Some(workspace) = workspace {
        ep.deallocate_workspace(workspace).unwrap();
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_gemv_dequant_is_bit_exact_against_cpu() {
    let ep = require_cuda();
    let n = 2usize;
    for format in [
        "mxfp4", "iq4_nl", "iq4_xs", "iq2_xxs", "iq3_xxs", "iq2_xs", "iq2_s", "iq3_s", "iq1_s",
        "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
    ] {
        let (qk, block_bytes) = format_info(format);
        let k = qk;
        let packed_shape = [n, 1, block_bytes];
        let (_, packed, _) = random_case(format, k, n);
        let (graph, node) = model_node(format, &[1, k], &packed_shape, &[1, n], k, n, false);
        for depth in 0..k {
            let mut activation = vec![0.0f32; k];
            activation[depth] = 1.0;
            let inputs = [
                HostTensor::f32(&[1, k], &activation),
                HostTensor::u8(&packed_shape, &packed),
            ];
            let expected = run_cpu(&graph, node, &inputs, &[1, n]);
            let actual = run_gpu(&ep, &graph, node, &inputs, &[1, n]).unwrap();
            for (column, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{format} depth {depth}, column {column}: {actual} != {expected}"
                );
            }
        }
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_known_blocks_match_cpu_semantics_on_gpu() {
    let ep = require_cuda();
    for (format, packed, depth, expected) in [
        (
            "mxfp4",
            {
                let mut block = vec![0u8; 17];
                block[0] = 128;
                block[1] = 0xd7;
                block
            },
            0usize,
            12.0f32,
        ),
        (
            "mxfp4",
            {
                let mut block = vec![0u8; 17];
                block[0] = 128;
                block[1] = 0xd7;
                block
            },
            16usize,
            -6.0f32,
        ),
        (
            "iq4_nl",
            {
                let mut block = half::f16::from_f32(0.5).to_le_bytes().to_vec();
                block.extend([0xf0]);
                block.resize(18, 0);
                block
            },
            0usize,
            -63.5f32,
        ),
        (
            "iq4_nl",
            {
                let mut block = half::f16::from_f32(0.5).to_le_bytes().to_vec();
                block.extend([0xf0]);
                block.resize(18, 0);
                block
            },
            16usize,
            56.5f32,
        ),
        (
            "iq4_xs",
            {
                let mut block = vec![0u8; 136];
                block[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
                block[2] = 2;
                block[4] = 0x22;
                block
            },
            0usize,
            -127.0f32,
        ),
        (
            "iq2_xxs",
            {
                let mut block = vec![0u8; 66];
                block[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
                block
            },
            0usize,
            2.0f32,
        ),
    ] {
        let block_bytes = packed.len();
        let packed_shape = [1, 1, block_bytes];
        let (qk, _) = format_info(format);
        let mut activation = vec![0.0f32; qk];
        activation[depth] = 1.0;
        let inputs = [
            HostTensor::f32(&[1, qk], &activation),
            HostTensor::u8(&packed_shape, &packed),
        ];
        let (graph, node) = model_node(format, &[1, qk], &packed_shape, &[1, 1], qk, 1, false);
        let cpu = run_cpu(&graph, node, &inputs, &[1, 1]);
        let cuda = run_gpu(&ep, &graph, node, &inputs, &[1, 1]).unwrap();
        assert_eq!(cpu, [expected]);
        assert_eq!(cuda, [expected]);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_iq1_known_blocks_match_cpu_semantics_on_gpu() {
    let ep = require_cuda();
    let cases = [
        (
            "iq1_s",
            {
                let mut block = vec![0u8; 50];
                block[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
                block[4] = 0xff;
                block[34..36].copy_from_slice(&0xa1c0u16.to_le_bytes());
                block
            },
            [-11.25f32, -11.25, 8.75, -11.25],
        ),
        (
            "iq1_m",
            {
                let mut block = vec![0u8; 56];
                block[1] = 0xff;
                block[2] = 0xff;
                block[32] = 0xf0;
                block[33] = 0x8f;
                block[48..56].copy_from_slice(&[0x1a, 0, 0, 0, 0, 0, 0, 0x40]);
                block
            },
            [-8.75f32, 8.75, 12.25, -15.75],
        ),
    ];
    for (format, packed, expected) in cases {
        let packed_shape = [1, 1, packed.len()];
        let (qk, _) = format_info(format);
        let (graph, node) = model_node(format, &[1, qk], &packed_shape, &[1, 1], qk, 1, false);
        for (depth, expected) in [0usize, 8, 16, 24].into_iter().zip(expected) {
            let mut activation = vec![0.0f32; qk];
            activation[depth] = 1.0;
            let inputs = [
                HostTensor::f32(&[1, qk], &activation),
                HostTensor::u8(&packed_shape, &packed),
            ];
            let cpu = run_cpu(&graph, node, &inputs, &[1, 1]);
            let cuda = run_gpu(&ep, &graph, node, &inputs, &[1, 1]).unwrap();
            assert_eq!(cpu, [expected], "{format} depth {depth} CPU");
            assert_eq!(cuda, [expected], "{format} depth {depth} CUDA");
        }
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn supported_formats_and_prefill_route_to_cuda() {
    let ep = require_cuda();
    for format in [
        "mxfp4", "iq4_nl", "iq4_xs", "iq2_xxs", "iq3_xxs", "iq2_xs", "iq2_s", "iq3_s", "iq1_s",
        "iq1_m", "q2_k", "q3_k", "q5_k", "q6_k", "q8_0",
    ] {
        let (qk, block_bytes) = format_info(format);
        let (graph, node) = model_node(
            format,
            &[1, qk],
            &[1, 1, block_bytes],
            &[1, 1],
            qk,
            1,
            false,
        );
        let model = Model::new(&graph);
        assert!(matches!(
            ep.supports_op(
                model.graph.node(node),
                1,
                &[static_shape([1, qk]), static_shape([1, 1, block_bytes])],
                &[],
                &[]
            ),
            KernelMatch::Supported { .. }
        ));
    }

    let (graph, node) = model_node("q4_0", &[1, 32], &[1, 1, 18], &[1, 1], 32, 1, false);
    let model = Model::new(&graph);
    assert!(matches!(
        ep.supports_op(
            model.graph.node(node),
            1,
            &[static_shape([1, 32]), static_shape([1, 1, 18])],
            &[],
            &[]
        ),
        KernelMatch::Unsupported { .. }
    ));

    for format in ["mxfp4", "iq1_s", "iq1_m"] {
        let (qk, block_bytes) = format_info(format);
        let (graph, node) = model_node(
            format,
            &[2, qk],
            &[1, 1, block_bytes],
            &[2, 1],
            qk,
            1,
            false,
        );
        let model = Model::new(&graph);
        assert!(matches!(
            ep.supports_op(
                model.graph.node(node),
                1,
                &[static_shape([2, qk]), static_shape([1, 1, block_bytes])],
                &[],
                &[]
            ),
            KernelMatch::Supported { .. }
        ));
    }

    let (graph, node) = model_node("mxfp4", &[2, 32], &[1, 1, 17], &[2, 1], 32, 1, false);
    let model = Model::new(&graph);
    assert!(matches!(
        ep.supports_op(
            model.graph.node(node),
            1,
            &[
                vec![Dim::Symbolic(SymbolId(0)), Dim::Static(32)],
                static_shape([1, 1, 17]),
            ],
            &[],
            &[]
        ),
        KernelMatch::Supported { .. }
    ));
}

fn run_gpu_with_workspace(
    ep: &CudaExecutionProvider,
    graph: &Graph,
    node: NodeId,
    inputs: &[HostTensor],
    output_shape: &[usize],
) -> nxrt_ep_api::Result<Vec<f32>> {
    let model = Model::new(graph);
    let concrete_shapes: Vec<Vec<usize>> = inputs.iter().map(|input| input.shape.clone()).collect();
    let kernel = ep.get_kernel(model.graph.node(node), &concrete_shapes, 1)?;
    let runtime = ep.runtime();
    let mut buffers = Vec::<DeviceBuffer>::new();
    for input in inputs {
        let buffer = ep.allocate(input.bytes.len(), 256)?;
        // SAFETY: each allocation exactly covers its source tensor.
        unsafe { runtime.htod(&input.bytes, cuptr(buffer.as_ptr()))? };
        buffers.push(buffer);
    }
    let strides: Vec<_> = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect();
    let views: Vec<_> = inputs
        .iter()
        .zip(&buffers)
        .zip(&strides)
        .map(|((input, buffer), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                input.dtype,
                &input.shape,
                strides,
                ep.device_id(),
            )
        })
        .collect();
    let output_len = output_shape.iter().product::<usize>();
    let mut output_buffer = ep.allocate(output_len * 4, 256)?;
    let nan_poison: Vec<u8> = std::iter::repeat_n(f32::NAN.to_ne_bytes(), output_len)
        .flatten()
        .collect();
    // SAFETY: nan_poison has exact length output_len * 4 matching output_buffer.
    unsafe { runtime.htod(&nan_poison, cuptr(output_buffer.as_ptr()))? };
    let output_strides = compute_contiguous_strides(output_shape)
        .expect("fixture shape has representable contiguous strides");
    let output_view = TensorMut::new(
        DevicePtrMut(output_buffer.as_mut_ptr()),
        DataType::Float32,
        output_shape,
        &output_strides,
        ep.device_id(),
    );
    let mut workspace = None;
    common::execute_kernel(
        ep,
        kernel.as_ref(),
        &views,
        &mut [output_view],
        &mut workspace,
    )?;
    let mut output = vec![0u8; output_len * 4];
    // SAFETY: the destination exactly covers the f32 output allocation.
    unsafe { runtime.dtoh(&mut output, cuptr(output_buffer.as_ptr()))? };
    drop(views);
    if let Some(workspace) = workspace {
        ep.deallocate_workspace(workspace)?;
    }
    for buffer in buffers {
        ep.deallocate(buffer)?;
    }
    ep.deallocate(output_buffer)?;
    Ok(output
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
        .collect())
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_gguf_q4_q5_formats_are_bit_exact_and_match_cpu() {
    let ep = require_cuda();
    for format in [
        "gguf:q4_k",
        "gguf:q4_0",
        "gguf:q4_1",
        "gguf:q5_0",
        "gguf:q5_1",
        "gguf:mxfp4",
    ] {
        let (qk, block_bytes) = format_info(format);
        // 1) Bit-exact one-hot dequant across an entire block.
        let n_onehot = 2usize;
        let packed_shape = [n_onehot, 1, block_bytes];
        let (_, mut packed, _) = random_case(format, qk, n_onehot);
        if format == "gguf:mxfp4" {
            // Verify ONNX/GGUF finite e==255 half-scale semantics with non-overflowing nibbles (e2m1 = 1).
            packed[0] = 255;
            packed[1..block_bytes].fill(0x11);
        }
        let (graph, node) = model_node(
            format,
            &[1, qk],
            &packed_shape,
            &[1, n_onehot],
            qk,
            n_onehot,
            false,
        );
        for depth in 0..qk {
            let mut activation = vec![0.0f32; qk];
            activation[depth] = 1.0;
            let inputs = [
                HostTensor::f32(&[1, qk], &activation),
                HostTensor::u8(&packed_shape, &packed),
            ];
            let expected = run_cpu(&graph, node, &inputs, &[1, n_onehot]);
            let actual =
                run_gpu_with_workspace(&ep, &graph, node, &inputs, &[1, n_onehot]).unwrap();
            for (column, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{format} depth {depth}, column {column}: {actual} != {expected}"
                );
            }
        }
        // 2) Random non-block-aligned tail K GEMV with bias.
        let (k, n) = (515usize, 37usize);
        let packed_shape = [n, k.div_ceil(qk), block_bytes];
        let (activations, packed, bias) = random_case(format, k, n);
        let inputs = [
            HostTensor::f32(&[1, k], &activations),
            HostTensor::u8(&packed_shape, &packed),
            HostTensor::f32(&[n], &bias),
        ];
        let (graph, node) = model_node(format, &[1, k], &packed_shape, &[1, n], k, n, true);
        let expected = run_cpu(&graph, node, &inputs, &[1, n]);
        let actual = run_gpu_with_workspace(&ep, &graph, node, &inputs, &[1, n]).unwrap();
        assert_close(&actual, &expected);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_fast_dispatch_branches_and_chunked_cublaslt_prefill() {
    let ep = require_cuda();

    // Verify workspace_requirement contract: M <= 8 requires 0 bytes; M >= 9 uses StepScoped.
    {
        let (k, n) = (512usize, 128usize);
        let (qk, block_bytes) = format_info("gguf:q4_k");
        let packed_shape = [n, k.div_ceil(qk), block_bytes];
        for (m, expect_workspace) in [
            (1usize, false),
            (4, false),
            (8, false),
            (9, true),
            (64, true),
        ] {
            let (graph, node) =
                model_node("gguf:q4_k", &[m, k], &packed_shape, &[m, n], k, n, false);
            let model = Model::new(&graph);
            let kernel = ep
                .get_kernel(
                    model.graph.node(node),
                    &[vec![m, k], packed_shape.to_vec()],
                    1,
                )
                .unwrap();
            let prep = kernel
                .workspace_requirement(
                    &[
                        nxrt_ep_api::TensorMetadata::new(DataType::Float32, &[m, k], true),
                        nxrt_ep_api::TensorMetadata::new(DataType::Uint8, &packed_shape, true),
                    ],
                    &[nxrt_ep_api::OutputMetadata::tensor(
                        DataType::Float32,
                        &[m, n],
                    )],
                )
                .unwrap();
            let nxrt_ep_api::WorkspacePreparation::Ready(req) = prep else {
                panic!("expected WorkspacePreparation::Ready for BlockQuantizedMatMul");
            };
            if expect_workspace {
                assert!(
                    req.capacity.minimum() > 0,
                    "M={m} prefill must request StepScoped workspace"
                );
                assert_eq!(req.lifetime, nxrt_ep_api::WorkspaceLifetime::StepScoped);
            } else {
                assert_eq!(
                    req.capacity.minimum(),
                    0,
                    "M={m} decode/small-M must require zero workspace for capture safety"
                );
            }
        }
    }

    // Exercise every dispatch branch with f32::NAN-poisoned outputs via execute_in_context:
    // - M=1 narrow-N cooperative multi-warp (K=1024 -> 4 blocks, K=2048 -> 8 blocks) & wide-N (w1)
    // - M=2, 4 (m4_w1), M=8 (m8_w1)
    // - M=9, 17, 64 (L2-chunked fast dequant + cuBLASLt GemmEx, with & without bias)
    // - Generic dequant fallback into cuBLASLt (iq2_xxs, M=17)
    // - Guaranteed multi-chunk + non-divisible tail chunk across all GPU L2 sizes (K=4096, N=1537 -> 25.2 MiB > 16 MiB cap)
    let arch =
        nxrt_ep_cuda::arch::BlockMatmulArchConfig::for_capabilities(ep.runtime().capabilities());
    assert!(
        arch.decode_warps_per_col(37, 4) > 1 && arch.decode_warps_per_col(37, 8) > 1,
        "expected cooperative multi-warp Q4_K decode for narrow N=37 on {} SMs",
        ep.runtime().capabilities().multiprocessor_count()
    );
    let cases = [
        ("gguf:q4_k", 1usize, 512usize, 37usize, true),
        ("gguf:q4_k", 1, 1024, 37, true),
        ("gguf:q4_k", 1, 2048, 37, false),
        ("gguf:q4_k", 1, 256, 1024, false),
        // Non-multiple-of-16 wide-N decode shapes exercising bqmm_fast_m1_c2 / c4 tail columns
        // and 2-byte / 1-byte block alignment loaders (Q8_0, Q4_0, MXFP4, Q6_K, Q4_K).
        ("gguf:q4_k", 1, 512, 2051, true),
        ("gguf:q4_k", 1, 512, 4099, false),
        ("gguf:q6_k", 1, 512, 4099, true),
        ("gguf:q8_0", 1, 512, 2051, true),
        ("gguf:q4_0", 1, 512, 4099, true),
        ("mxfp4", 1, 512, 4099, true),
        ("gguf:q4_k", 2, 512, 64, true),
        ("gguf:q4_k", 4, 512, 64, false),
        ("gguf:q4_k", 8, 512, 64, true),
        ("gguf:q4_k", 9, 512, 128, true),
        ("gguf:q4_k", 17, 515, 73, false),
        ("gguf:q6_k", 64, 512, 96, true),
        ("gguf:q8_0", 33, 256, 65, true),
        ("gguf:iq4_xs", 17, 512, 64, false),
        ("mxfp4", 17, 512, 64, true),
        ("iq2_xxs", 17, 512, 48, true),
        ("gguf:q4_k", 9, 4096, 1537, true),
        ("gguf:q4_k", 17, 4096, 2113, true),
    ];
    for (format, m, k, n, with_bias) in cases {
        let (qk, block_bytes) = format_info(format);
        let packed_shape = [n, k.div_ceil(qk), block_bytes];
        let (activations, packed, bias) = random_gemm_case(format, m, k, n);
        let mut inputs = vec![
            HostTensor::f32(&[m, k], &activations),
            HostTensor::u8(&packed_shape, &packed),
        ];
        if with_bias {
            inputs.push(HostTensor::f32(&[n], &bias));
        }
        let (graph, node) = model_node(format, &[m, k], &packed_shape, &[m, n], k, n, with_bias);
        let expected = run_cpu(&graph, node, &inputs, &[m, n]);
        let actual = run_gpu_with_workspace(&ep, &graph, node, &inputs, &[m, n]).unwrap();
        assert_close(&actual, &expected);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_generic_prefill_warms_capture_route_on_fresh_runtime() {
    // A fresh runtime running eager M >= 9 on a generic format (iq2_xxs) takes
    // the cuBLASLt prefill path, while CUDA graph capture falls back to the
    // generic GEMM module. Eager execution must pre-warm that capture route so
    // capturing the same shape succeeds without cold NVRTC compilation.
    let ep = require_cuda();
    let runtime = ep.runtime();
    let format = "iq2_xxs";
    let (m, k, n) = (16usize, 512usize, 32usize);
    let (qk, block_bytes) = format_info(format);
    let packed_shape = [n, k.div_ceil(qk), block_bytes];
    let (activations, packed, bias) = random_gemm_case(format, m, k, n);
    let host_inputs = [
        HostTensor::f32(&[m, k], &activations),
        HostTensor::u8(&packed_shape, &packed),
        HostTensor::f32(&[n], &bias),
    ];
    let (graph, node) = model_node(format, &[m, k], &packed_shape, &[m, n], k, n, true);
    let expected = run_cpu(&graph, node, &host_inputs, &[m, n]);

    let model = Model::new(&graph);
    let concrete_shapes: Vec<Vec<usize>> = host_inputs.iter().map(|i| i.shape.clone()).collect();
    let kernel = ep
        .get_kernel(model.graph.node(node), &concrete_shapes, 1)
        .unwrap();
    let mut dev_inputs = Vec::<DeviceBuffer>::with_capacity(host_inputs.len());
    for input in &host_inputs {
        let buf = ep.allocate(input.bytes.len(), 256).unwrap();
        // SAFETY: allocation covers the exact host tensor bytes.
        unsafe { runtime.htod(&input.bytes, cuptr(buf.as_ptr())).unwrap() };
        dev_inputs.push(buf);
    }
    let output_len = m * n;
    let output_bytes = output_len * std::mem::size_of::<f32>();
    let nan_bytes: Vec<u8> = vec![f32::NAN; output_len]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut dev_output = ep.allocate(output_bytes, 256).unwrap();
    // SAFETY: allocation covers the exact output tensor bytes.
    unsafe {
        runtime
            .htod(&nan_bytes, cuptr(dev_output.as_ptr()))
            .unwrap()
    };

    let input_strides: Vec<_> = host_inputs
        .iter()
        .map(|i| compute_contiguous_strides(&i.shape).unwrap())
        .collect();
    let output_strides = compute_contiguous_strides(&[m, n]).unwrap();
    let views: Vec<TensorView> = host_inputs
        .iter()
        .zip(dev_inputs.iter())
        .zip(input_strides.iter())
        .map(|((h, buf), strides)| {
            TensorView::new(
                DevicePtr(buf.as_ptr()),
                h.dtype,
                &h.shape,
                strides,
                DeviceId::cuda(0),
            )
        })
        .collect();
    let out_shape = [m, n];
    let mut out_mut = [TensorMut::new(
        DevicePtrMut(dev_output.as_mut_ptr()),
        DataType::Float32,
        &out_shape,
        &output_strides,
        DeviceId::cuda(0),
    )];

    // 1) Eager warmup with StepScoped workspace (uses cuBLASLt prefill + pre-warms GEMM_MODULE).
    let mut workspace = None;
    common::execute_kernel(&ep, kernel.as_ref(), &views, &mut out_mut, &mut workspace).unwrap();
    runtime.synchronize().unwrap();

    let mut eager_bytes = vec![0u8; output_bytes];
    // SAFETY: output allocation covers `eager_bytes`.
    unsafe {
        runtime
            .dtoh(&mut eager_bytes, cuptr(dev_output.as_ptr()))
            .unwrap();
    }
    let eager_out: Vec<f32> = eager_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_close(&eager_out, &expected);

    // 2) Poison output with NaN, capture on the same fresh runtime, and replay.
    // SAFETY: output allocation covers `nan_bytes`.
    unsafe {
        runtime
            .htod(&nan_bytes, cuptr(dev_output.as_ptr()))
            .unwrap()
    };
    runtime.synchronize().unwrap();
    let kernels: [&dyn nxrt_ep_api::Kernel; 1] = [kernel.as_ref()];
    runtime.begin_graph_capture(&kernels).unwrap();
    common::execute_kernel(&ep, kernel.as_ref(), &views, &mut out_mut, &mut workspace).unwrap();
    runtime.end_graph_capture().unwrap();
    runtime.replay_graph().unwrap();
    runtime.synchronize().unwrap();

    let mut replay_bytes = vec![0u8; output_bytes];
    // SAFETY: output allocation covers `replay_bytes`.
    unsafe {
        runtime
            .dtoh(&mut replay_bytes, cuptr(dev_output.as_ptr()))
            .unwrap();
    }
    let replay_out: Vec<f32> = replay_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_close(&replay_out, &expected);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn q8_0_multirow_prefill_recovers_an_invalid_split_k_heuristic() {
    let ep = require_cuda();
    let (m, k) = (9, 896);
    let format = "gguf:q8_0";
    let (qk, block_bytes) = format_info(format);
    let blocks = k / qk;
    let activations: Vec<_> = (0..m * k)
        .map(|i| (i / k + 1) as f32 * if i % k < 2 { 1.0 } else { 0.0 })
        .collect();

    // On H200 these are a full 4352-column chunk and a full chunk plus an
    // 896-column tail. cuBLASLt 13.1 returns split-K -1 on the aligned,
    // zero-workspace re-query even though workspace discovery found a plan.
    for n in [4352, 5248] {
        let packed_shape = [n, blocks, block_bytes];
        let code = |column| (column % 23) as i8 - 11;
        let packed: Vec<_> = (0..n)
            .flat_map(|column| {
                (0..blocks).flat_map(move |_| {
                    0x3c00u16
                        .to_le_bytes()
                        .into_iter()
                        .chain([code(column) as u8; 32])
                })
            })
            .collect();
        let inputs = [
            HostTensor::f32(&[m, k], &activations),
            HostTensor::u8(&packed_shape, &packed),
        ];
        let (graph, node) = model_node(format, &[m, k], &packed_shape, &[m, n], k, n, false);
        let result = run_gpu_with_workspace(&ep, &graph, node, &inputs, &[m, n])
            .unwrap_or_else(|error| panic!("CUDA packed prefill M={m} K={k} N={n}: {error}"));
        for (index, actual) in result.into_iter().enumerate() {
            let (row, column) = (index / n, index % n);
            assert_eq!(
                actual,
                2.0 * (row + 1) as f32 * f32::from(code(column)),
                "N={n} row={row} column={column}"
            );
        }
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn block_quantized_prefill_preserves_fp32_range_and_handles_unaligned_bias() {
    let ep = require_cuda();

    // 1) Regression: float32 BlockQuantizedMatMul prefill must not silently
    // narrow weights or activations to FP16 (Q8_0 scale=1024, q=127 -> 130048
    // exceeds FP16 max 65504 and must match exact FP32 CPU reference).
    {
        let (m, k, n) = (16usize, 32usize, 16usize);
        let (qk, block_bytes) = format_info("q8_0");
        let packed_shape = [n, k.div_ceil(qk), block_bytes];
        let mut packed = vec![0u8; n * block_bytes];
        let scale_bytes = half::f16::from_f32(1024.0).to_le_bytes();
        for block in packed.chunks_exact_mut(block_bytes) {
            block[..2].copy_from_slice(&scale_bytes);
            block[2..].fill(127u8);
        }
        let activations: Vec<f32> = (0..m * k)
            .map(|i| if i % k == 0 { 1.0 } else { 0.0 })
            .collect();
        let inputs = [
            HostTensor::f32(&[m, k], &activations),
            HostTensor::u8(&packed_shape, &packed),
        ];
        let (graph, node) = model_node("q8_0", &[m, k], &packed_shape, &[m, n], k, n, false);
        let expected = run_cpu(&graph, node, &inputs, &[m, n]);
        assert_eq!(expected[0], 130_048.0f32);
        let actual = run_gpu_with_workspace(&ep, &graph, node, &inputs, &[m, n]).unwrap();
        assert_close(&actual, &expected);
    }

    // 2) Regression: reusing a kernel whose CachedPrefillPlan was planned on a
    // 256-byte-aligned bias with a subsequent 4-byte-offset bias pointer must
    // reject the cached plan via GemmExPlan::supports and succeed via fallback.
    {
        let runtime = ep.runtime();
        let format = "gguf:q4_k";
        let (m, k, n) = (16usize, 256usize, 64usize);
        let (qk, block_bytes) = format_info(format);
        let packed_shape = [n, k.div_ceil(qk), block_bytes];
        let (activations, packed, bias) = random_gemm_case(format, m, k, n);
        let host_inputs = [
            HostTensor::f32(&[m, k], &activations),
            HostTensor::u8(&packed_shape, &packed),
            HostTensor::f32(&[n], &bias),
        ];
        let (graph, node) = model_node(format, &[m, k], &packed_shape, &[m, n], k, n, true);
        let expected = run_cpu(&graph, node, &host_inputs, &[m, n]);

        let model = Model::new(&graph);
        let concrete_shapes: Vec<Vec<usize>> =
            host_inputs.iter().map(|i| i.shape.clone()).collect();
        let kernel = ep
            .get_kernel(model.graph.node(node), &concrete_shapes, 1)
            .unwrap();

        let dev_a = ep.allocate(host_inputs[0].bytes.len(), 256).unwrap();
        let dev_b = ep.allocate(host_inputs[1].bytes.len(), 256).unwrap();
        // Allocate 1 extra f32 so bias can be placed either at offset 0 (256-byte aligned)
        // or at offset +4 bytes (4-byte aligned, not 16-byte aligned).
        let dev_bias = ep
            .allocate((n + 1) * std::mem::size_of::<f32>(), 256)
            .unwrap();
        let mut dev_out = ep
            .allocate(m * n * std::mem::size_of::<f32>(), 256)
            .unwrap();
        // SAFETY: each device allocation covers its respective host buffer.
        unsafe {
            runtime
                .htod(&host_inputs[0].bytes, cuptr(dev_a.as_ptr()))
                .unwrap();
            runtime
                .htod(&host_inputs[1].bytes, cuptr(dev_b.as_ptr()))
                .unwrap();
        }
        let a_shape = [m, k];
        let bias_shape = [n];
        let s_a = compute_contiguous_strides(&a_shape).unwrap();
        let s_b = compute_contiguous_strides(&packed_shape).unwrap();
        let s_bias = compute_contiguous_strides(&bias_shape).unwrap();
        let s_out = compute_contiguous_strides(&[m, n]).unwrap();
        let nan_bytes: Vec<u8> = std::iter::repeat_n(f32::NAN.to_ne_bytes(), m * n)
            .flatten()
            .collect();
        let mut workspace = None;

        for byte_offset in [0usize, 4usize] {
            // SAFETY: dev_bias has (n + 1) * 4 bytes, so offset 0 or 4 fits n f32s.
            unsafe {
                runtime
                    .htod(
                        &host_inputs[2].bytes,
                        cuptr(dev_bias.as_ptr().add(byte_offset)),
                    )
                    .unwrap();
                runtime.htod(&nan_bytes, cuptr(dev_out.as_ptr())).unwrap();
            }
            let views = [
                TensorView::new(
                    DevicePtr(dev_a.as_ptr()),
                    DataType::Float32,
                    &a_shape,
                    &s_a,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(dev_b.as_ptr()),
                    DataType::Uint8,
                    &packed_shape,
                    &s_b,
                    ep.device_id(),
                ),
                TensorView::new(
                    // SAFETY: byte_offset is 0 or 4 within dev_bias.
                    DevicePtr(unsafe { dev_bias.as_ptr().add(byte_offset) }),
                    DataType::Float32,
                    &bias_shape,
                    &s_bias,
                    ep.device_id(),
                ),
            ];
            let out_shape = [m, n];
            let mut out_mut = [TensorMut::new(
                DevicePtrMut(dev_out.as_mut_ptr()),
                DataType::Float32,
                &out_shape,
                &s_out,
                ep.device_id(),
            )];
            common::execute_kernel(&ep, kernel.as_ref(), &views, &mut out_mut, &mut workspace)
                .unwrap();
            let mut actual_bytes = vec![0u8; m * n * std::mem::size_of::<f32>()];
            // SAFETY: dev_out covers actual_bytes.
            unsafe {
                runtime
                    .dtoh(&mut actual_bytes, cuptr(dev_out.as_ptr()))
                    .unwrap();
            }
            let actual: Vec<f32> = actual_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_close(&actual, &expected);
        }

        if let Some(ws) = workspace {
            ep.deallocate_workspace(ws).unwrap();
        }
        ep.deallocate(dev_a).unwrap();
        ep.deallocate(dev_b).unwrap();
        ep.deallocate(dev_bias).unwrap();
        ep.deallocate(dev_out).unwrap();
    }
}

#[test]
#[ignore = "opt-in real-checkpoint test; set ONNX_GENAI_GLM52_UD_IQ1S_CHECKPOINT"]
fn glm52_ud_iq1s_real_blocks_match_cpu_on_cuda() {
    let root = std::env::var("ONNX_GENAI_GLM52_UD_IQ1S_CHECKPOINT")
        .expect("set ONNX_GENAI_GLM52_UD_IQ1S_CHECKPOINT to the official checkpoint directory");
    let ep = require_cuda();
    let cases = [
        (
            "iq1_s",
            "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            3_374_539_520u64,
        ),
        (
            "iq2_xxs",
            "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            17_617_400_576,
        ),
        (
            "iq3_xxs",
            "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            2_131_092_224,
        ),
        (
            "iq4_xs",
            "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            15_892_755_200,
        ),
        (
            "q2_k",
            "GLM-5.2-UD-IQ1_S-00006-of-00006.gguf",
            16_942_690_656,
        ),
        (
            "q3_k",
            "GLM-5.2-UD-IQ1_S-00006-of-00006.gguf",
            15_548_248_416,
        ),
        (
            "q5_k",
            "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            1_265_416_960,
        ),
        (
            "q6_k",
            "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            1_203_485_440,
        ),
        (
            "q8_0",
            "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            17_604_031_232,
        ),
    ];
    for (format, shard, offset) in cases {
        let (qk, block_bytes) = format_info(format);
        let mut packed = vec![0u8; block_bytes];
        let mut file = std::fs::File::open(std::path::Path::new(&root).join(shard)).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.read_exact(&mut packed).unwrap();
        let activation: Vec<f32> = (0..qk)
            .map(|index| ((index * 17 % 29) as f32 - 14.0) / 16.0)
            .collect();
        let packed_shape = [1, 1, block_bytes];
        let inputs = [
            HostTensor::f32(&[1, qk], &activation),
            HostTensor::u8(&packed_shape, &packed),
        ];
        let (graph, node) = model_node(format, &[1, qk], &packed_shape, &[1, 1], qk, 1, false);
        let expected = run_cpu(&graph, node, &inputs, &[1, 1]);
        let actual = run_gpu(&ep, &graph, node, &inputs, &[1, 1]).unwrap();
        assert_close(&actual, &expected);
    }
}
