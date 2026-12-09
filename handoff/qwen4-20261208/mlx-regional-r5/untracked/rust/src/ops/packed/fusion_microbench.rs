//! Opt-in kernel and backing isolation, not an end-to-end checkpoint benchmark.

use super::*;
use crate::engine::{OutRef, Plan};
use crate::mlx::{Array, Stream, VectorArray};
use std::time::Instant;

const EXPERTS: i32 = 256;
const SELECTED: i32 = 8;
const WARM_ITERATIONS: usize = 10;

fn reference(name: &str) -> TensorRef {
    TensorRef {
        name: name.into(),
        source: Src::Intermediate,
        ..TensorRef::absent()
    }
}

fn node(op: &str, inputs: &[&str], outputs: &[(&str, ort::ONNXTensorElementDataType)]) -> NodeDesc {
    let mut node = NodeDesc::new(op.into(), String::new(), 29, CompileShapeSafety::Shapeless);
    node.inputs = inputs.iter().map(|name| reference(name)).collect();
    node.outputs = outputs
        .iter()
        .map(|&(name, otype)| OutRef {
            name: name.into(),
            external: false,
            ctx_index: 0,
            otype,
        })
        .collect();
    node
}

/// Valid GGUF Q4_K: two finite nonzero half scales, twelve packed 6-bit scale/min
/// bytes, then 128 packed quant bytes. No logical floating-point bank is constructed.
fn encoded_bank() -> Vec<u8> {
    let blocks = EXPERTS as usize * 512 * 2048 / 256;
    // Precompute a small family of genuine blocks: constructing 151 MB should not
    // turn a debug test into a 134-million-iteration scalar codec benchmark.
    let mut templates = [[0u8; 144]; 16];
    for (variant, bytes) in templates.iter_mut().enumerate() {
        bytes[..2].copy_from_slice(&0x1c00u16.to_le_bytes()); // d = 2^-8
        bytes[2..4].copy_from_slice(&0x1800u16.to_le_bytes()); // dmin = 2^-9
        bytes[4..16].fill(0x11);
        for (index, byte) in bytes[16..].iter_mut().enumerate() {
            let low = (variant + index) & 15;
            let high = (variant * 3 + index + 5) & 15;
            *byte = (low | high << 4) as u8;
        }
    }
    let mut bytes = vec![0u8; blocks * 144];
    for (block, bytes) in bytes.chunks_exact_mut(144).enumerate() {
        let expert = block / (512 * 2048 / 256);
        bytes.copy_from_slice(&templates[(block ^ expert) & 15]);
    }
    assert_eq!(bytes.len(), 150_994_944);
    bytes
}

#[cfg(unix)]
fn process_cpu_seconds() -> Option<f64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    Some(
        usage.ru_utime.tv_sec as f64
            + usage.ru_stime.tv_sec as f64
            + (usage.ru_utime.tv_usec as f64 + usage.ru_stime.tv_usec as f64) * 1e-6,
    )
}

#[cfg(not(unix))]
fn process_cpu_seconds() -> Option<f64> {
    None
}

fn evaluate(array: mlx::mlx_array) {
    let mut arrays = VectorArray::new();
    arrays.append(array);
    crate::mlx::eval(&arrays).unwrap();
}

fn bind(
    ctx: &mut TranslationContext<'_>,
    name: &str,
    array: mlx::mlx_array,
    otype: ort::ONNXTensorElementDataType,
) {
    ctx.bind(
        &OutRef {
            name: name.into(),
            external: false,
            ctx_index: 0,
            otype,
        },
        array,
    );
}

struct Measurements {
    outputs: Vec<Vec<f32>>,
    header: String,
}

fn run_case(
    label: &str,
    encoded: &[u8],
    experts: i32,
    n: i32,
    k: i32,
    flatten: bool,
) -> Measurements {
    run_backing_case(label, encoded, experts, n, k, flatten, None)
}

fn run_backing_case(
    label: &str,
    encoded: &[u8],
    experts: i32,
    n: i32,
    k: i32,
    flatten: bool,
    mapped: Option<(std::sync::Arc<crate::host_bytes::HostBytes>, bool)>,
) -> Measurements {
    let stream = Stream::new_default_gpu();
    let mut plan = Plan::new(Vec::new());
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    assert!(
        gpu::is_gpu(&ctx).unwrap(),
        "microbenchmark requires actual Metal execution"
    );
    let (m, slots) = if flatten {
        (SELECTED, 1)
    } else {
        (1, SELECTED)
    };
    let source = match &mapped {
        None => "owned_materialized_MLX",
        Some((_, false)) => "real_mmap_managed_MLX",
        Some((_, true)) => "real_mmap_native_immutable_import",
    };
    let packed = match mapped {
        None => Array::from_data(
            encoded.as_ptr().cast(),
            &[encoded.len() as i32],
            mlx::mlx_dtype__MLX_UINT8,
        ),
        Some((storage, false)) => {
            Array::from_owned_data(storage, &[encoded.len() as i32], mlx::mlx_dtype__MLX_UINT8)
        }
        Some((storage, true)) => native_mapped_array(storage, encoded.len()),
    };
    let packed = ctx.keep(packed);
    // Materialize the identical weight leaf before all timed iterations.
    evaluate(packed);
    bind(
        &mut ctx,
        "packed",
        packed,
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
    );
    let scores: Vec<f32> = (0..experts).map(|expert| -(expert as f32)).collect();
    let scores = ctx.keep(Array::from_data(
        scores.as_ptr().cast(),
        &[1, experts],
        mlx::mlx_dtype__MLX_FLOAT32,
    ));
    bind(&mut ctx, "scores", scores, FLOAT);
    let base: Vec<f32> = (0..m * k)
        .map(|i| ((i % 17) as f32 - 8.0) / 128.0)
        .collect();
    let base = ctx.keep(Array::from_data(
        base.as_ptr().cast(),
        &[m, k],
        mlx::mlx_dtype__MLX_FLOAT32,
    ));
    evaluate(base);
    let mut topk = node(
        "TopK",
        &["scores"],
        &[("values", FLOAT), ("top_indices", INT64)],
    );
    topk.since_version = 1;
    topk.ints
        .extend([("axis".into(), -1), ("k".into(), i64::from(SELECTED))]);
    let shape = ctx.from_host_i64(&[i64::from(m), i64::from(slots)], &[2]);
    bind(&mut ctx, "route_shape", shape, INT64);
    let view = node(
        "Reshape",
        &["top_indices", "route_shape"],
        &[("indices", INT64)],
    );
    let mut decode = node("DequantizePacked", &["packed"], &[("decoded", FLOAT)]);
    decode.strings.insert("format".into(), "gguf:q4_k".into());
    decode.int_arrays.insert(
        "shape".into(),
        vec![i64::from(experts), i64::from(n), i64::from(k)],
    );
    let mut grouped = node(
        "GroupedMatMul",
        &["x", "decoded", "indices"],
        &[("y", FLOAT)],
    );
    grouped.ints.insert("transB".into(), 1);
    let mut nodes = vec![topk, view, decode, grouped];
    recognize_with_policy(&mut nodes, true).unwrap();
    let grouped = &nodes[3];
    let header = grouped
        .packed_weight
        .as_ref()
        .unwrap()
        .matmul_header(k, n, true);
    ctx.translate_nodes(&nodes[..2]).unwrap();
    evaluate(ctx.resolve(&reference("indices")).unwrap());
    // Any accidental dynamic route payload read inside production product() is an error.
    ctx.set_general_trace();
    let mut outputs = Vec::new();
    for iteration in 0..=WARM_ITERATIONS {
        let fault_start = process_faults();
        let cpu_start = process_cpu_seconds();
        let started = Instant::now();
        // A new nonzero varying input dependency forces real execution on every iteration.
        // Re-evaluating one previously materialized y would benchmark a cached leaf instead.
        let variation = ctx.scalar_f32((iteration + 1) as f32 / 1024.0);
        let x = ctx.add(base, variation).unwrap();
        bind(&mut ctx, "x", x, FLOAT);
        let _ = fused::take_test_kernel_kind();
        assert!(execute(&mut ctx, grouped).unwrap());
        assert_eq!(fused::take_test_kernel_kind(), Some(KernelKind::Matvec));
        let y = ctx.resolve(&reference("y")).unwrap();
        evaluate(y);
        let values = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float32(y), (m * slots * n) as usize)
        }
        .to_vec();
        assert!(values.iter().all(|value| value.is_finite()));
        let checksum: f64 = values.iter().map(|&value| f64::from(value)).sum();
        let wall_s = started.elapsed().as_secs_f64();
        let process_cpu_s = cpu_start
            .zip(process_cpu_seconds())
            .map(|(start, end)| end - start);
        eprintln!(
            "q4k_microbench {}",
            serde_json::json!({
                "source":source,
                "fault_delta": fault_start.zip(process_faults()).map(|(a,b)| [b.0-a.0,b.1-a.1]),
                "case":label,"experts":experts,"encoded_bytes":encoded.len(),
                "M":m,"S":slots,"N":n,"K":k,"iteration":iteration,
                "phase":if iteration==0 {"cold_first_eval"} else {"warm"},
                "wall_s":wall_s,"process_cpu_s":process_cpu_s,"checksum":checksum,
                "pipeline_cache":"shared_process_first_case_may_compile_later_cases_reuse"
            })
        );
        outputs.push(values);
    }
    assert!(
        outputs.windows(2).all(|pair| pair[0] != pair[1]),
        "varying x must change actual outputs"
    );
    Measurements { outputs, header }
}

#[test]
#[ignore = "explicit GPU Q4K whole/compact kernel microbenchmark; run under the host computation lock"]
fn q4k_whole_vs_compact_owned_gpu() {
    let whole = encoded_bank();
    let compact = whole[..whole.len() * SELECTED as usize / EXPERTS as usize].to_vec();
    assert_eq!(compact.len(), 4_718_592);
    for (label, n, k, flatten) in [("up_gate", 512, 2048, false), ("down", 2048, 512, true)] {
        let full = run_case(&format!("{label}_whole"), &whole, EXPERTS, n, k, flatten);
        let selected = run_case(
            &format!("{label}_compact"),
            &compact,
            SELECTED,
            n,
            k,
            flatten,
        );
        assert_eq!(
            full.header, selected.header,
            "E and buffer identity must not change MSL header/key"
        );
        for (full, selected) in full.outputs.iter().zip(&selected.outputs) {
            for (&a, &b) in full.iter().zip(selected) {
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + a.abs()),
                    "whole/compact output mismatch: {a} vs {b}"
                );
            }
        }
    }
}

#[cfg(unix)]
fn process_faults() -> Option<(i64, i64)> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    Some((usage.ru_minflt as i64, usage.ru_majflt as i64))
}
#[cfg(not(unix))]
fn process_faults() -> Option<(i64, i64)> {
    None
}

#[cfg(nxrt_resources)]
fn native_mapped_array(
    storage: std::sync::Arc<crate::host_bytes::HostBytes>,
    bytes: usize,
) -> Array {
    unsafe extern "C" fn release(owner: *mut std::ffi::c_void) {
        drop(unsafe { std::sync::Arc::<crate::host_bytes::HostBytes>::from_raw(owner.cast()) });
    }
    let (base, backing_bytes, offset) = storage.window().expect("actual mmap owner required");
    let mut array = Array::new();
    let stream = Stream::new_default_cpu();
    assert_eq!(
        unsafe {
            mlx::mlx_zeros(
                array.as_mut_ptr(),
                [bytes as i32].as_ptr(),
                1,
                mlx::mlx_dtype__MLX_UINT8,
                stream.as_raw(),
            )
        },
        0
    );
    let mut source: ort::NxrtSourceInfo = unsafe { std::mem::zeroed() };
    source.struct_size = std::mem::size_of_val(&source) as u32;
    source.present = 1;
    source.identity = base as u64;
    source.base = base.cast();
    source.backing_bytes = backing_bytes as u64;
    source.view_offset = offset as u64;
    source.view_bytes = bytes as u64;
    // Test-owned mapping lifetime, exercising the production native importer;
    // this fixture is not an Engine resource-admission benchmark.
    source.funded_bytes = backing_bytes as u64;
    source.funding_tier = 1;
    let owner = std::sync::Arc::into_raw(storage).cast_mut().cast();
    let mut error = [0; 1024];
    let status = unsafe {
        ort::nxrt_mlx_import_immutable(
            array.as_raw().ctx,
            &source,
            owner,
            Some(release),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    assert_eq!(
        status,
        0,
        "native mmap import: {}",
        unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy()
    );
    array
}
#[cfg(not(nxrt_resources))]
fn native_mapped_array(_: std::sync::Arc<crate::host_bytes::HostBytes>, _: usize) -> Array {
    panic!("native mmap benchmark requires nxrt resource SDK")
}

#[test]
#[ignore = "explicit 151MB mmap/no-copy backing isolation; requires canonical host lock"]
fn q4k_mmap_vs_owned_gpu() {
    use std::io::Write;
    let encoded = encoded_bank();
    let path = std::env::temp_dir().join(format!("nxrt-q4k-mmap-micro-{}.bin", std::process::id()));
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let cleanup = Cleanup(path.clone());
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.write_all(&encoded).unwrap();
    file.sync_all().unwrap();
    drop(file);
    let mapped = crate::host_bytes::map_file_range(&path, 0, encoded.len())
        .unwrap()
        .expect("mapped initializers must be enabled for this fixture");
    assert!(mapped.window().is_some());
    let reference = run_case("owned_control_before", &encoded, EXPERTS, 512, 2048, false);
    for (label, backing) in [
        ("mapped_managed", Some((mapped.clone(), false))),
        ("mapped_native", Some((mapped.clone(), true))),
        ("owned_control_after", None),
    ] {
        let actual = run_backing_case(label, &encoded, EXPERTS, 512, 2048, false, backing);
        assert_eq!(reference.header, actual.header);
        assert_eq!(
            reference.outputs, actual.outputs,
            "backing must not change numerical outputs"
        );
    }
    drop(mapped);
    drop(cleanup);
}

/// Real immutable checkpoint windows. The manifest is explicit so this ignored
/// experiment never searches for or downloads a model in an ordinary test run.
struct CheckpointBank {
    name: String,
    path: std::path::PathBuf,
    offset: u64,
    bytes: usize,
    dimensions: [i32; 3],
}

#[test]
#[ignore = "explicit original GGUF multi-bank VM working-set experiment; requires canonical host lock"]
fn q4k_checkpoint_working_set_gpu() {
    let manifest = std::env::var("NXRT_Q4K_MICRO_MANIFEST")
        .expect("set NXRT_Q4K_MICRO_MANIFEST to an explicit checked GGUF bank manifest");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(manifest).unwrap()).unwrap();
    let banks: Vec<CheckpointBank> = metadata
        .as_array()
        .expect("manifest must be a JSON array")
        .iter()
        .map(|bank| CheckpointBank {
            name: bank["name"].as_str().unwrap().into(),
            path: bank["path"].as_str().unwrap().into(),
            offset: bank["offset"].as_u64().unwrap(),
            bytes: usize::try_from(bank["bytes"].as_u64().unwrap()).unwrap(),
            dimensions: bank["dimensions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| i32::try_from(d.as_i64().unwrap()).unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .expect("bank dimensions must be K,N,E"),
        })
        .collect();
    assert!(!banks.is_empty());
    let started = Instant::now();
    let faults = process_faults();
    let mut leaves = Vec::new();
    let mut grouped_nodes = Vec::new();
    for bank in &banks {
        let [k, n, experts] = bank.dimensions;
        assert_eq!(experts, EXPERTS);
        assert_eq!(
            bank.bytes,
            k as usize * n as usize * experts as usize / 256 * 144
        );
        let storage = crate::host_bytes::map_file_range(&bank.path, bank.offset, bank.bytes)
            .unwrap()
            .expect("mapping must be enabled");
        leaves.push(native_mapped_array(storage, bank.bytes));
        let mut topk = node(
            "TopK",
            &["scores"],
            &[("values", FLOAT), ("top_indices", INT64)],
        );
        topk.since_version = 1;
        topk.ints
            .extend([("axis".into(), -1), ("k".into(), i64::from(SELECTED))]);
        let view = node(
            "Reshape",
            &["top_indices", "route_shape"],
            &[("indices", INT64)],
        );
        let mut decode = node("DequantizePacked", &["packed"], &[("decoded", FLOAT)]);
        decode.strings.insert("format".into(), "gguf:q4_k".into());
        decode.int_arrays.insert(
            "shape".into(),
            vec![i64::from(experts), i64::from(n), i64::from(k)],
        );
        let mut grouped = node(
            "GroupedMatMul",
            &["x", "decoded", "indices"],
            &[("y", FLOAT)],
        );
        grouped.ints.insert("transB".into(), 1);
        let mut nodes = vec![topk, view, decode, grouped];
        recognize_with_policy(&mut nodes, true).unwrap();
        assert!(
            nodes[3].packed_weight.is_some(),
            "{} must stay packed",
            bank.name
        );
        grouped_nodes.push(nodes);
    }
    eprintln!(
        "q4k_working_set {}",
        serde_json::json!({"phase":"import","banks":banks.len(),"encoded_bytes":banks.iter().map(|b|b.bytes).sum::<usize>(),"wall_s":started.elapsed().as_secs_f64(),"fault_delta":faults.zip(process_faults()).map(|(a,b)|[b.0-a.0,b.1-a.1])})
    );
    // Same compiled kernels and routes, varying scalar input at every bank. The
    // dependency through each prior output forces a full sequential traversal;
    // only one final eval/readback occurs, and no dense bank is ever produced.
    for (label, count) in [
        ("single_before", 1),
        ("all_banks", banks.len()),
        ("single_after", 1),
    ] {
        for iteration in 0..4 {
            let fault_start = process_faults();
            let cpu_start = process_cpu_seconds();
            let started = Instant::now();
            let stream = Stream::new_default_gpu();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                std::ptr::null(),
                std::ptr::null_mut(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            assert!(gpu::is_gpu(&ctx).unwrap());
            let scores: Vec<f32> = (0..EXPERTS).map(|e| -(e as f32)).collect();
            let scores = ctx.keep(Array::from_data(
                scores.as_ptr().cast(),
                &[1, EXPERTS],
                mlx::mlx_dtype__MLX_FLOAT32,
            ));
            bind(&mut ctx, "scores", scores, FLOAT);
            let shape = ctx.from_host_i64(&[1, i64::from(SELECTED)], &[2]);
            bind(&mut ctx, "route_shape", shape, INT64);
            ctx.translate_nodes(&grouped_nodes[0][..2]).unwrap();
            ctx.set_general_trace();
            let mut dependency = ctx.scalar_f32(0.0);
            let mut last = None;
            for bank in 0..count {
                let [k, _, _] = banks[bank].dimensions;
                bind(
                    &mut ctx,
                    "packed",
                    leaves[bank].as_raw(),
                    ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                );
                let base: Vec<f32> = (0..k)
                    .map(|i| ((i % 17) as f32 - 8.0) / 128.0 + (iteration + 1) as f32 / 1024.0)
                    .collect();
                let base = ctx.keep(Array::from_data(
                    base.as_ptr().cast(),
                    &[1, k],
                    mlx::mlx_dtype__MLX_FLOAT32,
                ));
                let x = ctx.add(base, dependency).unwrap();
                bind(&mut ctx, "x", x, FLOAT);
                let _ = fused::take_test_kernel_kind();
                assert!(execute(&mut ctx, &grouped_nodes[bank][3]).unwrap());
                assert_eq!(fused::take_test_kernel_kind(), Some(KernelKind::Matvec));
                let y = ctx.resolve(&reference("y")).unwrap();
                let mean = ctx
                    .emit(|out, stream| unsafe { mlx::mlx_mean(out, y, false, stream) })
                    .unwrap();
                let mean = ctx.unary(mlx::mlx_tanh, mean).unwrap();
                let scale = ctx.scalar_f32(1.0 / 1024.0);
                dependency = ctx.binary(mlx::mlx_multiply, mean, scale).unwrap();
                last = Some(y);
            }
            let y = last.unwrap();
            evaluate(y);
            let bytes = banks[count - 1].dimensions[1] as usize * SELECTED as usize;
            let output =
                unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_float32(y), bytes) };
            assert!(output.iter().all(|v| v.is_finite()));
            let checksum: f64 = output.iter().map(|&v| f64::from(v)).sum();
            eprintln!(
                "q4k_working_set {}",
                serde_json::json!({"phase":if iteration==0{"cold_first_eval"}else{"warm"},"case":label,"banks":count,"encoded_bytes":banks[..count].iter().map(|b|b.bytes).sum::<usize>(),"iteration":iteration,"wall_s":started.elapsed().as_secs_f64(),"process_cpu_s":cpu_start.zip(process_cpu_seconds()).map(|(a,b)|b-a),"fault_delta":fault_start.zip(process_faults()).map(|(a,b)|[b.0-a.0,b.1-a.1]),"checksum":checksum})
            );
        }
    }
}
