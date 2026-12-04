//! Parent/head CPU probe for batched NBits decoder admission. Run under the shared
//! host lock with RAYON_NUM_THREADS=1. PreparedKernel times live refinement and
//! compute with one preallocated benchmark scratch owner; it does not time a
//! governor loan. Warm issuer behavior is covered separately by governed tests.
//! Retained/declined grants, dense/strided sources and a shared-validation Relu control
//! are separate rows. Copy this exact harness to the parent for matched A/B.
mod common;
use common::{FloatDType, PreparedKernel, Tensor};
use onnx_runtime_ep_api::{ExecutionProvider, TensorMetadata};
use onnx_runtime_ep_cpu::{
    CpuExecutionProvider, CpuMemoryResources, CpuWeightCacheLimits, DerivedWeightMemory,
};
use onnx_runtime_ir::{Attribute, DataType, Node, NodeId};
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
use std::{hint::black_box, time::Instant};

#[cfg(unix)]
fn cpu_seconds() -> Option<f64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage writes the entire valid output structure on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    Some(
        usage.ru_utime.tv_sec as f64
            + usage.ru_utime.tv_usec as f64 / 1e6
            + usage.ru_stime.tv_sec as f64
            + usage.ru_stime.tv_usec as f64 / 1e6,
    )
}
#[cfg(not(unix))]
fn cpu_seconds() -> Option<f64> {
    None
}

fn digest(values: &[f32]) -> u64 {
    values.iter().fold(0u64, |hash, value| {
        hash.rotate_left(7) ^ u64::from(value.to_bits())
    })
}
fn timed(
    label: &str,
    k: usize,
    n: usize,
    iterations: usize,
    scratch: u64,
    samples: usize,
    mut execute: impl FnMut(),
) {
    for _ in 0..32 {
        execute();
    }
    for sample in 0..samples {
        let cpu = cpu_seconds();
        let start = Instant::now();
        for _ in 0..iterations {
            execute();
        }
        let wall_ns = start.elapsed().as_secs_f64() * 1e9 / iterations as f64;
        let cpu_ns = cpu
            .zip(cpu_seconds())
            .map(|(start, end)| format!("{:.3}", (end - start) * 1e9 / iterations as f64))
            .unwrap_or_else(|| "unavailable".into());
        println!(
            "sample\t{label}\t{k}\t{n}\t{scratch}\t{sample}\t{iterations}\t{wall_ns:.3}\t{cpu_ns}"
        );
    }
}

fn nbits(m: usize, k: usize, n: usize, strided: bool, retained: bool, samples: usize) {
    let block = 16usize;
    let blocks = k.div_ceil(block);
    let dense_bytes = k * n * 4;
    let governor = LedgerGovernor::new(LeaseLedger::new(
        0,
        if retained { dense_bytes as u64 } else { 0 },
        0,
    ));
    let memory = DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap();
    let provider = CpuExecutionProvider::with_resources(
        CpuMemoryResources::new(
            memory,
            CpuWeightCacheLimits {
                dense_bytes,
                expert_bytes: 0,
            },
        )
        .unwrap(),
    )
    .unwrap();
    let mut node = Node::new(NodeId(0), "MatMulNBits", vec![], vec![]);
    node.domain = "com.microsoft".into();
    for (name, value) in [("K", k), ("N", n), ("block_size", block), ("bits", 4)] {
        node.attributes
            .insert(name.into(), Attribute::Int(value as i64));
    }
    let mut kernel = provider.get_kernel(&node, &[vec![m, k]], 1).unwrap();
    kernel.set_constant_inputs(&[false, true, true, false, true]);
    let a = Tensor::floats(FloatDType::F32, &[m, k], &vec![0.5; m * k]);
    let step = if strided { 2 } else { 1 };
    let mut packed = vec![0xabu8; n * blocks * (block / 2) * step];
    for value in packed.iter_mut().step_by(step) {
        *value = 0x99;
    }
    let b = Tensor::u8(&[packed.len()], &packed);
    let scales = Tensor::floats(
        if strided {
            FloatDType::F16
        } else {
            FloatDType::F32
        },
        &[n, blocks],
        &vec![1.; n * blocks],
    );
    let mut groups = vec![99i32; k * step];
    for depth in 0..k {
        groups[depth * step] = (depth / block) as i32;
    }
    let groups = Tensor::i32(&[groups.len()], &groups);
    let bshape = [n, blocks, block / 2];
    let bstrides = [
        (blocks * block / 2 * step) as i64,
        (block / 2 * step) as i64,
        step as i64,
    ];
    let mut bv = b.view();
    bv.shape = &bshape;
    bv.strides = &bstrides;
    let gshape = [k];
    let gstrides = [step as i64];
    let mut gv = groups.view();
    gv.shape = &gshape;
    gv.strides = &gstrides;
    let inputs = [
        a.view(),
        bv,
        scales.view(),
        onnx_runtime_ep_api::TensorView::absent(DataType::Uint8),
        gv,
    ];
    let mut output = Tensor::zeros(FloatDType::F32, &[m, n]);
    let facts: Vec<_> = inputs
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect();
    let output_facts =
        [onnx_runtime_ep_api::OutputMetadata::from_view(&output.view_mut()).into_owned()];
    let cached = kernel.workspace_requirement(&facts, &output_facts).unwrap();
    let bytes = kernel
        .workspace_requirement_for_execution(
            &inputs,
            &[output.view_mut()],
            &facts,
            &output_facts,
            Some(cached),
        )
        .unwrap()
        .require_ready()
        .unwrap()
        .capacity
        .minimum();
    let mut prepared = PreparedKernel::new(&provider, kernel, &inputs, &[output.view_mut()]);
    let iterations = (8_000_000usize / (m * k * n)).clamp(10, 10_000);
    let label = format!(
        "nbits_m{m}_{}_{}",
        if strided { "strided" } else { "dense" },
        if retained { "cached" } else { "declined" }
    );
    timed(&label, k, n, iterations, bytes, samples, || {
        prepared
            .execute(black_box(&inputs), &mut [output.view_mut()])
            .unwrap();
    });
    let values = output.to_f32();
    assert!(values.iter().all(|&v| v == k as f32 * 0.5));
    assert_eq!(
        governor.used(Tier::Host),
        if retained { dense_bytes as u64 } else { 0 }
    );
    println!(
        "result\t{label}\t{k}\t{n}\t{}\t{}",
        digest(&values),
        governor.used(Tier::Host)
    );
}
fn relu(samples: usize) {
    let provider = CpuExecutionProvider::new().unwrap();
    let node = Node::new(NodeId(0), "Relu", vec![], vec![]);
    let kernel = provider.get_kernel(&node, &[vec![1024]], 17).unwrap();
    let input = Tensor::floats(FloatDType::F32, &[1024], &vec![0.25; 1024]);
    let inputs = [input.view()];
    let mut output = Tensor::zeros(FloatDType::F32, &[1024]);
    let mut prepared = PreparedKernel::new(&provider, kernel, &inputs, &[output.view_mut()]);
    timed("relu_control", 1024, 1, 10_000, 0, samples, || {
        prepared
            .execute(black_box(&inputs), &mut [output.view_mut()])
            .unwrap();
    });
    assert_eq!(output.to_f32(), vec![0.25; 1024]);
    println!(
        "result\trelu_control\t1024\t1\t{}\t0",
        digest(&output.to_f32())
    );
}
fn scalar_control(samples: usize) {
    let values = [0.25f32; 64];
    let mut result = 0.0f32;
    timed("scalar_control", 64, 1, 10_000, 0, samples, || {
        result = black_box(&values).iter().copied().sum();
        black_box(result);
    });
    assert_eq!(result, 16.0);
    println!("result\tscalar_control\t64\t1\t{}\t0", result.to_bits());
}
fn main() {
    if std::env::args().any(|arg| arg == "--test") {
        return;
    }
    let samples = std::env::var("NXRT_NBITS_SOURCE_SAMPLES")
        .map(|v| {
            v.parse::<usize>()
                .expect("NXRT_NBITS_SOURCE_SAMPLES must be a positive integer")
        })
        .unwrap_or(5);
    assert!(samples > 0, "NXRT_NBITS_SOURCE_SAMPLES must be positive");
    onnx_runtime_ep_cpu::kernels::matmul_nbits::set_decode_thread_budget(Some(1)).unwrap();
    println!("kind\tcase\tk\tn\tworkspace_bytes\tsample\titerations\twall_ns\tcpu_ns");
    scalar_control(samples);
    relu(samples);
    let m = std::env::var("NXRT_NBITS_PREFILL_ROWS")
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(8);
    assert!(m > 0);
    for (k, n) in [(16, 4), (256, 1), (256, 64), (1024, 256)] {
        for retained in [true, false] {
            for strided in [false, true] {
                nbits(m, k, n, strided, retained, samples);
            }
        }
    }
    scalar_control(samples);
    relu(samples);
}
