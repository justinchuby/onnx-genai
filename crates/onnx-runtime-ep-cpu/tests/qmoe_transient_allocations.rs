//! FC-sized allocation witness, not a whole-kernel allocation or latency claim.
#[path = "support/allocation_observer.rs"]
mod allocation_observer;
#[path = "../benches/common/mod.rs"]
mod common;
use allocation_observer::watched;
use common::{FloatDType, PreparedKernel, Tensor};
use onnx_runtime_ep_api::{
    DeviceId, DevicePtr, ExecutionProvider, ExternalMmapRegion, TensorBacking, TensorView,
};
use onnx_runtime_ep_cpu::{
    CpuExecutionProvider, CpuMemoryResources, CpuWeightCacheLimits, DerivedWeightMemory,
};
use onnx_runtime_ir::{DataType, WeightRef};
use onnx_runtime_loader::{WeightStore, load_model_with_weights};
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
use std::{hint::black_box, path::Path};

fn mapped<'a>(store: &'a WeightStore, weight: &'a WeightRef, strides: &'a [i64]) -> TensorView<'a> {
    let bytes = store.bytes(weight).unwrap();
    let (mapping_id, offset, len) = store.external_mmap_provenance(weight).unwrap();
    TensorView::new(
        DevicePtr(bytes.as_ptr().cast()),
        weight.dtype(),
        weight.dims(),
        strides,
        DeviceId::cpu(),
    )
    .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
        mapping_id,
        offset,
        len,
    }))
}

#[test]
fn serial_qmoe_reuses_fc_backing_after_the_first_expert() {
    const NAME: &str = "serial_qmoe_reuses_fc_backing_after_the_first_expert";
    if std::env::var_os("NXRT_QMOE_ALLOCATION_CHILD").is_none() {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME])
            .env("NXRT_QMOE_ALLOCATION_CHILD", "1")
            .env("ONNX_GENAI_WEIGHT_OFFLOAD", "1")
            .env("ONNX_GENAI_WEIGHT_OFFLOAD_HOST_BYTES", "0")
            .env("ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH", "0")
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && stdout.contains(&format!("test {NAME} ... ok")),
            "{}\n{}",
            stdout,
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }
    onnx_runtime_ep_cpu::kernels::matmul_nbits::set_decode_thread_budget(Some(1)).unwrap();
    assert_eq!(
        std::env::var("ONNX_GENAI_WEIGHT_OFFLOAD").as_deref(),
        Ok("1")
    );
    assert_eq!(
        std::env::var("ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH").as_deref(),
        Ok("0")
    );
    const R: usize = 4;
    const H: usize = 16;
    const E: usize = 4;
    const FC_BYTES: usize = H * H * size_of::<f32>();
    const SENTINEL: usize = 1_000_003;
    let (_, count) = watched([FC_BYTES, SENTINEL], || {
        black_box(vec![0u8; black_box(FC_BYTES)]);
        black_box(vec![0u8; black_box(SENTINEL)]);
    });
    assert_eq!(
        count,
        [1, 1],
        "the size observer must see real positive allocations"
    );
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/qmoe_weight_offload/model.onnx.textproto");
    let (graph, store) =
        load_model_with_weights(path, &onnx_runtime_loader::OnnxLoadLimits::default()).unwrap();
    let node = graph
        .nodes()
        .iter()
        .find_map(|(_, n)| (n.op_type == "QMoE").then_some(n))
        .unwrap();
    let refs = [2, 3, 5, 6].map(|i| &graph.initializers()[&node.inputs()[i].unwrap()]);
    let strides = refs.map(|weight| {
        let mut stride = 1i64;
        let mut result = vec![0; weight.dims().len()];
        for axis in (0..result.len()).rev() {
            result[axis] = stride;
            stride *= i64::try_from(weight.dims()[axis]).unwrap();
        }
        result
    });
    let weights = std::array::from_fn::<_, 4, _>(|i| mapped(&store, refs[i], &strides[i]));
    let x = Tensor::floats(
        FloatDType::F32,
        &[R, H],
        &(0..R * H)
            .map(|i| (i % 13) as f32 * 0.125 - 0.75)
            .collect::<Vec<_>>(),
    );
    for selected in [1, 4] {
        let mut routes = vec![-3.; R * E];
        for row in 0..R {
            routes[row * E + if selected == 1 { 0 } else { row }] = 9.;
        }
        let router = Tensor::floats(FloatDType::F32, &[R, E], &routes);
        let inputs = [
            x.view(),
            router.view(),
            weights[0],
            weights[1],
            TensorView::absent(DataType::Float32),
            weights[2],
            weights[3],
        ];
        let mut reference = None;
        for governed in [false, true] {
            // Ungoverned execution cannot construct the reuse window and is a
            // numerical/allocation control, not an alternative timed governor.
            let governor = LedgerGovernor::new(LeaseLedger::new_for_device(
                onnx_runtime_memory_api::DeviceKey::HOST,
                0,
                (2 * FC_BYTES) as u64,
                0,
            ));
            let memory = if governed {
                DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap()
            } else {
                Default::default()
            };
            let cpu = CpuExecutionProvider::with_resources(
                CpuMemoryResources::new(
                    memory,
                    CpuWeightCacheLimits {
                        dense_bytes: 0,
                        expert_bytes: 0,
                    },
                )
                .unwrap(),
            )
            .unwrap();
            let kernel = cpu.get_kernel(node, &[], 1).unwrap();
            let mut output = Tensor::zeros(FloatDType::F32, &[R, H]);
            let mut prepared = PreparedKernel::new(&cpu, kernel, &inputs, &[output.view_mut()]);
            prepared.execute(&inputs, &mut [output.view_mut()]).unwrap();
            for _ in 0..3 {
                let before = onnx_runtime_ep_cpu::weight_offload_stats();
                let (result, counts) = watched([FC_BYTES, SENTINEL], || {
                    prepared.execute(&inputs, &mut [output.view_mut()])
                });
                result.unwrap();
                assert_eq!(
                    counts,
                    [if governed { 2 } else { 2 * selected }, 0],
                    "selected={selected}, governed={governed}"
                );
                let after = onnx_runtime_ep_cpu::weight_offload_stats();
                assert_eq!(
                    after.host_cache_misses - before.host_cache_misses,
                    selected as u64
                );
                assert_eq!(after.host_cache_hits, before.host_cache_hits);
                assert_eq!(
                    after.bytes_read_from_mmap - before.bytes_read_from_mmap,
                    (selected * 384) as u64
                );
                assert_eq!(after.owned_host_cache_bytes, 0);
                assert_eq!(governor.used(Tier::Host), 0);
                let bits = output
                    .f32s()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>();
                if let Some(expected) = &reference {
                    assert_eq!(&bits, expected);
                } else {
                    reference = Some(bits);
                }
            }
        }
    }
}
