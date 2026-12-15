//! A real QMoE Session boundary with explicit weight provenance and production funding.
use super::*;
use onnx_runtime_loader::{WeightStore, load_model_with_weights};
use onnx_runtime_session::{InferenceSession, Tensor as SessionTensor};
use std::path::Path;

fn resources(
    limit: u64,
) -> (
    Arc<CpuExecutionProvider>,
    Arc<LedgerGovernor>,
    HostWorkspacePool,
    ProcessMemoryManager,
) {
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        limit,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, governor.clone()).unwrap();
    let memory = DerivedWeightMemory::governed(governor.as_ref(), HolderId::new(13)).unwrap();
    let resources = CpuMemoryResources::new(
        memory,
        CpuWeightCacheLimits {
            dense_bytes: 0,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    (provider, governor, pool, manager)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Mmap,
    Inline,
}
impl std::str::FromStr for Source {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "mmap" => Ok(Self::Mmap),
            "inline" => Ok(Self::Inline),
            _ => Err(
                "--qmoe-source must be mmap or inline; select the actual weight provenance to benchmark",
            ),
        }
    }
}
impl Source {
    fn label(self) -> &'static str {
        match self {
            Self::Mmap => "mmap",
            Self::Inline => "inline",
        }
    }
    fn offload(self) -> &'static str {
        match self {
            Self::Mmap => "1",
            Self::Inline => "0",
        }
    }
    fn timed_case(self) -> &'static str {
        match self {
            Self::Mmap => "qmoe_serial_run_and_output_drop",
            Self::Inline => "qmoe_inline_run_and_output_drop",
        }
    }
}

pub(super) fn run(selected: usize, samples: usize, smoke: bool, source: Source) {
    assert!(
        [1, 4].contains(&selected),
        "--qmoe-transient selects 1 or 4 fixture experts"
    );
    assert_eq!(
        std::env::var("ONNX_GENAI_WEIGHT_OFFLOAD").as_deref(),
        Ok(source.offload()),
        "set ONNX_GENAI_WEIGHT_OFFLOAD={} for --qmoe-source={}",
        source.offload(),
        source.label()
    );
    assert_eq!(
        std::env::var("ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH").as_deref(),
        Ok("0")
    );
    // These are properties of the checked-in fixture, not runtime dimensions.
    const ROWS: usize = 4;
    const HIDDEN: usize = 16;
    const EXPERTS: usize = 4;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../onnx-runtime-ep-cpu/tests/fixtures/qmoe_weight_offload/model.onnx.textproto");
    let (graph, store) =
        load_model_with_weights(&path, &onnx_runtime_loader::OnnxLoadLimits::default()).unwrap();
    assert!(
        graph
            .initializers()
            .values()
            .all(|weight| matches!(weight, WeightRef::External { .. }))
    );
    let source_per_expert = graph
        .initializers()
        .values()
        .map(|weight| store.bytes(weight).unwrap().len())
        .sum::<usize>()
        / EXPERTS;
    let payload = (HIDDEN * HIDDEN * 2 * std::mem::size_of::<f32>()) as u64;
    let input = SessionTensor::from_f32(
        &[ROWS, HIDDEN],
        &(0..ROWS * HIDDEN)
            .map(|i| (i % 13) as f32 * 0.125 - 0.75)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut routes = vec![-3f32; ROWS * EXPERTS];
    for row in 0..ROWS {
        routes[row * EXPERTS + if selected == 1 { 0 } else { row }] = 9.;
    }
    let router = SessionTensor::from_f32(&[ROWS, EXPERTS], &routes).unwrap();
    let inputs = [("X", &input), ("router", &router)];
    let build = |graph: Graph, store: Arc<WeightStore>, provider: Arc<CpuExecutionProvider>| {
        InferenceSession::from_graph_with_provider(
            graph,
            store,
            path.parent().unwrap(),
            provider,
            None,
        )
        .unwrap()
    };
    // Resident arithmetic reference with unlimited headroom, outside timing.
    // For inline timing this uses the same storage path, not an independent
    // arithmetic implementation; cross-build output bits must also agree.
    let mut resident = graph.clone();
    for (_, weight) in resident.initializers_mut() {
        *weight = WeightRef::Inline(
            TensorData::from_raw(
                weight.dtype(),
                weight.dims().to_vec(),
                store.bytes(weight).unwrap().to_vec(),
            )
            .into(),
        );
    }
    let (provider, governor, pool, manager) = resources(u64::MAX);
    let mut reference = build(
        resident.clone(),
        Arc::new(WeightStore::new()),
        provider.clone(),
    );
    let expected = reference.run(&inputs).unwrap()[0]
        .try_as_slice_f32()
        .unwrap()
        .to_vec();
    assert!(expected.iter().any(|v| *v != 0.));
    drop(reference);
    drop(provider);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    let (graph, store) = match source {
        Source::Mmap => (graph, store),
        Source::Inline => (resident, Arc::new(WeightStore::new())),
    };
    assert!(
        graph.initializers().values().all(|weight| match source {
            Source::Mmap => matches!(weight, WeightRef::External { .. }),
            Source::Inline => matches!(weight, WeightRef::Inline(_)),
        }),
        "timed graph must match --qmoe-source={}",
        source.label()
    );
    let (provider, governor, pool, manager) = resources(u64::MAX);
    let mut probe = build(graph.clone(), store.clone(), provider.clone());
    drop(probe.run(&inputs).unwrap());
    let charged = manager.process_used(Tier::Host);
    assert!(charged > 0);
    assert_eq!(governor.used(Tier::Host), charged);
    drop(probe);
    drop(provider);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    let (provider, governor, pool, manager) = resources(charged + payload);
    let mut session = build(graph, store, provider.clone());
    let warm = Instant::now();
    let mut calls = 0;
    while calls < 2 || (!smoke && warm.elapsed() < std::time::Duration::from_millis(200)) {
        drop(session.run(&inputs).unwrap());
        calls += 1;
    }
    let ids = workspace_ids(&manager);
    assert!(!ids.is_empty());
    {
        let mut before = onnx_runtime_ep_cpu::weight_offload_stats();
        let outputs = session.run(&inputs).unwrap();
        let actual = outputs[0].try_as_slice_f32().unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // Emit actual results outside timing for cross-build byte identity.
        println!(
            "oracle\t{selected}\t{:?}",
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        drop(outputs);
        let mut after = onnx_runtime_ep_cpu::weight_offload_stats();
        match source {
            Source::Mmap => {
                assert_eq!(after.layer_executions - before.layer_executions, 1);
                assert_eq!(
                    after.unique_experts_per_batch - before.unique_experts_per_batch,
                    selected as u64
                );
                assert_eq!(
                    after.bytes_read_from_mmap - before.bytes_read_from_mmap,
                    (selected * source_per_expert) as u64
                );
                assert_eq!(
                    after.host_cache_misses - before.host_cache_misses,
                    selected as u64
                );
                assert_eq!(after.host_cache_hits, before.host_cache_hits);
                assert_eq!(after.peak_dequantized_experts, 1);
                assert_eq!(after.owned_host_cache_bytes, 0);
                assert_eq!(after.host_cache_budget_bytes, 0);
            }
            Source::Inline => {
                // OS counters change independently of offload bookkeeping.
                before.linux_process = None;
                after.linux_process = None;
                assert_eq!(
                    after, before,
                    "inline execution must not fabricate offload traffic/cache/residency statistics"
                );
            }
        }
        assert_eq!(manager.process_used(Tier::Host), charged);
        assert_eq!(governor.used(Tier::Host), charged);
        assert_eq!(workspace_ids(&manager), ids);
    }
    println!(
        "case\tqmoe_serial\t{selected}\t{ROWS}\tworkspace={charged}\tpayload={payload}\towners={ids:?}\tsource={}",
        source.label()
    );
    // No observer governor is present. Built-in production metrics remain
    // part of both arms; all validation and output inspection is outside timing.
    for sample in 0..samples {
        scalar("qmoe_scalar_control", selected, ROWS, sample, smoke);
        for _ in 0..2 {
            timed(
                source.timed_case(),
                selected,
                ROWS,
                sample,
                if smoke { 2 } else { 64 },
                smoke,
                || {
                    drop(black_box(session.run(&inputs).unwrap()));
                },
            );
            assert_eq!(manager.process_used(Tier::Host), charged);
            assert_eq!(governor.used(Tier::Host), charged);
            assert_eq!(workspace_ids(&manager), ids);
            let actual = session.run(&inputs).unwrap();
            assert_eq!(actual[0].try_as_slice_f32().unwrap(), expected);
        }
        scalar("qmoe_scalar_control", selected, ROWS, sample, smoke);
    }
    drop(session);
    drop(provider);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}
