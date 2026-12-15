//! Real original IQ4_NL GGUF table -> standard DQ29/Gather -> actual CPU fusion.
//! The 1MiB guard covers managed numeric buffers/workspace, not process RSS or
//! the separate retained original mapping. No huge sparse file or full model.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{NGramConfig, NGramInputs, NGramLookup},
};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_loader::{AdmittedWeightSource, KeyedWeightFile, OpenedWeightSource, gguf_index};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_memory_api::{DeviceKey, MemoryError, Tier};
use onnx_runtime_memory_governor::{
    HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use onnx_runtime_session::{InferenceSession, Tensor};
use std::{
    error::Error,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
#[allow(dead_code)] // The canonical GGUF emitter also contains adapter helpers.
mod wire {
    include!("support/build_gguf_lora.rs");
}
const ROWS: usize = 8192;
const WIDTH: usize = 128;
const CAP: u64 = 1024 * 1024;
const NAME: &str = "per_layer_token_embd.weight";
const EOS: i64 = 2;
const MULT: [i64; 3] = [9_223_372_036_854_775_707, -9_223_372_036_854_775_706, 13];
// ggml-common.h kvalues_iq4nl, matching actual GGML type20. This independent
// scalar does not call the production unpacker or use unfused output as expected.
const CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
fn packed_rows() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(ROWS * (WIDTH / 32) * 18);
    for row in 0..ROWS {
        for block in 0..WIDTH / 32 {
            let scale = half::f16::from_f32(((row % 4 + block % 3 + 1) as f32) / 16.);
            bytes.extend(scale.to_le_bytes());
            for lane in 0..16 {
                let low = ((row + block + lane * 3) % 16) as u8;
                let high = ((row * 5 + block * 7 + lane) % 16) as u8;
                bytes.push(low | (high << 4));
            }
        }
    }
    bytes
}
fn container() -> Vec<u8> {
    wire::container(
        &[
            ("general.architecture".into(), 8, wire::string("qwen4exp")),
            (
                "general.quantization_version".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ),
        ],
        &[(
            NAME.into(),
            20,
            vec![ROWS as u64, WIDTH as u64],
            packed_rows(),
        )],
    )
}
#[derive(Debug, Default)]
struct MappingWitness {
    maps: AtomicUsize,
    live: Arc<AtomicUsize>,
}
#[derive(Debug)]
struct MappingLifetime(Arc<AtomicUsize>);
impl Drop for MappingLifetime {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ExternalMappingAdmission for MappingWitness {
    fn reserve(
        &self,
        _path: &Path,
        bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn Error + Send + Sync>> {
        assert!(
            bytes < CAP,
            "fixture must remain below its explicit small original-source bound"
        );
        self.maps.fetch_add(1, Ordering::SeqCst);
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MappingLifetime(self.live.clone())))
    }
}
fn graph(source: &AdmittedWeightSource) -> Graph {
    let parsed = source.gguf_index().unwrap();
    let table = &parsed.tensors[NAME];
    assert_eq!(table.storage.dtype, DataType::Uint8);
    assert_eq!(table.packed_format, Some("gguf:iq4_nl"));
    assert_eq!(table.decoded_shape.as_deref(), Some(&[ROWS, WIDTH][..]));
    assert_eq!(table.storage.bytes, ROWS * (WIDTH / 32) * 18);
    let parameter = Parameter::new(TensorBinding {
        name: NAME.into(),
        storage_dtype: table.storage.dtype,
        storage_shape: table.storage.shape.clone(),
        logical_shape: table.decoded_shape.clone().unwrap(),
        packed_format: table.packed_format.map(str::to_owned),
    });
    let module = NGramLookup::new(
        parameter,
        NGramConfig {
            size: 3,
            heads_per_order: 1,
            eos_token: EOS,
            multipliers: MULT.to_vec(),
            head_vocab_sizes: vec![4093, 4093],
            head_offsets: vec![0, 4096],
        },
        DataType::Float32,
    )
    .unwrap();
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 128,
        max_inline_bytes: 4096,
    });
    let ids = g
        .input("ids", DataType::Int64, vec![2usize.into(), 7usize.into()])
        .unwrap();
    let past = g
        .input("past", DataType::Int64, vec![2usize.into(), 2usize.into()])
        .unwrap();
    let output = module
        .forward(
            &mut g.ops(),
            NGramInputs {
                token_ids: ids,
                past_tokens: past,
            },
        )
        .unwrap();
    g.output("embeddings", &output.embeddings).unwrap();
    g.output("indices", &output.indices).unwrap();
    g.output("present", &output.present_tokens).unwrap();
    let graph = g.finish().unwrap();
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "DequantizePacked")
            .count(),
        1
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Gather")
            .count(),
        1
    );
    graph
}
struct Resources {
    books: Arc<LedgerGovernor>,
    _manager: ProcessMemoryManager,
    provider: Arc<CpuExecutionProvider>,
}
fn resources() -> Resources {
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        CAP,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let buffers = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let cpu = CpuMemoryResources::default()
        .with_buffer_memory(buffers)
        .unwrap()
        .with_workspace_pool(pool)
        .unwrap();
    Resources {
        books,
        _manager: manager,
        provider: Arc::new(CpuExecutionProvider::initialized_with_resources(cpu).unwrap()),
    }
}
fn session(
    source: &AdmittedWeightSource,
    resources: &Resources,
    optimization: &str,
    expose_full_table: bool,
) -> std::result::Result<InferenceSession, Box<onnx_runtime_session::SessionError>> {
    let mut graph = graph(source);
    if expose_full_table {
        // A public full-table output must survive provider passes. The session
        // optimization option only controls device-independent passes, not EP
        // fusion, so "none" by itself is not an unfused execution control.
        let decoded = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "DequantizePacked")
            .unwrap()
            .outputs()[0]
            .expect("DequantizePacked has its required decoded output");
        graph
            .value_mut(decoded)
            .set_name(Some("full_decoded_table_control".into()));
        graph.add_output(decoded);
    }
    InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![KeyedWeightFile::gguf_source(source.clone())])
        .execution_provider(resources.provider.clone())
        .option("optimization", optimization)
        .build()
        .map_err(Box::new)
}
fn scalar(source: &AdmittedWeightSource, rows: &[Vec<i64>]) -> (Vec<i64>, Vec<f32>) {
    let index = source.gguf_index().unwrap();
    let tensor = &index.tensors[NAME].storage;
    let packed = &source.bytes()[tensor.offset..tensor.offset + tensor.bytes];
    let mut indices = vec![];
    let mut selected = vec![];
    for row in rows {
        for position in 0..row.len() {
            // Reconstruct the actual segment from raw IDs, independently of graph
            // shift/Where masks. Current EOS still hashes with its preceding IDs.
            let segment_start = row[..position]
                .iter()
                .rposition(|&id| id == EOS)
                .map_or(0, |n| n + 1);
            let mut mixed = (row[position] as u64).wrapping_mul(MULT[0] as u64);
            for order in 1..3 {
                let previous = if position >= segment_start + order {
                    row[position - order]
                } else {
                    EOS
                };
                mixed ^= (previous as u64).wrapping_mul(MULT[order] as u64);
                let index = (mixed as i64).rem_euclid(4093) + if order == 1 { 0 } else { 4096 };
                indices.push(index);
                for feature in 0..WIDTH {
                    let offset = index as usize * (WIDTH / 32) * 18 + (feature / 32) * 18;
                    let scale =
                        half::f16::from_le_bytes(packed[offset..offset + 2].try_into().unwrap())
                            .to_f32();
                    let lane = feature % 32;
                    let byte = packed[offset + 2 + lane % 16];
                    let code = if lane < 16 { byte & 15 } else { byte >> 4 };
                    selected.push(scale * f32::from(CODEBOOK[usize::from(code)]));
                }
            }
        }
    }
    (indices, selected)
}
fn assert_full_decode_capacity(error: &(dyn Error + 'static)) {
    let mut current = Some(error);
    let mut capacity = false;
    while let Some(cause) = current {
        if let Some(MemoryError::TierExhausted {
            requested, limit, ..
        }) = cause.downcast_ref::<MemoryError>()
        {
            assert!(*requested >= (ROWS * WIDTH * 4) as u64, "{error:#}");
            assert_eq!(*limit, CAP);
            capacity = true;
        }
        current = cause.source();
    }
    assert!(
        capacity,
        "unfused control must expose its actual full-table Host capacity refusal, not an unrelated error: {error:#}"
    );
}
#[test]
fn iq4nl_original_ngram_selected_rows_fuse_and_run_under_cap_that_refuses_full_table() {
    assert!((ROWS * WIDTH * 4) as u64 > CAP);
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    let bytes = container();
    assert!(bytes.len() < (CAP as usize));
    std::fs::write(&path, &bytes).unwrap();
    let mut permission = std::fs::metadata(&path).unwrap().permissions();
    permission.set_readonly(true);
    std::fs::set_permissions(&path, permission).unwrap();
    let witness = Arc::new(MappingWitness::default());
    let source = OpenedWeightSource::open_confined(
        root.path(),
        Path::new("original.gguf"),
        "original-iq4nl-ngram.gguf",
    )
    .unwrap()
    .admit_and_map(witness.clone(), || Ok(()))
    .unwrap();
    let parsed = gguf_index(source.bytes(), source.source().length()).unwrap();
    assert_eq!(parsed.tensors[NAME].packed_format, Some("gguf:iq4_nl"));
    drop(parsed);
    let rows = vec![
        vec![5, 7, 1i64 << 30, EOS, 9, 11, 13],
        vec![EOS, 17, 19, 23, EOS, 29, 31],
    ];
    assert!(
        rows.iter()
            .flatten()
            .any(|&n| i128::from(n) * i128::from(MULT[0]) > i128::from(i64::MAX))
    );
    let expected = scalar(&source, &rows);
    let ids =
        Tensor::from_i64(&[2, 7], &rows.iter().flatten().copied().collect::<Vec<_>>()).unwrap();
    let past = Tensor::from_i64(&[2, 2], &[EOS; 4]).unwrap();
    let inputs = [("ids", &ids), ("past", &past)];
    // Same original table and managed numeric/workspace authority. The negative
    // control additionally exposes the decoded full table, making its actual
    // 4MiB expansion observable and preventing legal selected-row EP fusion.
    // No dummy reservation or second per-value credit.
    let unfused_resources = resources();
    let refusal: Box<dyn Error> = match session(&source, &unfused_resources, "none", true) {
        Err(error) => error,
        Ok(mut session) => {
            for (op, expected) in [
                ("DequantizePacked", 1),
                ("Gather", 1),
                ("DequantizePackedGather", 0),
            ] {
                assert_eq!(
                    session
                        .graph()
                        .nodes()
                        .values()
                        .filter(|node| node.op_type == op)
                        .count(),
                    expected,
                    "full-table control must retain its actual unfused operator path"
                );
            }
            match session.run(&inputs) {
                Ok(_) => panic!("full4MiB decode escaped1MiB numeric guard"),
                Err(error) => Box::new(error),
            }
        }
    };
    assert_full_decode_capacity(refusal.as_ref());
    drop(refusal);
    drop(unfused_resources);
    let resources = resources();
    let mut optimized = session(&source, &resources, "all", false).unwrap();
    assert_eq!(
        optimized
            .graph()
            .nodes()
            .values()
            .filter(|n| n.op_type == "DequantizePackedGather")
            .count(),
        1
    );
    assert_eq!(
        optimized
            .graph()
            .nodes()
            .values()
            .filter(|n| n.op_type == "DequantizePacked")
            .count(),
        0
    );
    let escaped = optimized
        .initializer_store()
        .named_initializer(NAME)
        .unwrap();
    assert!(
        optimized
            .initializer_store()
            .external_mmap_provenance(escaped.weight())
            .is_some()
    );
    for _ in 0..2 {
        let output = optimized.run(&inputs).unwrap();
        assert_eq!(output.len(), 3);
        assert_eq!(output[0].shape, [2, 7, 2 * WIDTH]);
        assert_eq!(output[1].shape, [2, 7, 2]);
        assert_eq!(output[2].shape, [2, 2]);
        assert_eq!(output[0].to_vec_f32(), expected.1);
        assert_eq!(output[1].to_vec_i64(), expected.0);
        assert_eq!(output[2].to_vec_i64(), [11, 13, 29, 31]);
        assert!(resources.books.used(Tier::Host) <= CAP);
    }
    assert_eq!(witness.maps.load(Ordering::SeqCst), 1);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    drop(source);
    drop(optimized);
    drop(resources);
    assert_eq!(
        witness.live.load(Ordering::SeqCst),
        1,
        "escaped original initializer retains its real admitted mapping"
    );
    assert_eq!(escaped.bytes().unwrap().len(), ROWS * (WIDTH / 32) * 18);
    drop(escaped);
    assert_eq!(witness.live.load(Ordering::SeqCst), 0);
}
