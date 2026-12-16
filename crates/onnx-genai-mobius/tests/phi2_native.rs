//! Phi-2 parallel single-norm, fused/separate projection and partial-RoPE Native execution.
//! The authored/exported source is also consumed unchanged by the Python oracle driver.
// HeaderInspection graphs below are used only for explicit counterfactual IR
// controls. Canonical positive Native graphs use the original admitted group.

use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
    #[derive(Clone, Copy, Debug)]
    pub enum Layout {
        Separate,
        Fused,
        FusedSeparateBias,
    }
    impl Layout {
        pub fn label(self) -> &'static str {
            match self {
                Self::Separate => "separate",
                Self::Fused => "fused",
                Self::FusedSeparateBias => "fused-separate-bias",
            }
        }
    }
    impl Fixture {
        fn remove_wire(&mut self, name: &str) {
            self.wire.retain(|tensor| tensor.0 != name);
        }
        fn replace(&mut self, name: String, shape: &[usize], norm: bool) {
            self.weights.remove(&name);
            self.remove_wire(&name);
            self.add(name, shape, norm);
        }
        pub fn phi2() -> Self {
            Self::phi2_with_ffn(64)
        }
        pub fn phi2_with_ffn(feed_forward: usize) -> Self {
            let mut fixture = Self::new(16, vec![8, 8]);
            fixture.layer_norm = true;
            fixture.plain_mlp = true;
            fixture.gelu_tanh = true;
            fixture.rotary_split_half = true;
            fixture.rotary_width = Some(4);
            fixture.kv_heads = 2;
            fixture.feed_forward_width = Some(feed_forward);
            fixture.residual_layout = ResidualLayout::ParallelSharedNorm;
            for layer in 0..2 {
                for name in [
                    format!("blk.{layer}.ffn_gate.weight"),
                    format!("blk.{layer}.ffn_norm.weight"),
                ] {
                    fixture.weights.remove(&name);
                    fixture.remove_wire(&name);
                }
                for kind in ["attn_k", "attn_v"] {
                    fixture.replace(format!("blk.{layer}.{kind}.weight"), &[16, 16], false);
                }
                fixture.replace(
                    format!("blk.{layer}.ffn_up.weight"),
                    &[feed_forward, 16],
                    false,
                );
                fixture.replace(
                    format!("blk.{layer}.ffn_down.weight"),
                    &[16, feed_forward],
                    false,
                );
                fixture.add(format!("blk.{layer}.attn_norm.bias"), &[16], false);
                for (kind, rows) in [
                    ("attn_q", 16),
                    ("attn_k", 16),
                    ("attn_v", 16),
                    ("attn_output", 16),
                    ("ffn_up", feed_forward),
                    ("ffn_down", 16),
                ] {
                    fixture.add(format!("blk.{layer}.{kind}.bias"), &[rows], false);
                }
            }
            fixture.add("output_norm.bias".into(), &[16], false);
            fixture.add("output.bias".into(), &[fixture.vocab], false);
            fixture
        }
        pub fn gguf_bytes(&self, layout: Layout) -> Vec<u8> {
            let mut tensors = self.wire.clone();
            if !matches!(layout, Layout::Separate) {
                for layer in 0..2 {
                    let source =
                        |kind: &str, suffix: &str| format!("blk.{layer}.attn_{kind}.{suffix}");
                    let weights = ["q", "k", "v"]
                        .into_iter()
                        .flat_map(|kind| self.weights[&source(kind, "weight")].iter().copied())
                        .collect::<Vec<_>>();
                    tensors.retain(|tensor| {
                        !["q", "k", "v"]
                            .iter()
                            .any(|kind| tensor.0 == source(kind, "weight"))
                    });
                    tensors.push((
                        format!("blk.{layer}.attn_qkv.weight"),
                        0,
                        vec![48, 16],
                        weights.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    ));
                    if matches!(layout, Layout::Fused) {
                        let bias = ["q", "k", "v"]
                            .into_iter()
                            .flat_map(|kind| self.weights[&source(kind, "bias")].iter().copied())
                            .collect::<Vec<_>>();
                        tensors.retain(|tensor| {
                            !["q", "k", "v"]
                                .iter()
                                .any(|kind| tensor.0 == source(kind, "bias"))
                        });
                        tensors.push((
                            format!("blk.{layer}.attn_qkv.bias"),
                            0,
                            vec![48],
                            bias.iter().flat_map(|x| x.to_le_bytes()).collect(),
                        ));
                    }
                }
            }
            let mut facts = vec![("general.architecture".into(), 8, wire::string("phi2"))];
            for (name, value) in [
                ("vocab_size", self.vocab),
                ("block_count", 2),
                ("embedding_length", 16),
                ("feed_forward_length", self.feed_forward_width.unwrap()),
                ("context_length", 64),
                ("attention.head_count", 2),
                ("attention.head_count_kv", 2),
                ("rope.dimension_count", self.rotary_width.unwrap_or(8)),
            ] {
                facts.push((
                    format!("phi2.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push((
                "phi2.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
            facts.push((
                "phi2.attention.layer_norm_epsilon".into(),
                6,
                0.00001f32.to_le_bytes().to_vec(),
            ));
            wire::container(&facts, &tensors)
        }
    }
}
use oracle::{Fixture, Layout};

#[derive(Debug, Default)]
struct MappingPolicy {
    reserves: AtomicUsize,
    live: Arc<AtomicUsize>,
}
#[derive(Debug)]
struct MappingLease(Arc<AtomicUsize>);
impl Drop for MappingLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ExternalMappingAdmission for MappingPolicy {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        self.reserves.fetch_add(1, Ordering::SeqCst);
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MappingLease(self.live.clone())))
    }
}
fn values(tensor: &Tensor) -> Vec<f32> {
    match tensor.dtype {
        DataType::Float32 => tensor.to_vec_f32(),
        DataType::Float16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        DataType::BFloat16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        dtype => panic!("unexpected numeric output dtype {dtype:?}"),
    }
}
fn near(actual: &[f32], expected: &[f32], dtype: DataType, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        // Float32 accumulation can straddle a half-precision rounding boundary
        // (1 ULP of f16 at 0.36 is 2^-12 ~= 2.44e-4 > 1.5e-4 * 1.36).
        let adjacent_half = match dtype {
            DataType::Float16 => {
                half::f16::from_f32(a)
                    .to_bits()
                    .abs_diff(half::f16::from_f32(e).to_bits())
                    == 1
            }
            DataType::BFloat16 => {
                half::bf16::from_f32(a)
                    .to_bits()
                    .abs_diff(half::bf16::from_f32(e).to_bits())
                    == 1
            }
            _ => false,
        };
        assert!(
            a.is_finite()
                && e.is_finite()
                && ((a - e).abs() <= 0.00015 * (1. + e.abs()) || adjacent_half),
            "{label}[{i}] {dtype:?} Native={a} scalar={e}"
        );
    }
}
fn execute(
    session: &mut InferenceSession,
    ids: &[i64],
    offset: usize,
    cache: &BTreeMap<String, Tensor>,
    fixture: &Fixture,
    dtype: DataType,
) -> BTreeMap<String, Tensor> {
    let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
    let positions = Tensor::from_i64(
        &[1, ids.len()],
        &(offset..offset + ids.len())
            .map(|v| v as i64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut cold = BTreeMap::new();
    if offset == 0 {
        for (i, &d) in fixture.head_dims.iter().enumerate() {
            for kind in ["key", "value"] {
                cold.insert(
                    format!("past_key_values.{i}.{kind}"),
                    Tensor::zeros(dtype, vec![1, fixture.kv_heads, 0, d]).unwrap(),
                );
            }
        }
    }
    let mut inputs = vec![("input_ids", &tokens), ("position_ids", &positions)];
    for (name, tensor) in &cold {
        inputs.push((name.as_str(), tensor));
    }
    let renamed = cache
        .keys()
        .map(|name| name.replacen("present.", "past_key_values.", 1))
        .collect::<Vec<_>>();
    for ((_, tensor), name) in cache.iter().zip(&renamed) {
        inputs.push((name.as_str(), tensor));
    }
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    names
        .into_iter()
        .zip(session.run(&inputs).unwrap())
        .collect()
}
fn assert_outputs(
    outputs: &BTreeMap<String, Tensor>,
    expected: &BTreeMap<String, Vec<f32>>,
    current_tokens: usize,
    total_tokens: usize,
    fixture: &Fixture,
    dtype: DataType,
) {
    assert_eq!(outputs.len(), expected.len());
    for (name, reference) in expected {
        let tensor = &outputs[name];
        let data = values(tensor);
        if name.starts_with("present.") {
            let layer = name.split('.').nth(1).unwrap().parse::<usize>().unwrap();
            assert_eq!(
                tensor.shape,
                vec![1, fixture.kv_heads, total_tokens, fixture.head_dims[layer]]
            );
            assert_eq!(tensor.dtype, dtype);
            near(&data, reference, dtype, name);
        } else {
            assert_eq!(tensor.dtype, DataType::Float32);
            let width = if name == "logits" {
                fixture.weights["output.weight"].len() / fixture.hidden
            } else {
                fixture.hidden
            };
            assert_eq!(tensor.shape, vec![1, current_tokens, width]);
            near(
                &data,
                &reference[reference.len() - current_tokens * width..],
                DataType::Float32,
                name,
            );
        }
    }
}
fn options(dtype: DataType) -> BuildOptions {
    BuildOptions {
        sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
        cache_dtype: dtype,
        context_limit: None,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 3000,
        max_inline_bytes: 65536,
    }
}
fn assert_fixture(layout: Layout, dtype: DataType, export: bool) {
    assert_fixture_with_ffn(layout, dtype, export, 64);
}
fn assert_fixture_with_ffn(layout: Layout, dtype: DataType, export: bool, feed_forward: usize) {
    let fixture = Fixture::phi2_with_ffn(feed_forward);
    let bytes = fixture.gguf_bytes(layout);
    if export && let Some(directory) = std::env::var_os("NXRT_PHI2_ORACLE_DIR") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join(format!("phi2-{}.gguf", layout.label())),
            &bytes,
        )
        .unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("original.gguf"), &bytes).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    // Counterfactual metadata stays in a raw parsed index; admitted source proof is immutable.
    let mut index =
        onnx_runtime_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let model = gguf::build(&admitted_group, options(dtype)).unwrap();
    let original_rotary = index
        .metadata
        .insert(
            "phi2.rope.dimension_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32(8),
        )
        .unwrap();
    // Counterfactual interpretation of the same original weights: rotate every
    // head channel instead of the actual declared four-channel prefix.
    let wrong_full_graph = gguf::inspect_headers(&index, options(dtype), None)
        .unwrap()
        .graph()
        .clone();
    index
        .metadata
        .insert("phi2.rope.dimension_count", original_rotary);
    let full_graph = gguf::build(&admitted_group, options(dtype)).unwrap().graph;
    let make_session = |graph| {
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let mut session = make_session(model.graph);
    assert_eq!(policy.reserves.load(Ordering::SeqCst), 1);
    for name in index.tensors.keys() {
        let weight = session.initializer_store().named_initializer(name).unwrap();
        assert_eq!(
            session
                .initializer_store()
                .external_mmap_provenance(weight.weight())
                .unwrap()
                .0,
            source.mapping().identity()
        );
    }
    let mut history = vec![];
    let mut exported = Vec::new();
    let mut cache = BTreeMap::new();
    for chunk in [&[1i64, 3][..], &[2i64][..], &[5i64][..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&v| v as usize));
        let outputs = execute(&mut session, chunk, offset, &cache, &fixture, dtype);
        // Carried-over KV prefixes must match their input cache byte-for-byte
        // rather than relying on the oracle's 1-ULP rounding-boundary slack.
        for (name, past_tensor) in &cache {
            let present_tensor = &outputs[name];
            let heads = past_tensor.shape[1];
            let past_tokens = past_tensor.shape[2];
            let total_tokens = present_tensor.shape[2];
            let head_dim = past_tensor.shape[3];
            let elem_bytes = dtype.byte_size();
            let past_head_bytes = past_tokens * head_dim * elem_bytes;
            let present_head_bytes = total_tokens * head_dim * elem_bytes;
            let past_bytes = past_tensor.as_bytes();
            let present_bytes = present_tensor.as_bytes();
            for h in 0..heads {
                assert_eq!(
                    &present_bytes
                        [h * present_head_bytes..h * present_head_bytes + past_head_bytes],
                    &past_bytes[h * past_head_bytes..(h + 1) * past_head_bytes],
                    "{name} head {h} carried-over KV prefix bytes mutated"
                );
            }
        }
        assert_outputs(
            &outputs,
            &fixture.reference(&history, 1., dtype.to_onnx()),
            chunk.len(),
            history.len(),
            &fixture,
            dtype,
        );
        if export {
            assert_eq!(
                dtype,
                DataType::Float32,
                "cross-language observations only admit the F32 cohort"
            );
            exported.push(outputs.iter().map(|(name,value)|(name.clone(),serde_json::json!({"shape":value.shape,"dtype":value.dtype.to_onnx(),"values":values(value)}))).collect::<BTreeMap<_,_>>());
        }
        cache = outputs
            .into_iter()
            .filter(|(name, _)| name.starts_with("present."))
            .collect();
    }
    let ids = [1i64, 3, 2, 5];
    let expected = fixture.reference(&ids.map(|x| x as usize), 1., dtype.to_onnx());
    let mut full = make_session(full_graph);
    let outputs = execute(&mut full, &ids, 0, &BTreeMap::new(), &fixture, dtype);
    assert_outputs(&outputs, &expected, ids.len(), ids.len(), &fixture, dtype);
    let mut wrong = make_session(wrong_full_graph);
    let outputs_wrong = execute(&mut wrong, &ids, 0, &BTreeMap::new(), &fixture, dtype);
    let mut wrong_fixture = Fixture::phi2_with_ffn(feed_forward);
    wrong_fixture.rotary_width = None;
    assert_outputs(
        &outputs_wrong,
        &wrong_fixture.reference(&ids.map(|x| x as usize), 1., dtype.to_onnx()),
        ids.len(),
        ids.len(),
        &wrong_fixture,
        dtype,
    );
    for name in ["logits", "present.0.key"] {
        assert!(
            values(&outputs_wrong[name])
                .iter()
                .zip(&expected[name])
                .any(|(&a, &e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "{layout:?} {name}: full rotation must fail actual partial-RoPE semantics"
        );
    }
    let mut sequential = Fixture::phi2_with_ffn(feed_forward);
    sequential.residual_layout = oracle::ResidualLayout::SequentialSharedNorm;
    let sequential = sequential.reference(&ids.map(|x| x as usize), 1., dtype.to_onnx());
    assert!(
        values(&outputs["logits"])
            .iter()
            .zip(&sequential["logits"])
            .any(|(&a, &e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
        "post-attention sequential normalization is a wrong Phi-2 residual control"
    );
    if export && let Some(directory) = std::env::var_os("NXRT_PHI2_ORACLE_DIR") {
        let directory = std::path::PathBuf::from(directory);
        let whole = outputs.iter().map(|(name,value)|(name.clone(),serde_json::json!({"shape":value.shape,"dtype":value.dtype.to_onnx(),"values":values(value)}))).collect::<BTreeMap<_,_>>();
        std::fs::write(directory.join(format!("phi2-{}-native.json",layout.label())),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|byte|format!("{byte:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"chunks":[[1,3],[2],[5]],"steps":exported,"whole":whole})).unwrap()).unwrap();
    }
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "only original source GGUF, no ONNX/metadata artifacts"
    );
    drop(index);
    drop(session);
    drop(full);
    drop(wrong);
    drop(admitted_group);
    drop(source);
    assert_eq!(policy.live.load(Ordering::SeqCst), 0);
}
#[test]
fn phi2_native_separate_fused_and_fused_separate_bias_preserve_all_scalar_outputs() {
    for layout in [Layout::Separate, Layout::Fused, Layout::FusedSeparateBias] {
        assert_fixture(layout, DataType::Float32, true);
    }
}
#[test]
fn phi2_native_partial_rope_parallel_mha_preserve_half_kv_roundtrip() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        assert_fixture(Layout::Fused, dtype, false);
    }
}
#[test]
fn phi2_missing_bias_partial_geometry_and_duplicate_layout_refuse_then_retry() {
    let fixture = Fixture::phi2();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("original.gguf"),
        fixture.gguf_bytes(Layout::Separate),
    )
    .unwrap();
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(Arc::new(MappingPolicy::default()), || Ok(()))
        .unwrap();
    // Counterfactual metadata stays in a raw parsed index; admitted source proof is immutable.
    let mut index =
        onnx_runtime_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let original = index
        .metadata
        .insert(
            "phi2.rope.dimension_count",
            onnx_runtime_loader::GgufMetadataValue::Uint32(3),
        )
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_err());
    index.metadata.insert("phi2.rope.dimension_count", original);
    let bias = index.tensors.remove("output.bias").unwrap();
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_err());
    index.tensors.insert("output.bias".into(), bias);
    // Rename a real stored weight role to introduce an ambiguous fused layout;
    // no fake tensor descriptor, payload or default parameter is invented.
    let tensor = index.tensors.remove("blk.0.ffn_up.weight").unwrap();
    index.tensors.insert("blk.0.attn_qkv.weight".into(), tensor);
    assert!(
        gguf::inspect_headers(&index, options(DataType::Float32), None)
            .err()
            .unwrap()
            .to_string()
            .contains("coexist")
    );
    let tensor = index.tensors.remove("blk.0.attn_qkv.weight").unwrap();
    index.tensors.insert("blk.0.ffn_up.weight".into(), tensor);
    index.metadata.insert(
        "phi2.unimplemented_fact",
        onnx_runtime_loader::GgufMetadataValue::Bool(true),
    );
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_err());
    index.metadata.remove("phi2.unimplemented_fact");
    assert!(gguf::inspect_headers(&index, options(DataType::Float32), None).is_ok());
}

#[test]
fn phi2_declared_nonfourfold_ffn_executes_original_geometry() {
    assert_fixture_with_ffn(Layout::Fused, DataType::Float32, false, 40);
}
