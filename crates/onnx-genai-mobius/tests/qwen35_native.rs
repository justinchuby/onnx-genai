//! Original-source mixed-state Qwen3.5 dense/MoE versus independent scalar.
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

mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/qwen35_fixture.rs"
    ));
}
use fixture::{Fixture, SCHEDULE};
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

fn near(a: &[f32], e: &[f32], name: &str) {
    assert_eq!(a.len(), e.len(), "{name}");
    for (i, (&a, &e)) in a.iter().zip(e).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "{name}[{i}] actual{a} scalar{e}"
        );
    }
}
fn options(embeds: bool) -> BuildOptions {
    BuildOptions {
        sequence_source: if embeds {
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds
        } else {
            onnx_genai_metadata::SequenceInputKind::TokenIds
        },
        context_limit: std::num::NonZeroUsize::new(6),
        cache_dtype: DataType::Float32,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 10000,
        max_inline_bytes: 65536,
    }
}
fn check(moe: bool, merged: bool, fused_experts: bool) {
    check_kernel(moe, merged, fused_experts, 3)
}
fn check_kernel(moe: bool, merged: bool, fused_experts: bool, kernel: usize) {
    let f = Fixture::with_kernel(moe, merged, fused_experts, kernel);
    let bytes = f.bytes();
    let tokenized = f.bytes_with_tokenizer();
    let plain_index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let wrapped_index =
        onnx_runtime_loader::gguf_index(&tokenized, tokenized.len() as u64).unwrap();
    assert_eq!(plain_index.tensors.len(), wrapped_index.tensors.len());
    for (name, original) in &plain_index.tensors {
        let wrapped = &wrapped_index.tensors[name];
        assert_eq!(original.storage.shape, wrapped.storage.shape);
        assert_eq!(original.storage.dtype, wrapped.storage.dtype);
        assert_eq!(original.storage.bytes, wrapped.storage.bytes);
        assert_eq!(
            &bytes[original.storage.offset..original.storage.offset + original.storage.bytes],
            &tokenized[wrapped.storage.offset..wrapped.storage.offset + wrapped.storage.bytes]
        );
    }
    assert_eq!(
        f.bytes(),
        bytes,
        "explicit tokenizer wrapper cannot mutate original producer bytes"
    );
    if let Some(path) = std::env::var_os("NXRT_QWEN35_ORACLE_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join(format!(
                "{}-{}-{}-k{}.gguf",
                if moe { "qwen35moe" } else { "qwen35" },
                if merged { "merged" } else { "separate" },
                if fused_experts {
                    "fused-experts"
                } else {
                    "separate-experts"
                },
                kernel
            )),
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
    let mut index =
        onnx_runtime_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let wrong_bytes = f.bytes_with_heads(Some(&[2, 0, 2, 2, 2]));
    let wrong_index =
        onnx_runtime_loader::gguf_index(&wrong_bytes, wrong_bytes.len() as u64).unwrap();
    assert!(
        gguf::inspect_headers(&wrong_index, options(false), None)
            .err()
            .unwrap()
            .to_string()
            .contains("including unused declared GDN slots")
    );
    assert_eq!(
        gguf::resolve(&admitted_group, options(false), None)
            .unwrap()
            .source_context(),
        19
    );
    let make = |embeds| {
        let built = gguf::build(&admitted_group, options(embeds)).unwrap();
        assert_eq!(built.max_sequence_length, 6);
        assert_eq!(built.decoder.state_groups.len(), 5);
        for g in &built.decoder.state_groups {
            assert_eq!(g.capabilities.cascade.len(), 4);
            if g.kind == onnx_genai_metadata::StateKind::FullAttention {
                assert!(g.ports.iter().all(|p| p.maximum_extent == Some(6)));
            }
        }
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let ids = [1, 3, 2, 5, 4, 2];
    let positions = [0, 2, 4, 6, 8, 10];
    let mut suites = vec![];
    for (chunks, embeds) in [
        (vec![6], false),
        (vec![5, 1], false),
        (vec![2, 1, 2, 1], false),
        (vec![1, 1, 1, 1, 1, 1], false),
        (vec![2, 1, 2, 1], true),
    ] {
        let mut session = make(embeds);
        if !embeds {
            for name in index.tensors.keys() {
                let weight = session.initializer_store().named_initializer(name).unwrap();
                assert_eq!(
                    session
                        .initializer_store()
                        .external_mmap_provenance(weight.weight())
                        .unwrap()
                        .0,
                    source.mapping().identity(),
                    "source {name} must retain original admitted mapping"
                );
            }
        }
        let mut carry = BTreeMap::<String, Tensor>::new();
        for (i, &delta) in SCHEDULE.iter().enumerate() {
            if delta {
                carry.insert(
                    format!("past_state.{i}.gdn_conv"),
                    Tensor::zeros(DataType::Float32, vec![1, 40, kernel - 1]).unwrap(),
                );
                carry.insert(
                    format!("past_state.{i}.gdn_recurrent"),
                    Tensor::zeros(DataType::Float32, vec![1, 6, 4, 4]).unwrap(),
                );
            } else {
                for kind in ["key", "value"] {
                    carry.insert(
                        format!("past_key_values.{i}.{kind}"),
                        Tensor::zeros(DataType::Float32, vec![1, 1, 0, 4]).unwrap(),
                    );
                }
            }
        }
        let mut end = 0;
        let mut observations = vec![];
        for &n in &chunks {
            let start = end;
            end += n;
            let tokens = Tensor::from_i64(&[1, n], &ids[start..end]).unwrap();
            let pos = Tensor::from_i64(&[1, n], &positions[start..end]).unwrap();
            let raw = ids[start..end]
                .iter()
                .flat_map(|&id| {
                    f.weights["token_embd.weight"][id as usize * 16..id as usize * 16 + 16].to_vec()
                })
                .collect::<Vec<_>>();
            let raw = Tensor::from_f32(&[1, n, 16], &raw).unwrap();
            let mut inputs = vec![
                (
                    if embeds { "inputs_embeds" } else { "input_ids" },
                    if embeds { &raw } else { &tokens },
                ),
                ("position_ids", &pos),
            ];
            for (name, tensor) in &carry {
                inputs.push((name.as_str(), tensor));
            }
            let names = session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .collect::<Vec<_>>();
            let actual = names
                .into_iter()
                .zip(session.run(&inputs).unwrap())
                .collect::<BTreeMap<_, _>>();
            let expected = f.expected(&ids[..end], &positions[..end], false);
            assert_eq!(actual.len(), expected.len());
            for (name, tensor) in &actual {
                assert_eq!(
                    tensor.dtype,
                    DataType::Float32,
                    "{name} declared F32 output/state policy"
                );
                let e = &expected[name];
                let e = if name == "logits" {
                    &e[start * 7..]
                } else if name == "last_hidden_state" {
                    &e[start * 16..]
                } else {
                    e.as_slice()
                };
                near(&tensor.to_vec_f32(), e, name);
            }
            observations.push(actual.iter().map(|(name,tensor)|(name.clone(),serde_json::json!({"dtype":tensor.dtype.to_onnx(),"shape":tensor.shape,"values":tensor.to_vec_f32()}))).collect::<BTreeMap<_,_>>());
            carry = actual
                .into_iter()
                .filter(|(name, _)| name.starts_with("present"))
                .map(|(name, tensor)| {
                    (
                        if name.starts_with("present_state.") {
                            name.replacen("present_state.", "past_state.", 1)
                        } else {
                            name.replacen("present.", "past_key_values.", 1)
                        },
                        tensor,
                    )
                })
                .collect();
        }
        suites
            .push(serde_json::json!({"chunks":chunks,"inputs_embeds":embeds,"steps":observations}));
    }
    if let Some(path) = std::env::var_os("NXRT_QWEN35_ORACLE_DIR") {
        let label = format!(
            "{}-{}-{}-k{}",
            if moe { "qwen35moe" } else { "qwen35" },
            if merged { "merged" } else { "separate" },
            if fused_experts {
                "fused-experts"
            } else {
                "separate-experts"
            },
            kernel
        );
        let path = std::path::PathBuf::from(path);
        std::fs::write(path.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|b|format!("{b:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"suites":suites})).unwrap()).unwrap();
    }
    let expected = f.expected(&ids, &positions, false);
    let wrong = f.expected(&ids, &positions, true);
    assert!(
        expected["logits"]
            .iter()
            .zip(&wrong["logits"])
            .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
        "nonzero original fixture must detect sigmoid versus declared SiLU GDN gate"
    );
    let norm = index
        .tensors
        .remove("blk.1.post_attention_norm.weight")
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index
        .tensors
        .insert("blk.1.post_attention_norm.weight".into(), norm);
    let field = if moe {
        "qwen35moe.attention.layer_norm_rms_epsilon"
    } else {
        "qwen35.attention.layer_norm_rms_epsilon"
    };
    let old = index
        .metadata
        .insert(
            field,
            onnx_runtime_loader::GgufMetadataValue::Float32(0.003),
        )
        .unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap()
            .to_string()
            .contains("L2 epsilon")
    );
    index.metadata.insert(field, old);
    if moe {
        use onnx_runtime_loader::GgufMetadataValue as M;
        let ordinary = index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::String("24"))
            .unwrap();
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "ordinary FFN fallback declaration must be typed even when explicit expert width wins"
        );
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::Uint32(24));
        let expert = index
            .metadata
            .remove("qwen35moe.expert_feed_forward_length")
            .unwrap();
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_ok(),
            "primary fallback24/selected2 matches original expert width12"
        );
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::Uint32(26));
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "fallback13 differs from original bank width12"
        );
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::Uint32(24));
        let shared = index
            .metadata
            .remove("qwen35moe.expert_shared_feed_forward_length")
            .unwrap();
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "shared fallback24 differs from original shared width10"
        );
        index
            .metadata
            .insert("qwen35moe.expert_shared_feed_forward_length", shared);
        index
            .metadata
            .insert("qwen35moe.expert_feed_forward_length", expert);
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", ordinary);
    }
    let mut half = options(false);
    half.cache_dtype = DataType::Float16;
    assert!(gguf::inspect_headers(&index, half, None).is_err());
    assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    assert_eq!(
        policy.reserves.load(Ordering::SeqCst),
        1,
        "one admitted original source shared by every session"
    );
}
#[test]
fn qwen35_nonperiodic_dense_merged_and_separate_original_sources() {
    check(false, true, false);
    check(false, false, false);
}
#[test]
fn qwen35moe_nonperiodic_original_fused_and_separate_banks() {
    check(true, true, true);
    check(true, false, false);
}

#[test]
fn qwen35_kernel_one_preserves_real_empty_convolution_history() {
    check_kernel(false, true, false, 1);
}
