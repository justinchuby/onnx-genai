// Original contiguous-QKV NeoX GGUF, dual/sequential norms and actual Native arrays.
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
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gptneox_fixture.rs"
    ));
}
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
fn options(dtype: DataType, embeds: bool) -> BuildOptions {
    BuildOptions {
        sequence_source: if embeds {
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds
        } else {
            onnx_genai_metadata::SequenceInputKind::TokenIds
        },
        context_limit: std::num::NonZeroUsize::new(4),
        cache_dtype: dtype,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 10000,
        max_inline_bytes: 65536,
    }
}
fn values(t: &Tensor) -> Vec<f32> {
    match t.dtype {
        DataType::Float32 => t.to_vec_f32(),
        DataType::Float16 => t
            .as_bytes()
            .chunks_exact(2)
            .map(|v| half::f16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
            .collect(),
        other => panic!("unexpected physical output dtype {other:?}"),
    }
}
fn near(a: &[f32], b: &[f32], name: &str) {
    assert_eq!(a.len(), b.len(), "{name}");
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 0.00015 * (1. + b.abs()),
            "{name}[{i}] actual{a} scalar{b}"
        )
    }
}
fn check(parallel: bool, kv: usize, rotary: Option<usize>, dtype: DataType) {
    let f = oracle::Fixture::gptneox(parallel, kv, rotary, 23);
    let bytes = f.gptneox_bytes();
    let label = format!(
        "{}-kv{kv}-r{}-cache{}",
        if parallel { "parallel" } else { "sequential" },
        rotary.map_or_else(|| "default".into(), |v| v.to_string()),
        dtype.to_onnx()
    );
    if let Some(path) = std::env::var_os("NXRT_GPTNEOX_ORACLE_DIR") {
        let p = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join(format!("gptneox-{label}.gguf")), &bytes).unwrap();
    }
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("original.gguf");
    std::fs::write(&file, &bytes).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source = OpenedWeightSource::open_confined(root.path(), "original.gguf", "original.gguf")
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
    assert_eq!(
        gguf::resolve(&admitted_group, options(dtype, false), None)
            .unwrap()
            .source_context(),
        19
    );
    let make = |embeds| {
        let model = gguf::build(&admitted_group, options(dtype, embeds)).unwrap();
        assert_eq!(model.max_sequence_length, 4);
        assert_eq!(model.graph.opset_imports().get(""), Some(&29));
        let expected_inputs: Vec<String> = (0..2)
            .flat_map(|layer| {
                [
                    format!("past_key_values.{layer}.key"),
                    format!("past_key_values.{layer}.value"),
                ]
            })
            .collect();
        let expected_outputs: Vec<String> = (0..2)
            .flat_map(|layer| {
                [
                    format!("present.{layer}.key"),
                    format!("present.{layer}.value"),
                ]
            })
            .collect();
        assert_eq!(model.decoder.kv_inputs.as_ref(), Some(&expected_inputs));
        assert_eq!(model.decoder.kv_outputs.as_ref(), Some(&expected_outputs));
        assert_eq!(
            model
                .source_bindings
                .iter()
                .filter(|b| b.name == "blk.0.attn_qkv.weight")
                .count(),
            1
        );
        assert!(
            !model
                .source_bindings
                .iter()
                .any(|b| b.name == "blk.0.attn_q.weight"),
            "no second source Q/K/V row unpack/repacking"
        );
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                model.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let ids = [1usize, 3, 2, 4];
    let positions = [0i64, 3, 7, 9];
    let mut suites = Vec::new();
    for (chunks, embeds) in [
        (vec![4], false),
        (vec![3, 1], false),
        (vec![1, 2, 1], false),
        (vec![1, 1, 1, 1], false),
        (vec![2, 1, 1], true),
    ] {
        let mut session = make(embeds);
        if !embeds {
            for tensor in &index.tensors {
                let name = tensor.0;
                let init = session
                    .initializer_store()
                    .named_initializer(name)
                    .unwrap_or_else(|| panic!("original source {name} not retained"));
                assert_eq!(
                    session
                        .initializer_store()
                        .external_mmap_provenance(init.weight())
                        .unwrap()
                        .0,
                    source.mapping().identity()
                );
            }
        }
        let mut carry = BTreeMap::new();
        for layer in 0..2 {
            for kind in ["key", "value"] {
                carry.insert(
                    format!("past_key_values.{layer}.{kind}"),
                    Tensor::zeros(dtype, vec![1, kv, 0, 8]).unwrap(),
                );
            }
        }
        let mut end = 0;
        let mut steps = Vec::new();
        for &n in &chunks {
            let start = end;
            end += n;
            let tokens = Tensor::from_i64(
                &[1, n],
                &ids[start..end]
                    .iter()
                    .map(|&id| id as i64)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let pos = Tensor::from_i64(&[1, n], &positions[start..end]).unwrap();
            let raw = ids[start..end]
                .iter()
                .flat_map(|&id| {
                    f.weights["token_embd.weight"][id * 16..(id + 1) * 16]
                        .iter()
                        .copied()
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
            for (name, t) in &carry {
                inputs.push((name.as_str(), t));
            }
            let names = session
                .outputs()
                .iter()
                .map(|v| v.name.clone())
                .collect::<Vec<_>>();
            let actual = names
                .into_iter()
                .zip(session.run(&inputs).unwrap())
                .collect::<BTreeMap<_, _>>();
            let expected =
                f.reference_positions(&ids[..end], &positions[..end], 1., dtype.to_onnx());
            assert_eq!(actual.len(), expected.len());
            for (name, t) in &actual {
                let (expected_shape, expected_dtype, expected_values) =
                    if name.starts_with("present.") {
                        (vec![1, kv, end, 8], dtype, expected[name].as_slice())
                    } else {
                        let width = if name == "logits" { 7 } else { 16 };
                        (
                            vec![1, n, width],
                            DataType::Float32,
                            &expected[name][start * width..end * width],
                        )
                    };
                assert_eq!(t.shape, expected_shape, "{name}");
                assert_eq!(t.dtype, expected_dtype, "{name}");
                near(&values(t), expected_values, name);
            }
            steps.push(actual.iter().map(|(name,t)|(name.clone(),serde_json::json!({"shape":t.shape,"dtype":t.dtype.to_onnx(),"values":values(t)}))).collect::<BTreeMap<_,_>>());
            carry = actual
                .into_iter()
                .filter(|(name, _)| name.starts_with("present."))
                .map(|(name, t)| (name.replacen("present.", "past_key_values.", 1), t))
                .collect();
        }
        suites.push(serde_json::json!({"chunks":chunks,"inputs_embeds":embeds,"steps":steps}));
    }
    if let Some(path) = std::env::var_os("NXRT_GPTNEOX_ORACLE_DIR") {
        std::fs::write(std::path::PathBuf::from(path).join(format!("gptneox-{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|v|format!("{v:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"cache_dtype":dtype.to_onnx(),"suites":suites})).unwrap()).unwrap();
    }
    let flag = index
        .metadata
        .remove("gptneox.use_parallel_residual")
        .unwrap();
    assert!(
        gguf::inspect_headers(&index, options(dtype, false), None)
            .err()
            .unwrap()
            .to_string()
            .contains("BOOL")
    );
    index.metadata.insert("gptneox.use_parallel_residual", flag);
    let bias = index.tensors.remove("blk.0.ffn_norm.bias").unwrap();
    assert!(gguf::inspect_headers(&index, options(dtype, false), None).is_err());
    index.tensors.insert("blk.0.ffn_norm.bias".into(), bias);
    assert!(
        gguf::inspect_headers(&index, options(dtype, false), None).is_ok(),
        "healthy retry after source metadata refusal"
    );
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
    assert_eq!(
        policy.reserves.load(Ordering::SeqCst),
        1,
        "all actual workers retain the one admitted original map"
    );
    drop(index);
    drop(admitted_group);
    drop(source);
    assert_eq!(policy.live.load(Ordering::SeqCst), 0);
}
#[test]
fn gptneox_original_parallel_and_sequential_full_native_arrays() {
    check(true, 2, Some(4), DataType::Float32);
    check(false, 2, Some(4), DataType::Float32);
}
#[test]
fn gptneox_source_default_full_rope_and_explicit_grouped_heads() {
    check(true, 2, None, DataType::Float32);
    check(true, 1, Some(4), DataType::Float32);
}
#[test]
fn gptneox_half_kv_is_explicit_and_matches_independent_rounded_scalar() {
    check(true, 2, Some(4), DataType::Float16);
}
#[test]
fn gptneox_dual_norm_and_original_qkv_layout_have_strong_wrong_controls() {
    let ids = [1, 3, 2, 4];
    let pos = [0, 3, 7, 9];
    let f = oracle::Fixture::gptneox(true, 2, Some(4), 23);
    let expected = f.reference_positions(&ids, &pos, 1., 1);
    assert!(expected.values().flatten().all(|value| value.is_finite()));
    for control in [
        "shared",
        "sequential",
        "interleaved",
        "full_rope",
        "cache_positions",
    ] {
        let mut wrong = oracle::Fixture::gptneox(true, 2, Some(4), 23);
        match control {
            "shared" => {
                wrong.residual_layout = oracle::ResidualLayout::ParallelSharedNorm;
            }
            "sequential" => wrong.residual_layout = oracle::ResidualLayout::Sequential,
            "interleaved" => wrong.neox_wrong_interleaved_rows(),
            "full_rope" => wrong.rotary_width = None,
            _ => {}
        }
        let actual = if control == "cache_positions" {
            wrong.reference(&ids, 1., 1)
        } else {
            wrong.reference_positions(&ids, &pos, 1., 1)
        };
        assert!(
            actual.values().flatten().all(|value| value.is_finite()),
            "nonfinite wrong control {control} cannot establish sensitivity"
        );
        assert!(
            actual["logits"]
                .iter()
                .zip(&expected["logits"])
                .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
            "authored source must distinguish wrong control {control} at existing Native tolerance"
        );
    }
}
