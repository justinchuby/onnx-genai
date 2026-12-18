//! Direct raw-GGUF Engine acceptance: actual Native forward, no ONNX/cache export.
//! Private mapping-identity observations are intentionally not fabricated here.
#![cfg(feature = "native-backend")]
use anyhow::Context;
use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, ModelLoadControl,
    NativeDecodeDevice,
    pipeline::{GenerationBoundary, GenerationControl},
};
use nxrt_ir::DataType;
use nxrt_scheduler::{ResourceLimit, ResourceLimits};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    // Engine-only StarCoder2 fixture.

    // The independent scalar fixture is shared with all direct decoder tests.
    impl Fixture {
        pub fn starcoder2_bare_source() -> Self {
            let mut fixture = Self::new(32, vec![8, 8]);
            fixture.layer_norm = true;
            fixture.plain_mlp = true;
            fixture.gelu_tanh = true;
            fixture.rotary_split_half = true;
            fixture.attention_window = Some(2);
            for layer in 0..2 {
                let gate = format!("blk.{layer}.ffn_gate.weight");
                fixture.weights.remove(&gate);
                fixture.wire.retain(|row| row.0 != gate);
                for kind in ["attn_norm", "ffn_norm"] {
                    fixture.add(format!("blk.{layer}.{kind}.bias"), &[32], false);
                }
                for (kind, rows) in [
                    ("attn_q", 32),
                    ("attn_k", 8),
                    ("attn_v", 8),
                    ("attn_output", 32),
                    ("ffn_up", 64),
                    ("ffn_down", 32),
                ] {
                    fixture.add(format!("blk.{layer}.{kind}.bias"), &[rows], false);
                }
            }
            fixture.add("output_norm.bias".into(), &[32], false);
            fixture
        }
        pub fn starcoder2_bare_container(&self) -> Vec<u8> {
            let mut facts = self.bare_facts(128);
            for (name, _, value) in &mut facts {
                if name == "general.architecture" {
                    *value = wire::string("starcoder2");
                } else if let Some(suffix) = name.strip_prefix("llama.") {
                    *name = format!("starcoder2.{suffix}");
                }
                if name == "starcoder2.attention.layer_norm_rms_epsilon" {
                    *name = "starcoder2.attention.layer_norm_epsilon".into();
                }
                if name == "tokenizer.chat_template" {
                    *value =
                        wire::string("{% if add_generation_prompt %}a c b{% else %}e{% endif %}");
                }
            }
            for (name, value) in [
                ("vocab_size", self.vocab),
                ("feed_forward_length", 2 * self.hidden),
                ("rope.dimension_count", 8),
                ("attention.sliding_window", 2),
            ] {
                facts.push((
                    format!("starcoder2.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            wire::container(&facts, &self.wire)
        }
    }

    impl Fixture {
        pub fn qwen3moe_bare_source(selected: usize, per_layer_width: bool) -> Self {
            let mut fixture = Self::new(32, vec![8, 8]);
            fixture.rotary_split_half = true;
            fixture.per_head_qk_norm = true;
            fixture.routed_experts = Some((4, selected));
            for layer in 0..2 {
                for role in ["gate", "up", "down"] {
                    let name = format!("blk.{layer}.ffn_{role}.weight");
                    fixture.weights.remove(&name);
                    fixture.wire.retain(|(key, _, _, _)| key != &name);
                }
                for (kind, offset) in [("q", 0.61f32), ("k", 0.83f32)] {
                    let name = format!("blk.{layer}.attn_{kind}_norm.weight");
                    let values = (0..8)
                        .map(|i| offset + i as f32 * 0.09 + layer as f32 * 0.03)
                        .collect::<Vec<_>>();
                    fixture.wire.push((
                        name.clone(),
                        0,
                        vec![8],
                        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ));
                    fixture.weights.insert(name, values);
                }
                fixture.add(format!("blk.{layer}.ffn_gate_inp.weight"), &[4, 32], false);
                let width = if per_layer_width && layer == 1 {
                    64
                } else {
                    32
                };
                for (kind, shape) in [
                    ("gate", [4, width, 32]),
                    ("up", [4, width, 32]),
                    ("down", [4, 32, width]),
                ] {
                    fixture.add(format!("blk.{layer}.ffn_{kind}_exps.weight"), &shape, false);
                }
            }
            fixture
        }
        pub fn qwen3moe_bare_container(&self) -> Vec<u8> {
            assert_eq!(self.routed_experts, Some((4, 2)));
            let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6},"unk_token":"[UNK]"}}).to_string();
            let mut facts = vec![("general.architecture".into(), 8, wire::string("qwen3moe"))];
            for (key, value) in [
                ("vocab_size", self.vocab as u32),
                ("block_count", 2),
                ("embedding_length", 32),
                ("context_length", 128),
                ("feed_forward_length", 64),
                ("expert_feed_forward_length", 32),
                ("expert_count", 4),
                ("expert_used_count", 2),
                ("attention.head_count", 4),
                ("attention.head_count_kv", 1),
            ] {
                facts.push((format!("qwen3moe.{key}"), 4, value.to_le_bytes().to_vec()));
            }
            for (key, value) in [
                ("rope.freq_base", 10000f32),
                ("attention.layer_norm_rms_epsilon", 0.00001),
            ] {
                facts.push((format!("qwen3moe.{key}"), 6, value.to_le_bytes().to_vec()));
            }
            facts.extend([
                (
                    "tokenizer.huggingface.json".into(),
                    8,
                    wire::string(&tokenizer),
                ),
                (
                    "tokenizer.ggml.eos_token_id".into(),
                    4,
                    6u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.bos_token_id".into(),
                    4,
                    0u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.seperator_token_id".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                // A real embedded template is rendered and its result sent to
                // public text generation; it is not merely present in metadata.
                (
                    "tokenizer.chat_template".into(),
                    8,
                    wire::string("{% if add_generation_prompt %}a c b{% else %}e{% endif %}"),
                ),
            ]);
            wire::container(&facts, &self.wire)
        }
        pub fn qwen2_bare_source() -> Self {
            let mut fixture = Self::new(32, vec![8, 8]);
            fixture.rotary_split_half = true;
            for layer in 0..2 {
                for (kind, rows) in [("q", 32), ("k", 8), ("v", 8)] {
                    fixture.add(format!("blk.{layer}.attn_{kind}.bias"), &[rows], false);
                }
            }
            fixture
        }
        pub fn qwen2_bare_container(&self) -> Vec<u8> {
            let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6},"unk_token":"[UNK]"}}).to_string();
            let mut facts = vec![("general.architecture".into(), 8, wire::string("qwen2"))];
            for (key, value) in [
                ("qwen2.vocab_size", self.vocab as u32),
                ("qwen2.block_count", self.head_dims.len() as u32),
                ("qwen2.embedding_length", self.hidden as u32),
                ("qwen2.context_length", 128),
                ("qwen2.feed_forward_length", 64),
                ("qwen2.attention.head_count", 4),
                ("qwen2.attention.head_count_kv", 1),
            ] {
                facts.push((key.into(), 4, value.to_le_bytes().to_vec()));
            }
            facts.extend([
                (
                    "qwen2.attention.layer_norm_rms_epsilon".into(),
                    6,
                    0.00001f32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.huggingface.json".into(),
                    8,
                    wire::string(&tokenizer),
                ),
                (
                    "tokenizer.ggml.eos_token_id".into(),
                    4,
                    6u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.bos_token_id".into(),
                    4,
                    0u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.seperator_token_id".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.chat_template".into(),
                    8,
                    wire::string("{% for message in messages %}{{ message.content }}{% endfor %}"),
                ),
            ]);
            wire::container(&facts, &self.wire)
        }
        pub fn qwen3_bare_source() -> Self {
            let mut fixture = Self::new(32, vec![8, 8]);
            fixture.rotary_split_half = true;
            fixture.per_head_qk_norm = true;
            // Authored mandatory scale tensors are nonunit and nonuniform.
            // Qwen3 source has no Qwen2 QKV bias tensors.
            for layer in 0..2 {
                for (kind, offset) in [("q", 0.61f32), ("k", 0.83f32)] {
                    let name = format!("blk.{layer}.attn_{kind}_norm.weight");
                    let values = (0..8)
                        .map(|i| offset + i as f32 * 0.09 + layer as f32 * 0.03)
                        .collect::<Vec<_>>();
                    fixture.wire.push((
                        name.clone(),
                        0,
                        vec![8],
                        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ));
                    fixture.weights.insert(name, values);
                }
            }
            assert!(!fixture.weights.keys().any(|name| name.ends_with(".bias")));
            fixture
        }
        pub fn qwen3_bare_container(&self) -> Vec<u8> {
            let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6},"unk_token":"[UNK]"}}).to_string();
            let mut facts = vec![("general.architecture".into(), 8, wire::string("qwen3"))];
            for (key, value) in [
                ("qwen3.vocab_size", self.vocab as u32),
                ("qwen3.block_count", self.head_dims.len() as u32),
                ("qwen3.embedding_length", self.hidden as u32),
                ("qwen3.context_length", 128),
                ("qwen3.feed_forward_length", 64),
                ("qwen3.attention.head_count", 4),
                ("qwen3.attention.head_count_kv", 1),
            ] {
                facts.push((key.into(), 4, value.to_le_bytes().to_vec()));
            }
            facts.extend([
                (
                    "qwen3.rope.freq_base".into(),
                    6,
                    10000f32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.attention.layer_norm_rms_epsilon".into(),
                    6,
                    0.00001f32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.huggingface.json".into(),
                    8,
                    wire::string(&tokenizer),
                ),
                (
                    "tokenizer.ggml.eos_token_id".into(),
                    4,
                    6u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.bos_token_id".into(),
                    4,
                    0u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.seperator_token_id".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.chat_template".into(),
                    8,
                    wire::string("{% for message in messages %}{{ message.content }}{% endfor %}"),
                ),
            ]);
            wire::container(&facts, &self.wire)
        }
        pub fn gemma_bare_source() -> Self {
            let mut fixture = Self::new(64, vec![8, 8]);
            fixture.rotary_split_half = true;
            fixture.embedding_gain = (fixture.hidden as f32).sqrt();
            assert_eq!(fixture.embedding_gain, 8.);
            fixture.gelu_tanh = true;
            // Primary Gemma has no learned Q/K per-head norm or bias here.
            assert!(!fixture.per_head_qk_norm);
            fixture.weights.remove("output.weight");
            fixture.wire.retain(|(name, ..)| name != "output.weight");
            let raw_embedding = fixture.weights["token_embd.weight"].clone();
            // GGUF converter already applied the original parameter +1.
            // These values are actual effective scales, not pre-offset values.
            for (name, values) in fixture
                .weights
                .iter_mut()
                .filter(|(name, _)| name.ends_with("norm.weight"))
            {
                for (i, value) in values.iter_mut().enumerate() {
                    *value = 0.65 + (i % 17) as f32 * 0.047;
                }
                fixture
                    .wire
                    .iter_mut()
                    .find(|(key, ..)| key == name)
                    .unwrap()
                    .3 = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
            assert_eq!(
                fixture.weights["token_embd.weight"], raw_embedding,
                "lookup gain must not scale the tied source table"
            );
            assert!(!fixture.weights.keys().any(|name| name.ends_with(".bias")));
            fixture
        }
        pub fn gemma_bare_container(&self) -> Vec<u8> {
            let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6},"unk_token":"[UNK]"}}).to_string();
            let mut facts = vec![("general.architecture".into(), 8, wire::string("gemma"))];
            for (key, value) in [
                ("gemma.vocab_size", self.vocab as u32),
                ("gemma.block_count", self.head_dims.len() as u32),
                ("gemma.embedding_length", self.hidden as u32),
                ("gemma.context_length", 128),
                ("gemma.feed_forward_length", 2 * self.hidden as u32),
                ("gemma.attention.head_count", (self.hidden / 8) as u32),
                ("gemma.attention.head_count_kv", 1),
            ] {
                facts.push((key.into(), 4, value.to_le_bytes().to_vec()));
            }
            facts.extend([
                (
                    "gemma.rope.freq_base".into(),
                    6,
                    10000f32.to_le_bytes().to_vec(),
                ),
                (
                    "gemma.attention.layer_norm_rms_epsilon".into(),
                    6,
                    0.00001f32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.huggingface.json".into(),
                    8,
                    wire::string(&tokenizer),
                ),
                (
                    "tokenizer.ggml.eos_token_id".into(),
                    4,
                    6u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.bos_token_id".into(),
                    4,
                    0u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.ggml.seperator_token_id".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "tokenizer.chat_template".into(),
                    8,
                    wire::string("{% for message in messages %}{{ message.content }}{% endfor %}"),
                ),
            ]);
            wire::container(&facts, &self.wire)
        }
    }
}

fn config() -> EngineConfig {
    // Retain the default converter configuration, including no caller cache
    // configuration. A required intermediate publication cannot use Disk quota.
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        limits: ResourceLimits {
            disk_spill_limit: Some(ResourceLimit::Bytes(0)),
            ..Default::default()
        },
        ..Default::default()
    }
}
fn source() -> anyhow::Result<(tempfile::TempDir, PathBuf, oracle::Fixture)> {
    let root = tempfile::tempdir()?;
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    // No extension or model-family filename heuristic can identify this file.
    let path = root.path().join("original-container");
    std::fs::write(&path, fixture.bare_container())?;
    // Embedded GGUF tokenizer/template facts own this source. A sidecar from
    // another package must not accidentally replace them or force a file load.
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        b"{invalid-sidecar",
    )?;
    Ok((root, path, fixture))
}
fn tree(root: &Path) -> anyhow::Result<BTreeMap<PathBuf, Vec<u8>>> {
    fn visit(
        root: &Path,
        path: &Path,
        output: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> anyhow::Result<()> {
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                visit(root, &path, output)?;
            } else {
                output.insert(path.strip_prefix(root)?.to_owned(), std::fs::read(path)?);
            }
        }
        Ok(())
    }
    let mut output = BTreeMap::new();
    visit(root, root, &mut output)?;
    Ok(output)
}
fn near(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 0.0001 * (1. + expected.abs()),
            "real Native logits[{index}]={actual}, scalar oracle={expected}"
        );
    }
}
fn greedy(fixture: &oracle::Fixture, prompt: &[u32], count: usize) -> Vec<u32> {
    let mut history = prompt.iter().map(|&id| id as usize).collect::<Vec<_>>();
    let mut output = Vec::new();
    for _ in 0..count {
        let expected = fixture.reference(&history, 1., DataType::Float32.to_onnx());
        let last = &expected["logits"][(history.len() - 1) * fixture.vocab..];
        assert!(last.iter().all(|value| value.is_finite()));
        let next = (1..last.len()).fold(0, |best, index| {
            if last[index] > last[best] {
                index
            } else {
                best
            }
        });
        history.push(next);
        output.push(next as u32);
    }
    output
}
fn request(prompt: &[u32], count: usize) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.to_vec()));
    request.options.max_new_tokens = count;
    request.options.greedy = true;
    request.options.temperature = 0.;
    request.options.stop_on_eos = false;
    request
}

#[cfg(unix)]
struct ReadOnlySource {
    original: Vec<(PathBuf, std::fs::Permissions)>,
}
#[cfg(unix)]
impl ReadOnlySource {
    fn new(root: &Path) -> anyhow::Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        let mut guard = Self {
            original: Vec::new(),
        };
        for entry in std::fs::read_dir(root)? {
            let path = entry?.path();
            guard
                .original
                .push((path.clone(), std::fs::metadata(&path)?.permissions()));
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))?;
        }
        guard
            .original
            .push((root.to_owned(), std::fs::metadata(root)?.permissions()));
        std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o555))?;
        Ok(guard)
    }
}
#[cfg(unix)]
impl Drop for ReadOnlySource {
    fn drop(&mut self) {
        for (path, permissions) in self.original.drain(..).rev() {
            let _ = std::fs::set_permissions(path, permissions);
        }
    }
}

#[cfg(unix)]
#[test]
fn raw_gguf_native_engine_readonly_source_no_disk_matches_logits_and_generated_tokens()
-> anyhow::Result<()> {
    let (root, path, fixture) = source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let mut engine = Engine::from_dir(&path, config())?;
    let prompt = [1, 3, 2];
    let expected = fixture.reference(&[1, 3, 2], 1., DataType::Float32.to_onnx());
    let native = engine
        .native_decode_session_mut()
        .context("explicit Native Engine owns decoder")?;
    let scored = native.decode(&prompt, 0)?;
    let actual = scored.iter().flatten().copied().collect::<Vec<_>>();
    drop(scored);
    near(&actual, &expected["logits"]);
    let rows = actual.chunks_exact(fixture.vocab).collect::<Vec<_>>();
    assert!(
        rows.windows(2).any(|rows| rows[0] != rows[1]),
        "fixture must actually produce input-dependent logits"
    );
    native.reset()?;
    let session = engine.create_session()?;
    let generated = engine.generate_in_session(session, request(&prompt, 3))?;
    assert_eq!(generated.token_ids.as_ref(), greedy(&fixture, &prompt, 3));
    assert_eq!(engine.session_token_count(session)?, prompt.len() + 3);
    assert_eq!(
        tree(root.path())?,
        before,
        "loading/generation must not publish ONNX, metadata, cache or edit the original source"
    );
    Ok(())
}

#[test]
fn one_prepared_raw_gguf_builds_independent_native_owners_and_cancelled_turn_retries()
-> anyhow::Result<()> {
    let (root, path, fixture) = source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    // Real public consumers retain one prepared capability. Private backing-ID
    // witnesses belong to Engine unit tests; identical output is NOT such proof.
    drop(prepared);
    let prompt = [1, 3, 2];
    let expected = greedy(&fixture, &prompt, 3);
    let other_session = other.create_session()?;
    let other_result = other.generate_in_session(other_session, request(&prompt, 3))?;
    assert_eq!(other_result.token_ids.as_ref(), expected);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            request(&prompt, 3),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "cancellation must follow actual Native execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(
        other.session_token_count(other_session)?,
        prompt.len() + 3,
        "one owner's cancellation cannot rewind another owner"
    );
    let retry = primary.generate_in_session(session, request(&prompt, 3))?;
    assert_eq!(retry.token_ids.as_ref(), expected);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

fn qwen2_source() -> anyhow::Result<(tempfile::TempDir, PathBuf, oracle::Fixture)> {
    let root = tempfile::tempdir()?;
    let fixture = oracle::Fixture::qwen2_bare_source();
    let path = root.path().join("original-container");
    std::fs::write(&path, fixture.qwen2_bare_container())?;
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        b"{invalid-sidecar",
    )?;
    Ok((root, path, fixture))
}

#[cfg(unix)]
#[test]
fn qwen2_prepared_native_engine_readonly_no_disk_matches_prefill_decode_and_tokens()
-> anyhow::Result<()> {
    let (root, path, fixture) = qwen2_source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(prepared, config)?;
    let prompt = [1, 3, 2];
    let expected = fixture.reference(&[1, 3, 2], 1., DataType::Float32.to_onnx());
    let native = engine
        .native_decode_session_mut()
        .context("explicit Native Engine owns decoder")?;
    let scored = native.decode(&prompt, 0)?;
    let actual = scored.iter().flatten().copied().collect::<Vec<_>>();
    drop(scored);
    near(&actual, &expected["logits"]);
    let rows = actual.chunks_exact(fixture.vocab).collect::<Vec<_>>();
    assert!(
        rows.windows(2).any(|rows| rows[0] != rows[1]),
        "fixture must actually produce input-dependent logits"
    );
    // A real cached step must use the prefill K/V and split-half rotary positions.
    let expected_decode = fixture.reference(&[1, 3, 2, 5], 1., DataType::Float32.to_onnx());
    let decoded = native.decode(&[5], prompt.len())?;
    let actual_decode = decoded.iter().flatten().copied().collect::<Vec<_>>();
    drop(decoded);
    near(
        &actual_decode,
        &expected_decode["logits"][prompt.len() * fixture.vocab..],
    );
    native.reset()?;
    let session = engine.create_session()?;
    let mut text_request = request(&prompt, 3);
    text_request.prompt = GeneratePrompt::Text("a c b".into());
    let generated = engine.generate_in_session(session, text_request)?;
    assert_eq!(generated.token_ids.as_ref(), greedy(&fixture, &prompt, 3));
    assert_eq!(engine.session_token_count(session)?, prompt.len() + 3);
    assert_eq!(
        tree(root.path())?,
        before,
        "loading/generation must not publish ONNX, metadata, cache or edit the original source"
    );
    Ok(())
}

#[test]
fn qwen2_prepared_native_owners_cancel_after_forward_and_retry_without_publication()
-> anyhow::Result<()> {
    let (root, path, fixture) = qwen2_source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    // Real public consumers retain one prepared capability. Private backing-ID
    // witnesses belong to Engine unit tests; identical output is NOT such proof.
    drop(prepared);
    let prompt = [1, 3, 2];
    let expected = greedy(&fixture, &prompt, 3);
    let other_session = other.create_session()?;
    let other_result = other.generate_in_session(other_session, request(&prompt, 3))?;
    assert_eq!(other_result.token_ids.as_ref(), expected);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            request(&prompt, 3),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "cancellation must follow actual Native execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(
        other.session_token_count(other_session)?,
        prompt.len() + 3,
        "one owner's cancellation cannot rewind another owner"
    );
    let retry = primary.generate_in_session(session, request(&prompt, 3))?;
    assert_eq!(retry.token_ids.as_ref(), expected);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

fn qwen3_source() -> anyhow::Result<(tempfile::TempDir, PathBuf, oracle::Fixture)> {
    let root = tempfile::tempdir()?;
    let fixture = oracle::Fixture::qwen3_bare_source();
    let path = root.path().join("original-container");
    std::fs::write(&path, fixture.qwen3_bare_container())?;
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        b"{invalid-sidecar",
    )?;
    Ok((root, path, fixture))
}

#[cfg(unix)]
#[test]
fn qwen3_prepared_native_engine_readonly_no_disk_matches_prefill_decode_and_tokens()
-> anyhow::Result<()> {
    let (root, path, fixture) = qwen3_source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(prepared, config)?;
    let prompt = [1, 3, 2];
    let expected = fixture.reference(&[1, 3, 2], 1., DataType::Float32.to_onnx());
    let native = engine
        .native_decode_session_mut()
        .context("explicit Native Engine owns decoder")?;
    let scored = native.decode(&prompt, 0)?;
    let actual = scored.iter().flatten().copied().collect::<Vec<_>>();
    drop(scored);
    near(&actual, &expected["logits"]);
    let rows = actual.chunks_exact(fixture.vocab).collect::<Vec<_>>();
    assert!(
        rows.windows(2).any(|rows| rows[0] != rows[1]),
        "fixture must actually produce input-dependent logits"
    );
    // A real cached step must use the prefill K/V and split-half rotary positions.
    let expected_decode = fixture.reference(&[1, 3, 2, 5], 1., DataType::Float32.to_onnx());
    let decoded = native.decode(&[5], prompt.len())?;
    let actual_decode = decoded.iter().flatten().copied().collect::<Vec<_>>();
    drop(decoded);
    near(
        &actual_decode,
        &expected_decode["logits"][prompt.len() * fixture.vocab..],
    );
    native.reset()?;
    let session = engine.create_session()?;
    let mut text_request = request(&prompt, 3);
    text_request.prompt = GeneratePrompt::Text("a c b".into());
    let generated = engine.generate_in_session(session, text_request)?;
    assert_eq!(generated.token_ids.as_ref(), greedy(&fixture, &prompt, 3));
    assert_eq!(engine.session_token_count(session)?, prompt.len() + 3);
    assert_eq!(
        tree(root.path())?,
        before,
        "loading/generation must not publish ONNX, metadata, cache or edit the original source"
    );
    Ok(())
}

#[test]
fn qwen3_prepared_native_owners_cancel_after_forward_and_retry_without_publication()
-> anyhow::Result<()> {
    let (root, path, fixture) = qwen3_source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    // Real public consumers retain one prepared capability. Private backing-ID
    // witnesses belong to Engine unit tests; identical output is NOT such proof.
    drop(prepared);
    let prompt = [1, 3, 2];
    let expected = greedy(&fixture, &prompt, 3);
    let other_session = other.create_session()?;
    let other_result = other.generate_in_session(other_session, request(&prompt, 3))?;
    assert_eq!(other_result.token_ids.as_ref(), expected);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            request(&prompt, 3),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "cancellation must follow actual Native execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(
        other.session_token_count(other_session)?,
        prompt.len() + 3,
        "one owner's cancellation cannot rewind another owner"
    );
    let retry = primary.generate_in_session(session, request(&prompt, 3))?;
    assert_eq!(retry.token_ids.as_ref(), expected);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

fn gemma_source() -> anyhow::Result<(tempfile::TempDir, PathBuf, oracle::Fixture)> {
    let root = tempfile::tempdir()?;
    let fixture = oracle::Fixture::gemma_bare_source();
    let path = root.path().join("original-container");
    std::fs::write(&path, fixture.gemma_bare_container())?;
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        b"{invalid-sidecar",
    )?;
    Ok((root, path, fixture))
}

#[cfg(unix)]
#[test]
fn gemma_prepared_native_engine_readonly_no_disk_matches_prefill_decode_and_tokens()
-> anyhow::Result<()> {
    let (root, path, fixture) = gemma_source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(prepared, config)?;
    let prompt = [1, 3, 2];
    let expected = fixture.reference(&[1, 3, 2], 1., DataType::Float32.to_onnx());
    let native = engine
        .native_decode_session_mut()
        .context("explicit Native Engine owns decoder")?;
    let scored = native.decode(&prompt, 0)?;
    let actual = scored.iter().flatten().copied().collect::<Vec<_>>();
    drop(scored);
    near(&actual, &expected["logits"]);
    let rows = actual.chunks_exact(fixture.vocab).collect::<Vec<_>>();
    assert!(
        rows.windows(2).any(|rows| rows[0] != rows[1]),
        "fixture must actually produce input-dependent logits"
    );
    // A real cached step must use the prefill K/V and split-half rotary positions.
    let expected_decode = fixture.reference(&[1, 3, 2, 5], 1., DataType::Float32.to_onnx());
    let decoded = native.decode(&[5], prompt.len())?;
    let actual_decode = decoded.iter().flatten().copied().collect::<Vec<_>>();
    drop(decoded);
    near(
        &actual_decode,
        &expected_decode["logits"][prompt.len() * fixture.vocab..],
    );
    native.reset()?;
    let session = engine.create_session()?;
    let mut text_request = request(&prompt, 3);
    text_request.prompt = GeneratePrompt::Text("a c b".into());
    let generated = engine.generate_in_session(session, text_request)?;
    assert_eq!(generated.token_ids.as_ref(), greedy(&fixture, &prompt, 3));
    assert_eq!(engine.session_token_count(session)?, prompt.len() + 3);
    assert_eq!(
        tree(root.path())?,
        before,
        "loading/generation must not publish ONNX, metadata, cache or edit the original source"
    );
    Ok(())
}

#[test]
fn gemma_prepared_native_owners_cancel_after_forward_and_retry_without_publication()
-> anyhow::Result<()> {
    let (root, path, fixture) = gemma_source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    // Real public consumers retain one prepared capability. Private backing-ID
    // witnesses belong to Engine unit tests; identical output is NOT such proof.
    drop(prepared);
    let prompt = [1, 3, 2];
    let expected = greedy(&fixture, &prompt, 3);
    let other_session = other.create_session()?;
    let other_result = other.generate_in_session(other_session, request(&prompt, 3))?;
    assert_eq!(other_result.token_ids.as_ref(), expected);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            request(&prompt, 3),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "cancellation must follow actual Native execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(
        other.session_token_count(other_session)?,
        prompt.len() + 3,
        "one owner's cancellation cannot rewind another owner"
    );
    let retry = primary.generate_in_session(session, request(&prompt, 3))?;
    assert_eq!(retry.token_ids.as_ref(), expected);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

// Qwen3MoE supplemental public acceptance; scalar consumes actual expert banks.
fn qwen3moe_source() -> anyhow::Result<(tempfile::TempDir, PathBuf, oracle::Fixture)> {
    let root = tempfile::tempdir()?;
    let fixture = oracle::Fixture::qwen3moe_bare_source(2, false);
    let path = root.path().join("original-container");
    std::fs::write(&path, fixture.qwen3moe_bare_container())?;
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        b"{invalid-sidecar",
    )?;
    Ok((root, path, fixture))
}

#[cfg(unix)]
#[test]
fn qwen3moe_prepared_native_engine_readonly_no_disk_matches_prefill_decode_and_tokens()
-> anyhow::Result<()> {
    let (root, path, fixture) = qwen3moe_source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let rendered = prepared
        .chat_template()
        .context("Qwen3MoE embedded template must survive preparation")?
        .render(&[], None, true)?;
    assert_eq!(rendered, "a c b");
    let mut engine = Engine::from_prepared(prepared, config)?;
    let prompt = [1, 3, 2];
    let expected = fixture.reference(&[1, 3, 2], 1., DataType::Float32.to_onnx());
    let native = engine
        .native_decode_session_mut()
        .context("explicit Native Engine owns decoder")?;
    let scored = native.decode(&prompt, 0)?;
    let actual = scored.iter().flatten().copied().collect::<Vec<_>>();
    drop(scored);
    near(&actual, &expected["logits"]);
    let rows = actual.chunks_exact(fixture.vocab).collect::<Vec<_>>();
    assert!(
        rows.windows(2).any(|rows| rows[0] != rows[1]),
        "fixture must actually produce input-dependent logits"
    );
    // Two real cached steps must preserve routing, Q/K RMS, rotary positions
    // and both layers of K/V. Compare every returned logit, not only argmax.
    let mut history = vec![1usize, 3, 2];
    for token in [5u32, 4] {
        let offset = history.len();
        history.push(token as usize);
        let expected_decode = fixture.reference(&history, 1., DataType::Float32.to_onnx());
        let decoded = native.decode(&[token], offset)?;
        let actual_decode = decoded.iter().flatten().copied().collect::<Vec<_>>();
        drop(decoded);
        near(
            &actual_decode,
            &expected_decode["logits"][offset * fixture.vocab..],
        );
    }
    native.reset()?;
    let session = engine.create_session()?;
    let mut text_request = request(&prompt, 3);
    text_request.prompt = GeneratePrompt::Text(rendered);
    let generated = engine.generate_in_session(session, text_request)?;
    assert_eq!(generated.token_ids.as_ref(), greedy(&fixture, &prompt, 3));
    assert_eq!(engine.session_token_count(session)?, prompt.len() + 3);
    assert_eq!(
        tree(root.path())?,
        before,
        "loading/generation must not publish ONNX, metadata, cache or edit the original source"
    );
    Ok(())
}

#[test]
fn qwen3moe_prepared_native_owners_cancel_after_forward_and_retry_without_publication()
-> anyhow::Result<()> {
    let (root, path, fixture) = qwen3moe_source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    // Real public consumers retain one prepared capability. Private backing-ID
    // witnesses belong to Engine unit tests; identical output is NOT such proof.
    let rendered = prepared
        .chat_template()
        .context("Qwen3MoE template must be retained by prepared source")?
        .render(&[], None, true)?;
    assert_eq!(rendered, "a c b");
    drop(prepared);
    let prompt = [1, 3, 2];
    let expected = greedy(&fixture, &prompt, 3);
    let other_session = other.create_session()?;
    let mut text_request = request(&prompt, 3);
    text_request.prompt = GeneratePrompt::Text(rendered);
    let other_result = other.generate_in_session(other_session, text_request.clone())?;
    assert_eq!(other_result.token_ids.as_ref(), expected);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            text_request.clone(),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "cancellation must follow actual Native execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(
        other.session_token_count(other_session)?,
        prompt.len() + 3,
        "one owner's cancellation cannot rewind another owner"
    );
    let retry = primary.generate_in_session(session, text_request)?;
    assert_eq!(retry.token_ids.as_ref(), expected);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

#[allow(dead_code)] // Shared canonical fixture also includes split/wire controls.
mod qwen4_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/qwen4exp_fixture.rs"
    ));
}

fn qwen4_source() -> anyhow::Result<(tempfile::TempDir, PathBuf)> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("synthetic-hybrid-original");
    std::fs::write(
        &path,
        qwen4_fixture::SyntheticQwen4Fixture::new().single_file(),
    )?;
    Ok((root, path))
}

#[cfg(unix)]
#[test]
fn qwen4_prepared_native_engine_readonly_no_disk_whole_chunk_and_cached_probe() -> anyhow::Result<()>
{
    let (root, path) = qwen4_source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let metadata = prepared
        .inference_metadata()
        .context("actual authored hybrid metadata")?;
    assert!(
        metadata.pipeline.is_some(),
        "real workflow metadata, not a fake ONNX path"
    );
    let mut whole = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut chunked = Engine::from_prepared(prepared, config)?;
    let ids = qwen4_fixture::TOKENS
        .iter()
        .map(|&v| u32::try_from(v).unwrap())
        .collect::<Vec<_>>();
    let whole_logits = {
        let native = whole
            .native_decode_session_mut()
            .context("real Native hybrid decoder")?;
        let rows = native.decode(&ids, 0)?;
        rows.iter().flatten().copied().collect::<Vec<_>>()
    };
    assert_eq!(whole_logits.len(), ids.len() * 7);
    let mut chunk_logits = Vec::new();
    let mut offset = 0;
    for size in [2, 1, 2, 2] {
        let native = chunked
            .native_decode_session_mut()
            .context("real cached hybrid decoder")?;
        let rows = native.decode(&ids[offset..offset + size], offset)?;
        chunk_logits.extend(rows.iter().flatten().copied());
        drop(rows);
        offset += size;
        assert_eq!(native.current_len(), offset);
    }
    // Causal consistency of the actual Engine owners, not independent numerical
    // proof. Existing Native + NumPy tests cover full arrays per execution.
    near(&whole_logits, &chunk_logits);
    let mut probes = Vec::new();
    for engine in [&mut whole, &mut chunked] {
        let native = engine.native_decode_session_mut().unwrap();
        assert!(native.has_recurrent_state_public());
        let rows = native.decode(&[0], ids.len())?;
        probes.push(rows.iter().flatten().copied().collect::<Vec<_>>());
        drop(rows);
        assert_eq!(native.current_len(), ids.len() + 1);
    }
    near(&probes[0], &probes[1]);
    assert_eq!(
        tree(root.path())?,
        before,
        "no ONNX/metadata/cache publication or source mutation"
    );
    Ok(())
}

#[test]
fn qwen4_prepared_native_public_text_after_forward_cancel_restores_then_retries()
-> anyhow::Result<()> {
    let (root, path) = qwen4_source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let rendered = prepared
        .chat_template()
        .context("saved actual GGUF template")?
        .render(
            &[nxrt_model_io::ChatMessage::new("user", "abc")],
            None,
            true,
        )?;
    assert_eq!(rendered, "abc");
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    assert_eq!(primary.tokenize(&rendered)?, vec![0, 1, 3]);
    drop(prepared);
    let mut text_request = request(&[0, 1, 3], 3);
    text_request.prompt = GeneratePrompt::Text(rendered);
    let other_session = other.create_session()?;
    let expected = other.generate_in_session(other_session, text_request.clone())?;
    assert_eq!(expected.token_ids.len(), 3);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            text_request.clone(),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "a cold-path refusal cannot masquerade as cancellation after execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(other.session_token_count(other_session)?, 6);
    let retry = primary.generate_in_session(session, text_request)?;
    assert_eq!(retry.token_ids, expected.token_ids);
    assert_eq!(retry.text, expected.text);
    assert_eq!(primary.session_token_count(session)?, 6);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

// StarCoder2 public route; local mask and LayerNorm reuse the shared decoder.
fn starcoder2_source() -> anyhow::Result<(tempfile::TempDir, PathBuf, oracle::Fixture)> {
    let root = tempfile::tempdir()?;
    let fixture = oracle::Fixture::starcoder2_bare_source();
    let path = root.path().join("original-container");
    std::fs::write(&path, fixture.starcoder2_bare_container())?;
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        b"{invalid-sidecar",
    )?;
    Ok((root, path, fixture))
}

#[cfg(unix)]
#[test]
fn starcoder2_prepared_native_engine_readonly_no_disk_matches_prefill_decode_and_tokens()
-> anyhow::Result<()> {
    let (root, path, fixture) = starcoder2_source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let rendered = prepared
        .chat_template()
        .context("StarCoder2 embedded template must survive preparation")?
        .render(&[], None, true)?;
    assert_eq!(rendered, "a c b");
    let mut engine = Engine::from_prepared(prepared, config)?;
    let prompt = [1, 3, 2];
    let expected = fixture.reference(&[1, 3, 2], 1., DataType::Float32.to_onnx());
    let native = engine
        .native_decode_session_mut()
        .context("explicit Native Engine owns decoder")?;
    let scored = native.decode(&prompt, 0)?;
    let actual = scored.iter().flatten().copied().collect::<Vec<_>>();
    drop(scored);
    near(&actual, &expected["logits"]);
    let rows = actual.chunks_exact(fixture.vocab).collect::<Vec<_>>();
    assert!(
        rows.windows(2).any(|rows| rows[0] != rows[1]),
        "fixture must actually produce input-dependent logits"
    );
    // Real cached steps cross the local window with retained K/V. Compare
    // every returned logit against LayerNorm/plain-MLP/local-mask scalar math.
    let mut history = vec![1usize, 3, 2];
    for token in [5u32, 4] {
        let offset = history.len();
        history.push(token as usize);
        let expected_decode = fixture.reference(&history, 1., DataType::Float32.to_onnx());
        let decoded = native.decode(&[token], offset)?;
        let actual_decode = decoded.iter().flatten().copied().collect::<Vec<_>>();
        drop(decoded);
        near(
            &actual_decode,
            &expected_decode["logits"][offset * fixture.vocab..],
        );
    }
    native.reset()?;
    let session = engine.create_session()?;
    let mut text_request = request(&prompt, 3);
    text_request.prompt = GeneratePrompt::Text(rendered);
    let generated = engine.generate_in_session(session, text_request)?;
    assert_eq!(generated.token_ids.as_ref(), greedy(&fixture, &prompt, 3));
    assert_eq!(engine.session_token_count(session)?, prompt.len() + 3);
    assert_eq!(
        tree(root.path())?,
        before,
        "loading/generation must not publish ONNX, metadata, cache or edit the original source"
    );
    Ok(())
}

#[test]
fn starcoder2_prepared_native_owners_cancel_after_forward_and_retry_without_publication()
-> anyhow::Result<()> {
    let (root, path, fixture) = starcoder2_source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    // Real public consumers retain one prepared capability. Private backing-ID
    // witnesses belong to Engine unit tests; identical output is NOT such proof.
    let rendered = prepared
        .chat_template()
        .context("StarCoder2 template must be retained by prepared source")?
        .render(&[], None, true)?;
    assert_eq!(rendered, "a c b");
    drop(prepared);
    let prompt = [1, 3, 2];
    let expected = greedy(&fixture, &prompt, 3);
    let other_session = other.create_session()?;
    let mut text_request = request(&prompt, 3);
    text_request.prompt = GeneratePrompt::Text(rendered);
    let other_result = other.generate_in_session(other_session, text_request.clone())?;
    assert_eq!(other_result.token_ids.as_ref(), expected);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            text_request.clone(),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "cancellation must follow actual Native execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(
        other.session_token_count(other_session)?,
        prompt.len() + 3,
        "one owner's cancellation cannot rewind another owner"
    );
    let retry = primary.generate_in_session(session, text_request)?;
    assert_eq!(retry.token_ids.as_ref(), expected);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

// Original mixed-storage Qwen4 source, separate from the tiny F32 cohort.
#[allow(dead_code)] // Shared canonical fixture also includes split/wire controls.
mod qwen4_mixed_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/qwen4exp_mixed_fixture.rs"
    ));
}

fn qwen4_mixed_source() -> anyhow::Result<(tempfile::TempDir, PathBuf)> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("synthetic-hybrid-original");
    std::fs::write(
        &path,
        qwen4_mixed_fixture::MixedQwen4Fixture::new().single_file(),
    )?;
    Ok((root, path))
}

#[test]
fn qwen4_host_staged_decoder_rejects_unscoped_buffers_and_preserves_cached_output()
-> anyhow::Result<()> {
    let (_root, path) = qwen4_mixed_source()?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let error = prepared
        .open_host_staged_decoder(&[], |_| {
            Ok(Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?))
        })
        .err()
        .context("an unrelated CPU allocator must not stand in for the admitted Host owner")?;
    assert!(
        error.to_string().contains("prepared Host authority"),
        "{error:#}"
    );

    let dims = [("input_ids".to_owned(), 1, 1)];
    let mut staged = prepared.open_host_staged_decoder(&dims, Ok)?;
    let mut engine = Engine::from_prepared(prepared, config)?;
    let reference = engine
        .native_decode_session_mut()
        .context("missing CPU decoder")?;
    for (past, &id) in qwen4_mixed_fixture::TOKENS.iter().enumerate() {
        let token = [u32::try_from(id)?];
        let actual = staged.decode(&token, past)?;
        let expected = reference.decode(&token, past)?;
        near(
            actual.iter().next().context("missing Host-staged logits")?,
            expected
                .iter()
                .next()
                .context("missing Native CPU logits")?,
        );
        assert_eq!(staged.current_len(), past + 1);
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn qwen4_mixed_prepared_native_engine_readonly_no_disk_whole_chunk_and_cached_probe()
-> anyhow::Result<()> {
    let (root, path) = qwen4_mixed_source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let metadata = prepared
        .inference_metadata()
        .context("actual authored hybrid metadata")?;
    assert!(
        metadata.pipeline.is_some(),
        "real workflow metadata, not a fake ONNX path"
    );
    let mut whole = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut chunked = Engine::from_prepared(prepared, config)?;
    let ids = qwen4_mixed_fixture::TOKENS
        .iter()
        .map(|&v| u32::try_from(v).unwrap())
        .collect::<Vec<_>>();
    let whole_logits = {
        let native = whole
            .native_decode_session_mut()
            .context("real Native hybrid decoder")?;
        let rows = native.decode(&ids, 0)?;
        rows.iter().flatten().copied().collect::<Vec<_>>()
    };
    assert_eq!(whole_logits.len(), ids.len() * 7);
    let mut chunk_logits = Vec::new();
    let mut offset = 0;
    for size in [2, 1, 2, 2] {
        let native = chunked
            .native_decode_session_mut()
            .context("real cached hybrid decoder")?;
        let rows = native.decode(&ids[offset..offset + size], offset)?;
        chunk_logits.extend(rows.iter().flatten().copied());
        drop(rows);
        offset += size;
        assert_eq!(native.current_len(), offset);
    }
    // Causal consistency of the actual Engine owners, not independent numerical
    // proof. Existing Native + NumPy tests cover full arrays per execution.
    near(&whole_logits, &chunk_logits);
    let mut probes = Vec::new();
    for engine in [&mut whole, &mut chunked] {
        let native = engine.native_decode_session_mut().unwrap();
        assert!(native.has_recurrent_state_public());
        let rows = native.decode(&[0], ids.len())?;
        probes.push(rows.iter().flatten().copied().collect::<Vec<_>>());
        drop(rows);
        assert_eq!(native.current_len(), ids.len() + 1);
    }
    near(&probes[0], &probes[1]);
    assert_eq!(
        tree(root.path())?,
        before,
        "no ONNX/metadata/cache publication or source mutation"
    );
    Ok(())
}

#[test]
fn qwen4_mixed_prepared_native_public_text_after_forward_cancel_restores_then_retries()
-> anyhow::Result<()> {
    let (root, path) = qwen4_mixed_source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let rendered = prepared
        .chat_template()
        .context("saved actual GGUF template")?
        .render(
            &[nxrt_model_io::ChatMessage::new("user", "abc")],
            None,
            true,
        )?;
    assert_eq!(rendered, "abc");
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    assert_eq!(primary.tokenize(&rendered)?, vec![0, 1, 3]);
    drop(prepared);
    let mut text_request = request(&[0, 1, 3], 3);
    text_request.prompt = GeneratePrompt::Text(rendered);
    let other_session = other.create_session()?;
    let expected = other.generate_in_session(other_session, text_request.clone())?;
    assert_eq!(expected.token_ids.len(), 3);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            text_request.clone(),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "a cold-path refusal cannot masquerade as cancellation after execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(other.session_token_count(other_session)?, 6);
    let retry = primary.generate_in_session(session, text_request)?;
    assert_eq!(retry.token_ids, expected.token_ids);
    assert_eq!(retry.text, expected.text);
    assert_eq!(primary.session_token_count(session)?, 6);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}

// Public Engine acceptance for independent GDN/QSA/index/rotary dimensions.
#[cfg(unix)]
#[test]
fn qwen4_unequal_prepared_native_engine_readonly_cached_state_and_public_text() -> anyhow::Result<()>
{
    let root = tempfile::tempdir()?;
    let path = root.path().join("original-unequal-source");
    std::fs::write(
        &path,
        qwen4_mixed_fixture::MixedQwen4Fixture::unequal_widths().single_file(),
    )?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let rendered = prepared
        .chat_template()
        .context("actual unequal-source embedded template")?
        .render(
            &[nxrt_model_io::ChatMessage::new("user", "abc")],
            None,
            true,
        )?;
    assert_eq!(rendered, "abc");
    let mut whole = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut chunked = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut text = Engine::from_prepared(prepared, config)?;
    let ids = qwen4_mixed_fixture::UNEQUAL_TOKENS
        .iter()
        .map(|&id| id as u32)
        .collect::<Vec<_>>();
    let all = {
        let native = whole
            .native_decode_session_mut()
            .context("actual unequal Native decoder")?;
        let rows = native.decode(&ids, 0)?;
        rows.iter().flatten().copied().collect::<Vec<_>>()
    };
    assert_eq!(all.len(), ids.len() * 7);
    assert!(all.iter().all(|v| v.is_finite()));
    assert!(
        all.chunks_exact(7)
            .collect::<Vec<_>>()
            .windows(2)
            .any(|r| r[0] != r[1]),
        "nonconstant input-dependent logits"
    );
    let mut observed = Vec::new();
    let mut offset = 0;
    for size in qwen4_mixed_fixture::UNEQUAL_CHUNKS {
        let native = chunked.native_decode_session_mut().unwrap();
        let rows = native.decode(&ids[offset..offset + size], offset)?;
        observed.extend(rows.iter().flatten().copied());
        drop(rows);
        offset += size;
        assert_eq!(native.current_len(), offset);
    }
    assert_eq!(offset, ids.len());
    near(&all, &observed);
    let mut probes = Vec::new();
    for engine in [&mut whole, &mut chunked] {
        let native = engine.native_decode_session_mut().unwrap();
        let rows = native.decode(&[0], ids.len())?;
        probes.push(rows.iter().flatten().copied().collect::<Vec<_>>());
        drop(rows);
        assert_eq!(native.current_len(), ids.len() + 1);
    }
    near(&probes[0], &probes[1]);
    assert_eq!(text.tokenize(&rendered)?, vec![0, 1, 3]);
    let session = text.create_session()?;
    let mut text_request = request(&[0, 1, 3], 2);
    text_request.prompt = GeneratePrompt::Text(rendered);
    let generated = text.generate_in_session(session, text_request)?;
    assert_eq!(generated.token_ids.len(), 2);
    assert_eq!(text.session_token_count(session)?, 5);
    assert_eq!(
        tree(root.path())?,
        before,
        "no source mutation or ONNX/metadata/cache export"
    );
    Ok(())
}
