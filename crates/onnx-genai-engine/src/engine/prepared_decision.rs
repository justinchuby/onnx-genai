//! Bare GGUF decision-model preparation (`ggml-org/Kev-4B-GGUF`, `OpenJev`,
//! `vllm-d3`, `granite-switch`, `pplx-decider`, `lev`) into a sealed single-component
//! non-generative `PreparedWorkflow` compatible with `Engine::decide` and `/v1/systemone`.
use super::prepared_import::hash_compiler_source;
use crate::pipeline::{NativeComponentGraph, PreparedWorkflow};
use anyhow::{Context, ensure};
use onnx_genai_metadata::schema::{DecisionBoolean, DecisionLevels, DecisionPayload};
use onnx_genai_metadata::{
    DecisionBooleanCriteria, DecisionBooleanOrder, DecisionChoices, DecisionConfidence,
    DecisionInputPolicy, DecisionInstructions, DecisionLegend, DecisionOrder, DecisionScore,
    DecisionVariants, InferenceMetadata,
};
use onnx_genai_mobius::gguf::{
    self, ResolvedDecoder,
    decision::{DecisionGgufConfig, DecisionGgufType},
};
use onnx_genai_mobius::models::decision::DecisionHeadSpec;
use onnx_genai_model_io::{TokenizationOptions, Tokenizer};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, num::NonZeroUsize, sync::Arc};

fn encode_single_token(tokenizer: &Tokenizer, text: &str, allow_special: bool) -> Option<i64> {
    if allow_special && let Some(id) = tokenizer.inner().token_to_id(text) {
        return Some(i64::from(id));
    }
    let ids = tokenizer
        .encode_with_options(
            text,
            TokenizationOptions {
                add_special: false,
                ..Default::default()
            },
        )
        .ok()?;
    (ids.len() == 1).then(|| i64::from(ids[0]))
}

struct ResolvedDecisionHead {
    head: DecisionHeadSpec,
    max_options: usize,
    label_texts: Vec<String>,
}

fn resolve_head(
    cfg: &DecisionGgufConfig,
    tokenizer: &Tokenizer,
) -> anyhow::Result<ResolvedDecisionHead> {
    let temperature = cfg.uniform_temperature()?;
    match cfg.decision_type {
        DecisionGgufType::Kev => {
            let marker = encode_single_token(tokenizer, "<|box_end|>", true).context(
                "Kev decision GGUF tokenizer is missing single-token marker '<|box_end|>'",
            )?;
            Ok(ResolvedDecisionHead {
                head: DecisionHeadSpec::KevPointer {
                    marker_token_id: marker,
                    temperature,
                },
                max_options: 255,
                label_texts: Vec::new(),
            })
        }
        DecisionGgufType::OpenJev => {
            let letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
            let mut ids = Vec::with_capacity(letters.len());
            let mut texts = Vec::with_capacity(letters.len());
            for ch in letters.chars() {
                let s = ch.to_string();
                let id = encode_single_token(tokenizer, &s, false).with_context(|| {
                    format!("OpenJev decision label '{ch}' is not a single token in GGUF tokenizer")
                })?;
                ids.push(id);
                texts.push(s);
            }
            let max_options = ids.len();
            Ok(ResolvedDecisionHead {
                head: DecisionHeadSpec::LogitLabels {
                    label_token_ids: ids,
                    temperature,
                },
                max_options,
                label_texts: texts,
            })
        }
        DecisionGgufType::VllmD3 | DecisionGgufType::PplxDecider => {
            let mut codes = Vec::with_capacity(26 + 26 * 26);
            for a in b'A'..=b'Z' {
                codes.push((a as char).to_string());
            }
            for a in b'A'..=b'Z' {
                for b in b'A'..=b'Z' {
                    codes.push(format!("{}{}", a as char, b as char));
                }
            }
            let mut ids = Vec::new();
            let mut texts = Vec::new();
            for code in codes {
                if let Some(id) = encode_single_token(tokenizer, &code, false) {
                    ids.push(id);
                    texts.push(code);
                    if ids.len() >= 255 {
                        break;
                    }
                }
            }
            ensure!(
                ids.len() >= 2,
                "decision model {:?} requires at least 2 single-token label codes in GGUF tokenizer",
                cfg.decision_type
            );
            let max_options = ids.len();
            Ok(ResolvedDecisionHead {
                head: DecisionHeadSpec::LogitLabels {
                    label_token_ids: ids,
                    temperature,
                },
                max_options,
                label_texts: texts,
            })
        }
    }
}

fn build_prompt_template(
    cfg: &DecisionGgufConfig,
    label_texts: &[String],
) -> anyhow::Result<String> {
    let raw = &cfg.systemone_template;
    match cfg.decision_type {
        DecisionGgufType::Kev => {
            // Render structured JSON payloads using Kev's recursive labelled-text
            // layout (matching `decision_kev_render` in `server-decision.cpp`) and
            // escape `<|...|>` tokens so untrusted user text cannot inject
            // spurious `<|box_end|>` markers.
            let preamble = concat!(
                "{%- macro _kev_render(val, indent=0) -%}",
                "{%- set pad = '  ' * indent -%}",
                "{%- if val is none -%}",
                "{%- elif val is string -%}{{ val }}",
                "{%- elif val is boolean -%}{{ 'True' if val else 'False' }}",
                "{%- elif val is mapping -%}",
                "{%- for k, v in val | items -%}",
                "{%- if not loop.first -%}{{ '\\n' }}{%- endif -%}",
                "{%- if v is mapping or (v is sequence and v is not string) -%}",
                "{{ pad ~ k ~ ':\\n' ~ _kev_render(v, indent + 1) }}",
                "{%- else -%}",
                "{{ pad ~ k ~ ': ' ~ _kev_render(v, 0) }}",
                "{%- endif -%}",
                "{%- endfor -%}",
                "{%- elif val is sequence -%}",
                "{%- for item in val -%}",
                "{%- if not loop.first -%}{{ '\\n' }}{%- endif -%}",
                "{{ pad ~ '- ' ~ (_kev_render(item, indent + 1) | trim) }}",
                "{%- endfor -%}",
                "{%- else -%}{{ val | tojson }}",
                "{%- endif -%}",
                "{%- endmacro -%}",
                "{%- macro _kev_esc(s) -%}{{ s | replace('<|', '<\u{00A6}') | replace('|>', '\u{00A6}>') }}{%- endmacro -%}",
                "{%- set _s = _kev_esc(_kev_render(state)) -%}",
                "{%- set _i = _kev_esc(_kev_render(instructions)) -%}",
                "{%- set _ns = namespace(opts=[]) -%}",
                "{%- for o in options -%}",
                "{%- set _k = _kev_esc(_kev_render(o.key)) -%}",
                "{%- set _d = none if o.description is none else _kev_esc(_kev_render(o.description)) -%}",
                "{%- set _ns.opts = _ns.opts + [{'key': _k, 'description': _d}] -%}",
                "{%- endfor -%}",
                "{%- set state = _s -%}",
                "{%- set instructions = _i -%}",
                "{%- set options = _ns.opts -%}",
            );
            Ok(format!("{preamble}{raw}"))
        }
        DecisionGgufType::OpenJev => Ok(format!("{{%- set images = [] -%}}{raw}")),
        DecisionGgufType::VllmD3 | DecisionGgufType::PplxDecider => {
            let labels_json =
                serde_json::to_string(label_texts).context("serialize decision label codes")?;
            let preamble = format!(
                concat!(
                    "{{%- set images = [] -%}}",
                    "{{%- set id = 'decision' -%}}",
                    "{{%- set _labels = {} -%}}",
                    "{{%- set _ns = namespace(opts=[]) -%}}",
                    "{{%- for o in options -%}}",
                    "{{%- set _ns.opts = _ns.opts + [{{'key': o.key, 'description': o.description, 'label': _labels[loop.index0]}}] -%}}",
                    "{{%- endfor -%}}",
                    "{{%- set options = _ns.opts -%}}",
                ),
                labels_json
            );
            Ok(format!("{preamble}{raw}"))
        }
    }
}

fn decision_policy(
    cfg: &DecisionGgufConfig,
    max_options: usize,
) -> (
    DecisionVariants,
    DecisionConfidence,
    DecisionConfidence,
    DecisionScore,
    DecisionInputPolicy,
) {
    let variants = DecisionVariants::Direct;
    let (choice_confidence, score_confidence) = match cfg.decision_type {
        DecisionGgufType::VllmD3 => (
            DecisionConfidence::NormalizedEntropy,
            DecisionConfidence::NormalizedEntropy,
        ),
        _ => (
            DecisionConfidence::UniformMargin,
            DecisionConfidence::ModeDistance,
        ),
    };
    let score = DecisionScore::ExpectedLevel;
    let noul_order = match cfg.decision_type {
        DecisionGgufType::OpenJev => DecisionBooleanOrder::TrueFirst,
        _ => DecisionBooleanOrder::FalseFirst,
    };
    let state = match cfg.decision_type {
        DecisionGgufType::VllmD3 => DecisionPayload::Any,
        _ => DecisionPayload::AnyNonNull,
    };
    let instructions = match cfg.decision_type {
        DecisionGgufType::VllmD3 => DecisionInstructions::Optional {
            default: serde_json::Value::String(String::new()),
            payload: DecisionPayload::Any,
        },
        _ => DecisionInstructions::Required {
            payload: DecisionPayload::AnyNonNull,
        },
    };
    let legend = match cfg.decision_type {
        DecisionGgufType::VllmD3 => DecisionLegend::CanonicalJsonText,
        _ => DecisionLegend::Structured,
    };
    let score_max = NonZeroUsize::new(max_options.clamp(2, 10)).expect("non-zero");
    let policy = DecisionInputPolicy {
        state,
        instructions,
        default_type: None,
        max_questions: None,
        choice: Some(DecisionChoices::Dynamic {
            minimum: NonZeroUsize::new(1).expect("non-zero"),
            order: DecisionOrder::Request,
            descriptions: DecisionPayload::Any,
            nonempty_keys: false,
        }),
        score: Some(DecisionLevels {
            minimum: NonZeroUsize::new(2).expect("non-zero"),
            maximum: score_max,
            descriptions: DecisionPayload::Any,
            legend,
        }),
        noul: Some(DecisionBoolean {
            order: noul_order,
            criteria: DecisionBooleanCriteria::Permissive {
                no_yes_aliases: false,
            },
        }),
    };
    (variants, choice_confidence, score_confidence, score, policy)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_decision_workflow(
    module: &ResolvedDecoder,
    cfg: &DecisionGgufConfig,
    tokenizer: &Tokenizer,
    tokenizer_facts: &onnx_genai_metadata::TokenFacts,
    byte_level: bool,
    limits: onnx_genai_mobius::builder::Limits,
    metadata_bytes_limit: NonZeroUsize,
    root: &std::path::Path,
    keyed_files: Vec<onnx_runtime_session::KeyedWeightFile>,
    mapping: Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>,
    source_bytes: u64,
    options_fingerprint: &str,
    base_hash_inputs: &[[u8; 32]],
) -> anyhow::Result<(
    onnx_runtime_ir::Graph,
    InferenceMetadata,
    PreparedWorkflow,
    [u8; 32],
    usize,
)> {
    let resolved = resolve_head(cfg, tokenizer)?;
    let built = module
        .build_decision(&resolved.head, limits)
        .context("construct prefill-only Native decision graph from admitted GGUF source")?;
    let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
    ensure!(
        tokenizer
            .maximum_token_id()
            .is_some_and(|id| u64::from(id) < built.input_vocab as u64),
        "GGUF decision tokenizer maximum token ID {:?} exceeds embedding rows {}",
        tokenizer.maximum_token_id(),
        built.input_vocab
    );
    let prompt_template = build_prompt_template(cfg, &resolved.label_texts)?;
    let (variants, choice_confidence, score_confidence, score, input_policy) =
        decision_policy(cfg, resolved.max_options);

    let mut workflow_inputs = serde_json::Map::new();
    workflow_inputs.insert(
        "question.ids".into(),
        serde_json::json!({
            "contract": {
                "dtype": "int64",
                "shape": [1, "sequence"],
                "batch_layout": { "kind": "request_aligned", "axis": 0 }
            },
            "role": { "kind": "runtime", "version": "1.0", "role": "prompt_tokens" },
            "source": { "kind": "request" },
            "required": true
        }),
    );
    let mut step_inputs = serde_json::Map::new();
    step_inputs.insert("input_ids".into(), serde_json::json!("question.ids"));
    if built.needs_option_count {
        workflow_inputs.insert(
            "question.option_count".into(),
            serde_json::json!({
                "contract": {
                    "dtype": "int64",
                    "shape": [1],
                    "batch_layout": { "kind": "shared" }
                },
                "role": { "kind": "opaque" },
                "source": { "kind": "application", "name": "option_count" },
                "required": true
            }),
        );
        step_inputs.insert(
            "option_count".into(),
            serde_json::json!("question.option_count"),
        );
    }

    let document = serde_json::json!({
        "schema_version": onnx_genai_metadata::SUPPORTED_SCHEMA_VERSION.to_string(),
        "model": {
            "max_sequence_length": built.max_sequence_length,
            "vocab_size": tokenizer_vocab
        },
        "package": {
            "tokenizer": {
                "vocab_size": tokenizer_vocab,
                "byte_level": byte_level,
                "special_tokens": tokenizer_facts
            }
        },
        "profiles": {
            "decision": {
                "kind": "decision",
                "version": "1",
                "outputs": {
                    "probabilities": "decision.probabilities"
                },
                "decision": {
                    "prompt_template": prompt_template,
                    "input_policy": input_policy,
                    "max_options": resolved.max_options,
                    "variants": variants,
                    "choice_confidence": choice_confidence,
                    "score_confidence": score_confidence,
                    "score": score
                }
            }
        },
        "pipeline": {
            "workflow": {
                "publication_mode": "commit_only",
                "manifest": {},
                "inputs": workflow_inputs,
                "outputs": {
                    "decision.probabilities": {
                        "family": { "kind": "materialized" },
                        "contract": {
                            "dtype": "float32",
                            "shape": ["options"],
                            "batch_layout": { "kind": "shared" }
                        },
                        "role": "tensor",
                        "stage": "pre_adapter"
                    }
                },
                "components": {
                    "decision": {
                        "implementation": { "kind": "graph" }
                    }
                },
                "steps": [
                    {
                        "kind": "invoke",
                        "component": "decision",
                        "inputs": step_inputs,
                        "outputs": {
                            "probabilities": "classified.probabilities"
                        }
                    },
                    {
                        "kind": "emit",
                        "value": "classified.probabilities",
                        "output": "decision.probabilities",
                        "mode": "replace"
                    }
                ]
            }
        }
    });
    let encoded_len = serde_json::to_vec(&document)
        .context("serialize synthesized GGUF decision metadata")?
        .len();
    ensure!(
        encoded_len <= metadata_bytes_limit.get(),
        "synthesized GGUF decision metadata is {encoded_len} bytes, exceeding limit {metadata_bytes_limit}"
    );
    let metadata: InferenceMetadata = serde_json::from_value(document.clone())
        .context("parse synthesized GGUF decision InferenceMetadata")?;
    ensure!(
        onnx_genai_metadata::decision::decision_contract(&metadata)
            .context("validate synthesized GGUF decision workflow contract")?
            .is_some(),
        "synthesized GGUF decision metadata did not produce an active decision contract"
    );
    let directory = onnx_genai_model_io::PipelineModelDirectory {
        root: root.to_path_buf(),
        metadata_path: None,
        spec: metadata
            .pipeline
            .clone()
            .context("synthesized decision metadata lost pipeline workflow")?,
        adapters: None,
        metadata: Some(metadata.clone()),
        preprocessing: None,
        model_paths: BTreeMap::new(),
        tokenizer_assets: onnx_genai_model_io::PipelineTokenizerAssets {
            shared: None,
            per_component: BTreeMap::new(),
        },
    };
    let mut graphs = BTreeMap::new();
    graphs.insert(
        "decision".into(),
        NativeComponentGraph {
            graph: built.graph.clone(),
            weights: keyed_files,
        },
    );

    let mut hash = Sha256::new();
    for (label, bytes) in gguf::compiler_source_inputs()
        .into_iter()
        .chain(onnx_genai_mobius::compiler_source_inputs())
    {
        hash_compiler_source(&mut hash, label, bytes);
    }
    for (label, bytes) in [
        (
            "ir/gguf_functions.rs",
            include_bytes!("../../../onnx-runtime-ir/src/gguf_functions.rs").as_slice(),
        ),
        (
            "model-io/gguf_vocabulary.rs",
            include_bytes!("../../../onnx-genai-model-io/src/gguf_vocabulary.rs"),
        ),
        (
            "model-io/gguf_token_attributes.rs",
            include_bytes!("../../../onnx-genai-model-io/src/gguf_token_attributes.rs"),
        ),
        (
            "model-io/gguf_sentencepiece_asset.rs",
            include_bytes!("../../../onnx-genai-model-io/src/gguf_sentencepiece_asset.rs"),
        ),
        (
            "model-io/gguf_sentencepiece.rs",
            include_bytes!("../../../onnx-genai-model-io/src/gguf_sentencepiece.rs"),
        ),
        (
            "model-io/tokenizer_model.rs",
            include_bytes!("../../../onnx-genai-model-io/src/tokenizer_model.rs"),
        ),
        (
            "engine/prepared_decision.rs",
            include_bytes!("prepared_decision.rs"),
        ),
    ] {
        hash_compiler_source(&mut hash, label, bytes);
    }
    crate::state_identity::part(&mut hash, b"nxrt.direct-gguf-decision.v2");
    crate::state_identity::part(&mut hash, options_fingerprint.as_bytes());
    for digest in base_hash_inputs {
        crate::state_identity::part(&mut hash, digest);
    }
    crate::state_identity::canonical(&mut hash, &document)?;
    let identity: [u8; 32] = hash.finalize().into();

    let workflow = PreparedWorkflow {
        directory,
        graphs,
        tokenizer: tokenizer.clone(),
        mapping,
        source_bytes,
    };
    Ok((
        built.graph,
        metadata,
        workflow,
        identity,
        built.max_sequence_length,
    ))
}

#[cfg(test)]
mod tests {
    use crate::decision::{DecisionInput, DecisionLimits, DecisionQuestion, PreparedDecision};
    use crate::{Engine, EngineConfig, EngineDecodeBackend, ModelLoadControl};
    use onnx_genai_metadata::decision::decision_contract;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    #[allow(dead_code)]
    mod qwen35_src {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../onnx-genai-mobius/tests/support/qwen35_fixture.rs"
        ));
    }

    mod test_wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
        ));
    }

    fn gguf_bool_array(values: &[bool]) -> Vec<u8> {
        let mut out = 7u32.to_le_bytes().to_vec();
        out.extend((values.len() as u64).to_le_bytes());
        out.extend(values.iter().map(|&b| u8::from(b)));
        out
    }

    fn native_cpu_config() -> EngineConfig {
        let mut cfg = crate::fixture_engine_config();
        cfg.decode_backend = EngineDecodeBackend::Native;
        cfg
    }

    fn base_qwen35_facts() -> Vec<test_wire::Fact> {
        let mut facts = vec![(
            "general.architecture".into(),
            8u32,
            test_wire::string("qwen35"),
        )];
        for (name, value) in [
            ("block_count", 5u32),
            ("embedding_length", 16),
            ("context_length", 64),
            ("vocab_size", 7),
            ("feed_forward_length", 20),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 4),
            ("attention.value_length", 4),
            ("rope.dimension_count", 2),
            ("ssm.conv_kernel", 3),
            ("ssm.inner_size", 24),
            ("ssm.state_size", 4),
            ("ssm.time_step_rank", 6),
            ("ssm.group_count", 2),
            ("full_attention_interval", 4),
        ] {
            facts.push((format!("qwen35.{name}"), 4, value.to_le_bytes().to_vec()));
        }
        facts.push((
            "qwen35.attention.layer_norm_rms_epsilon".into(),
            6,
            1e-6f32.to_le_bytes().to_vec(),
        ));
        facts.push((
            "qwen35.rope.freq_base".into(),
            6,
            12345f32.to_le_bytes().to_vec(),
        ));
        facts.push((
            "qwen35.attention.recurrent_layers".into(),
            9,
            gguf_bool_array(&qwen35_src::SCHEDULE),
        ));
        let mut sections = 4u32.to_le_bytes().to_vec();
        sections.extend(4u64.to_le_bytes());
        for v in [1u32, 0, 0, 0] {
            sections.extend(v.to_le_bytes());
        }
        facts.push(("qwen35.rope.dimension_sections".into(), 9, sections));
        facts
    }

    fn build_kev_qwen35_gguf(
        temperature: f32,
    ) -> (Vec<u8>, qwen35_src::Fixture, Vec<f32>, Vec<f32>) {
        let mut fixture = qwen35_src::Fixture::with_kernel(false, false, false, 3);
        fixture.weights.remove("output.weight");
        fixture.wire.retain(|w| w.0 != "output.weight");
        let cls_w: Vec<f32> = (0..8 * 16)
            .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let cls_b: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.05).collect();
        fixture.wire.push((
            "cls.output.weight".into(),
            0,
            vec![8, 16],
            cls_w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
        fixture.wire.push((
            "cls.output.bias".into(),
            0,
            vec![8],
            cls_b.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<|fim_prefix|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|fim_middle|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|box_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<|box_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|fim_suffix|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 6, "content": "[EOS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0,
                    "<|fim_prefix|>": 1,
                    "<|fim_middle|>": 2,
                    "<|box_start|>": 3,
                    "<|box_end|>": 4,
                    "<|fim_suffix|>": 5,
                    "[EOS]": 6
                },
                "unk_token": "[UNK]"
            }
        })
        .to_string();
        let kev_template = "<|fim_prefix|>{{ state }}<|fim_middle|>{{ instructions }}{% for o in options %}<|box_start|>{% if type == 'score' %}{% if o.description %}{{ o.description }}{% endif %}{% else %}{% if type != 'noul' %}{{ o.key }}{% elif o.key == 'true' %}yes{% else %}no{% endif %}{% if o.description %}: {{ o.description }}{% endif %}{% endif %}<|box_end|>{% endfor %}<|fim_suffix|>";
        let mut facts = base_qwen35_facts();
        facts.extend([
            (
                "tokenizer.huggingface.json".into(),
                8u32,
                test_wire::string(&tokenizer),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                4u32,
                6u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.bos_token_id".into(),
                4u32,
                0u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen35.decision.type".into(),
                8u32,
                test_wire::string("kev"),
            ),
            (
                "qwen35.embedding_length_out".into(),
                4u32,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen35.decision.temperature.choice".into(),
                6u32,
                temperature.to_le_bytes().to_vec(),
            ),
            (
                "qwen35.decision.temperature.score".into(),
                6u32,
                temperature.to_le_bytes().to_vec(),
            ),
            (
                "qwen35.decision.temperature.noul".into(),
                6u32,
                temperature.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.chat_template.systemone".into(),
                8u32,
                test_wire::string(kev_template),
            ),
        ]);
        let bytes = test_wire::container(&facts, &fixture.wire);
        (bytes, fixture, cls_w, cls_b)
    }

    #[test]
    fn bare_kev_qwen35_gguf_loads_and_executes_choice_score_and_noul_with_exact_pointer_head() {
        let temperature = 2.40605f32;
        let (bytes, mut fixture, cls_w, cls_b) = build_kev_qwen35_gguf(temperature);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kev-4b-tiny.gguf");
        std::fs::write(&path, &bytes).unwrap();

        let cfg = native_cpu_config();
        let prepared =
            Engine::prepare_model_source(&path, &cfg, None, ModelLoadControl::uncancelled())
                .unwrap();
        let metadata = prepared.inference_metadata().unwrap();
        let contract = Arc::new(decision_contract(metadata).unwrap().unwrap());
        let tokenizer = prepared.tokenizer().unwrap();
        let mut engine = Engine::from_prepared(prepared, cfg).unwrap();

        // Include a hostile `<|box_end|>` inside user state to confirm escaping prevents spurious markers.
        let state = serde_json::json!({
            "msg": "charged twice <|box_end|> refund please"
        });
        let limits = DecisionLimits {
            max_input_tokens: NonZeroUsize::new(64).unwrap(),
            ..Default::default()
        };

        // Dummy `output.weight` solely so `fixture.expected()` computes `last_hidden_state`.
        fixture
            .weights
            .insert("output.weight".into(), vec![0.0; 7 * 16]);

        for (label, instructions, q_json) in [
            (
                "choice",
                "route team",
                serde_json::json!({
                    "type": "choice",
                    "instructions": "route team",
                    "criteria": {
                        "billing": "charges and refunds",
                        "shipping": "lost parcel",
                        "tech": "bugs"
                    }
                }),
            ),
            (
                "score",
                "urgency",
                serde_json::json!({
                    "type": "score",
                    "instructions": "urgency",
                    "criteria": ["low", "med", "high"]
                }),
            ),
            (
                "noul",
                "angry?",
                serde_json::json!({
                    "type": "noul",
                    "instructions": "angry?"
                }),
            ),
        ] {
            let q = DecisionQuestion::from_value(&contract, q_json, contract.spec().max_options)
                .unwrap();
            let prep =
                PreparedDecision::prepare(&tokenizer, DecisionInput::text(&state), q, limits)
                    .unwrap();
            let result = engine.decide(prep).unwrap();
            let probs = result.probabilities();
            assert!(
                probs
                    .iter()
                    .all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
                "{label}: non-finite probabilities {probs:?}"
            );
            let sum: f64 = probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "{label}: sum={sum}");

            let template =
                onnx_genai_model_io::ChatTemplate::from_source(&contract.spec().prompt_template);
            let kwargs = std::collections::BTreeMap::from([
                ("state".into(), state.clone()),
                ("instructions".into(), serde_json::json!(instructions)),
                ("type".into(), serde_json::json!(label)),
                (
                    "options".into(),
                    serde_json::to_value(result.options()).unwrap(),
                ),
                ("variant".into(), serde_json::json!(0)),
                ("image_count".into(), serde_json::json!(0)),
                ("audio_count".into(), serde_json::json!(0)),
                ("media_types".into(), serde_json::json!([])),
                ("spoken_instructions".into(), serde_json::json!(false)),
            ]);
            let rendered = template
                .render_with_limited_kwargs(&[], None, false, None, &kwargs, limits.template)
                .unwrap();
            let ids: Vec<i64> = tokenizer
                .inner()
                .encode(rendered, true)
                .unwrap()
                .get_ids()
                .iter()
                .map(|&id| i64::from(id))
                .collect();
            let positions: Vec<i64> = (0..ids.len() as i64).collect();
            let expected = fixture.expected(&ids, &positions, false);
            let hidden = &expected["last_hidden_state"];
            let seq = ids.len();
            let project = |pos: usize| -> [f32; 8] {
                let h = &hidden[pos * 16..(pos + 1) * 16];
                std::array::from_fn(|o| {
                    let mut acc = cls_b[o];
                    for j in 0..16 {
                        acc += h[j] * cls_w[o * 16 + j];
                    }
                    acc
                })
            };
            let markers: Vec<usize> = ids
                .iter()
                .enumerate()
                .filter_map(|(i, &id)| (id == 4).then_some(i))
                .collect();
            assert_eq!(markers.len(), probs.len(), "{label}: marker count");
            let q_vec = project(seq - 1);
            let mut raw_scores = Vec::with_capacity(markers.len());
            for m in markers {
                let k_vec = project(m);
                let mut dot = 0.0f64;
                for d in 0..4 {
                    dot += f64::from(q_vec[d]) * f64::from(k_vec[4 + d]);
                }
                raw_scores.push(dot / (2.0 * f64::from(temperature)));
            }
            let max_s = raw_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = raw_scores.iter().map(|&s| (s - max_s).exp()).collect();
            let z: f64 = exps.iter().sum();
            let want_probs: Vec<f64> = exps.iter().map(|&e| e / z).collect();
            for (i, (&got, &want)) in probs.iter().zip(&want_probs).enumerate() {
                assert!(
                    (got - want).abs() < 1e-4,
                    "{label} opt[{i}]: got={got}, want={want}"
                );
            }
        }
    }

    #[test]
    fn bare_vllm_d3_qwen35_gguf_loads_and_executes_logit_label_head_against_oracle() {
        let fixture = qwen35_src::Fixture::with_kernel(false, false, false, 3);
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 6, "content": "[EOS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0,
                    "A": 1,
                    "B": 2,
                    "C": 3,
                    "D": 4,
                    "E": 5,
                    "[EOS]": 6
                },
                "unk_token": "[UNK]"
            }
        })
        .to_string();
        let tmpl = "State: {{ state }} Question: {{ instructions }} Options:{% for o in options %} {{ o.label }} {{ o.key }}{% endfor %}";
        let mut facts = base_qwen35_facts();
        facts.extend([
            (
                "tokenizer.huggingface.json".into(),
                8u32,
                test_wire::string(&tokenizer),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                4u32,
                6u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.bos_token_id".into(),
                4u32,
                0u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen35.decision.type".into(),
                8u32,
                test_wire::string("vllm-d3"),
            ),
            (
                "qwen35.decision.temperature.choice".into(),
                6u32,
                1.5f32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.chat_template.systemone".into(),
                8u32,
                test_wire::string(tmpl),
            ),
        ]);
        let bytes = test_wire::container(&facts, &fixture.wire);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vllm-d3-tiny.gguf");
        std::fs::write(&path, &bytes).unwrap();

        let cfg = native_cpu_config();
        let prepared =
            Engine::prepare_model_source(&path, &cfg, None, ModelLoadControl::uncancelled())
                .unwrap();
        let contract = Arc::new(
            decision_contract(prepared.inference_metadata().unwrap())
                .unwrap()
                .unwrap(),
        );
        let tok = prepared.tokenizer().unwrap();
        let mut engine = Engine::from_prepared(prepared, cfg).unwrap();

        let state = serde_json::json!("A B C");
        let limits = DecisionLimits {
            max_input_tokens: NonZeroUsize::new(64).unwrap(),
            ..Default::default()
        };
        let q = DecisionQuestion::from_value(
            &contract,
            serde_json::json!({
                "type": "choice",
                "instructions": "D",
                "criteria": {"x": "A", "y": "B", "z": "C"}
            }),
            contract.spec().max_options,
        )
        .unwrap();
        let prep = PreparedDecision::prepare(&tok, DecisionInput::text(&state), q, limits).unwrap();
        let result = engine.decide(prep).unwrap();
        let probs = result.probabilities();
        assert_eq!(probs.len(), 3);

        let prompt = "State: A B C Question: D Options: A x B y C z";
        let ids: Vec<i64> = tok
            .inner()
            .encode(prompt, true)
            .unwrap()
            .get_ids()
            .iter()
            .map(|&id| i64::from(id))
            .collect();
        let positions: Vec<i64> = (0..ids.len() as i64).collect();
        let expected = fixture.expected(&ids, &positions, false);
        let logits = &expected["logits"][(ids.len() - 1) * 7..ids.len() * 7];
        let raw = [
            f64::from(logits[1]) / 1.5,
            f64::from(logits[2]) / 1.5,
            f64::from(logits[3]) / 1.5,
        ];
        let max_s = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = raw.iter().map(|&s| (s - max_s).exp()).collect();
        let z: f64 = exps.iter().sum();
        for (i, (&got, &e)) in probs.iter().zip(&exps).enumerate() {
            let want = e / z;
            assert!(
                (got - want).abs() < 1e-4,
                "vllm-d3 opt[{i}]: got={got}, want={want}"
            );
        }
    }
}
