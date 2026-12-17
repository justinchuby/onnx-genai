//! Bare GGUF non-causal encoder / embedding model preparation (`bert`,
//! `modern-bert`, `nomic-bert`, `nomic-bert-moe`, `neo-bert`, `jina-bert-v2`,
//! `jina-bert-v3`, `eurobert`, `gemma-embedding`, `gemma-embedding2`,
//! `llama-embed`, `t5encoder`, `t5`) into a sealed single-component
//! `PreparedWorkflow` compatible with `Engine::embed` and `/v1/embeddings`.
use super::prepared_import::hash_compiler_source;
use crate::pipeline::{NativeComponentGraph, PreparedWorkflow};
use anyhow::{Context, ensure};
use onnx_genai_metadata::InferenceMetadata;
use onnx_genai_mobius::gguf::{self, ResolvedDecoder};
use onnx_genai_mobius::models::encoder::EncoderPooling;
use onnx_genai_model_io::Tokenizer;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, num::NonZeroUsize, sync::Arc};

fn pooling_wire(pooling: EncoderPooling) -> anyhow::Result<&'static str> {
    match pooling {
        EncoderPooling::Mean => Ok("mean"),
        EncoderPooling::Cls => Ok("cls"),
        EncoderPooling::LastToken => Ok("last_token"),
        EncoderPooling::Rank => anyhow::bail!(
            "GGUF declares pooling_type=RANK (reranker classifier head), which cannot be silently served as mean embeddings; load it through a reranking/classification workflow"
        ),
        EncoderPooling::None => anyhow::bail!(
            "GGUF declares pooling_type=NONE (unpooled per-token embeddings); select a model with mean/cls/last pooling for Engine::embed"
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_embedding_workflow(
    module: &ResolvedDecoder,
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
    let built = module
        .build_encoder(limits)
        .context("construct Native non-causal encoder graph from admitted GGUF source")?;
    let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
    ensure!(
        tokenizer
            .maximum_token_id()
            .is_some_and(|id| u64::from(id) < built.input_vocab as u64),
        "GGUF encoder tokenizer maximum token ID {:?} exceeds embedding rows {}",
        tokenizer.maximum_token_id(),
        built.input_vocab
    );
    let output_dim = i64::try_from(built.output_dim)
        .context("encoder output feature dimension exceeds INT64")?;
    let pooling = pooling_wire(built.pooling)?;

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
            "embedding": {
                "kind": "embedding",
                "version": "1",
                "outputs": {
                    "embedding": "encoder.embeddings"
                },
                "pooling": {
                    "kind": pooling,
                    "axis": 1,
                    "normalize": true
                }
            }
        },
        "pipeline": {
            "workflow": {
                "publication_mode": "commit_only",
                "manifest": {},
                "inputs": {
                    "prompt.ids": {
                        "contract": {
                            "dtype": "int64",
                            "shape": [1, "sequence"],
                            "batch_layout": { "kind": "request_aligned", "axis": 0 }
                        },
                        "role": { "kind": "runtime", "version": "1.0", "role": "prompt_tokens" },
                        "source": { "kind": "request" },
                        "required": true
                    }
                },
                "outputs": {
                    "encoder.embeddings": {
                        "family": { "kind": "materialized" },
                        "contract": {
                            "dtype": "float32",
                            "shape": [1, "sequence", output_dim],
                            "batch_layout": { "kind": "request_aligned", "axis": 0 }
                        },
                        "role": "tensor",
                        "stage": "pre_adapter"
                    }
                },
                "components": {
                    "encoder": {
                        "implementation": { "kind": "graph" }
                    }
                },
                "steps": [
                    {
                        "kind": "invoke",
                        "component": "encoder",
                        "inputs": {
                            "input_ids": "prompt.ids"
                        },
                        "outputs": {
                            built.output_name.clone(): "encoded.hidden"
                        }
                    },
                    {
                        "kind": "emit",
                        "value": "encoded.hidden",
                        "output": "encoder.embeddings",
                        "mode": "replace"
                    }
                ]
            }
        }
    });

    let encoded_len = serde_json::to_vec(&document)
        .context("serialize synthesized GGUF embedding metadata")?
        .len();
    ensure!(
        encoded_len <= metadata_bytes_limit.get(),
        "synthesized GGUF embedding metadata is {encoded_len} bytes, exceeding limit {metadata_bytes_limit}"
    );
    let metadata: InferenceMetadata = serde_json::from_value(document.clone())
        .context("parse synthesized GGUF embedding InferenceMetadata")?;
    ensure!(
        onnx_genai_metadata::task_profiles::embedding_contract(&metadata)
            .context("validate synthesized GGUF embedding workflow contract")?
            .is_some(),
        "synthesized GGUF embedding metadata did not produce an active embedding contract"
    );
    let directory = onnx_genai_model_io::PipelineModelDirectory {
        root: root.to_path_buf(),
        metadata_path: None,
        spec: metadata
            .pipeline
            .clone()
            .context("synthesized embedding metadata lost pipeline workflow")?,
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
        "encoder".into(),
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
            "engine/prepared_embedding.rs",
            include_bytes!("prepared_embedding.rs"),
        ),
    ] {
        hash_compiler_source(&mut hash, label, bytes);
    }
    crate::state_identity::part(&mut hash, b"nxrt.direct-gguf-embedding.v1");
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
    use crate::{Engine, EngineConfig, EngineDecodeBackend, ModelLoadControl};
    use onnx_genai_metadata::task_profiles::embedding_contract;

    fn write_tiny_bert_gguf(dir: &std::path::Path) -> std::path::PathBuf {
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn kv_str(k: &str, v: &str) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut b, v);
            b
        }
        fn kv_u32(k: &str, v: u32) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            b
        }
        fn kv_f32(k: &str, v: f32) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            b
        }
        fn kv_str_arr(k: &str, items: &[&str]) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for s in items {
                push_str(&mut b, s);
            }
            b
        }
        fn kv_i32_arr(k: &str, items: &[i32]) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for &x in items {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        }
        let (h, ff, vocab) = (8usize, 16usize, 7usize);
        // Real GGUF WordPiece layout: `▁` prefix for word starts, no `##` on continuations.
        let tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "▁hello", "▁wor", "ld"];
        let token_types = [3, 2, 3, 3, 1, 1, 1];
        let kvs = vec![
            kv_str("general.architecture", "bert"),
            kv_str("general.name", "tiny-bert-embed"),
            kv_u32("general.file_type", 0),
            kv_u32("bert.context_length", 16),
            kv_u32("bert.embedding_length", h as u32),
            kv_u32("bert.feed_forward_length", ff as u32),
            kv_u32("bert.block_count", 1),
            kv_u32("bert.attention.head_count", 2),
            kv_f32("bert.attention.layer_norm_epsilon", 1e-5),
            kv_u32("bert.pooling_type", 1),
            kv_str("tokenizer.ggml.model", "bert"),
            kv_str_arr("tokenizer.ggml.tokens", &tokens),
            kv_i32_arr("tokenizer.ggml.token_type", &token_types),
            kv_u32("tokenizer.ggml.bos_token_id", 2),
            kv_u32("tokenizer.ggml.seperator_token_id", 3),
            kv_u32("tokenizer.ggml.eos_token_id", 3),
            kv_u32("tokenizer.ggml.unknown_token_id", 1),
            kv_u32("tokenizer.ggml.padding_token_id", 0),
        ];
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 17 + seed * 13) % 19) as f32 - 9.0) * 0.05)
                .collect()
        };
        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd.weight",
                vec![h as u64, vocab as u64],
                fill(vocab * h, 1),
            ),
            ("token_types.weight", vec![h as u64, 2], fill(2 * h, 2)),
            ("position_embd.weight", vec![h as u64, 16], fill(16 * h, 3)),
            ("token_embd_norm.weight", vec![h as u64], vec![1.0; h]),
            ("token_embd_norm.bias", vec![h as u64], vec![0.0; h]),
            (
                "blk.0.attn_q.weight",
                vec![h as u64, h as u64],
                fill(h * h, 4),
            ),
            (
                "blk.0.attn_k.weight",
                vec![h as u64, h as u64],
                fill(h * h, 5),
            ),
            (
                "blk.0.attn_v.weight",
                vec![h as u64, h as u64],
                fill(h * h, 6),
            ),
            (
                "blk.0.attn_output.weight",
                vec![h as u64, h as u64],
                fill(h * h, 7),
            ),
            (
                "blk.0.attn_output_norm.weight",
                vec![h as u64],
                vec![1.0; h],
            ),
            ("blk.0.attn_output_norm.bias", vec![h as u64], vec![0.0; h]),
            (
                "blk.0.ffn_up.weight",
                vec![h as u64, ff as u64],
                fill(ff * h, 8),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![ff as u64, h as u64],
                fill(h * ff, 9),
            ),
            (
                "blk.0.layer_output_norm.weight",
                vec![h as u64],
                vec![1.0; h],
            ),
            ("blk.0.layer_output_norm.bias", vec![h as u64], vec![0.0; h]),
        ];
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in &kvs {
            out.extend_from_slice(kv);
        }
        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&offset.to_le_bytes());
            let byte_len = (data.len() * 4) as u64;
            offset += byte_len.div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, data) in &tensors {
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        let path = dir.join("tiny-bert.gguf");
        std::fs::write(&path, &out).unwrap();
        path
    }

    #[test]
    fn bare_bert_gguf_loads_and_runs_engine_embed() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_tiny_bert_gguf(dir.path());
        let mut config = EngineConfig::default();
        config.decode_backend = EngineDecodeBackend::Native;
        config.native_device = Some(crate::NativeDecodeDevice::Cpu);
        let prepared =
            Engine::prepare_model_source(&path, &config, None, ModelLoadControl::default())
                .expect("prepare bare BERT GGUF");
        let mut engine = Engine::from_prepared(prepared, config).expect("load bare BERT GGUF");
        assert!(
            embedding_contract(engine.metadata())
                .expect("embedding contract")
                .is_some()
        );
        let ids = engine.tokenize("Hello world").expect("tokenize BERT text");
        assert_eq!(
            ids,
            vec![2, 4, 5, 6, 3],
            "expected [CLS] hello wor ##ld [SEP]"
        );
        let vec = engine
            .embed_text("Hello world")
            .expect("Engine::embed_text");
        assert_eq!(vec.len(), 8);
        assert!(vec.iter().all(|v| v.is_finite()));
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "expected unit L2 norm, got {norm}"
        );
    }
}
