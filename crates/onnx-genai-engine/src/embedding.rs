//! Single-pass hidden-state embedding inference and pooling.

use crate::decode::{DecodeState, run_decode_step};
use crate::{Engine, TokenId};
use anyhow::Context;
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Value;
use onnx_genai_ort::Session;

/// Pooling strategy applied to per-token hidden states.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EmbeddingPooling {
    /// Average every token position in the input sequence.
    #[default]
    Mean,
    /// Use the final token position's hidden state.
    LastToken,
    /// First sequence position.
    Cls,
    /// Maximum of each feature over sequence positions.
    Max,
}

/// Options controlling hidden-state embedding extraction.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EmbeddingOptions {
    /// How per-token hidden states are reduced to one vector.
    pub pooling: EmbeddingPooling,
    /// Whether to L2-normalize the pooled vector.
    pub normalize: bool,
    /// Explicit hidden-state output name, or `None` to auto-detect it.
    pub hidden_state_output: Option<String>,
    /// Explicit adapter composition; an empty row selects the base model.
    pub adapter_selection: Option<crate::AdapterSelection>,
}

impl Engine {
    /// Produce a mean-pooled embedding without normalization.
    pub fn embed(&mut self, input_ids: &[TokenId]) -> anyhow::Result<Vec<f32>> {
        self.embed_with_options(input_ids, EmbeddingOptions::default())
    }

    /// Tokenize `text` with the model's tokenizer, then produce a mean-pooled
    /// embedding without normalization.
    pub fn embed_text(&mut self, text: &str) -> anyhow::Result<Vec<f32>> {
        self.embed_text_with_options(text, EmbeddingOptions::default())
    }

    /// Tokenize `text` with the model's tokenizer, then produce a pooled
    /// embedding from the model's per-token hidden-state output.
    pub fn embed_text_with_options(
        &mut self,
        text: &str,
        options: EmbeddingOptions,
    ) -> anyhow::Result<Vec<f32>> {
        let input_ids = self.tokenize(text)?;
        self.embed_with_options(&input_ids, options)
    }

    /// Produce a pooled embedding from the model's per-token hidden-state output.
    pub fn embed_with_options(
        &mut self,
        input_ids: &[TokenId],
        options: EmbeddingOptions,
    ) -> anyhow::Result<Vec<f32>> {
        let _phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Prompt);
        if input_ids.is_empty() {
            anyhow::bail!("embedding input must contain at least one token");
        }

        let generation_options = crate::GenerateOptions {
            adapter_selection: options.adapter_selection.clone(),
            max_new_tokens: 1,
            ..Default::default()
        };
        if let Some(contract) =
            onnx_genai_metadata::task_profiles::embedding_contract(self.metadata())?
        {
            anyhow::ensure!(
                options
                    .adapter_selection
                    .as_ref()
                    .is_none_or(|selection| selection.rows.iter().all(Vec::is_empty))
                    || self.embedding_adapter_service()?.is_some(),
                "this embedding workflow has no admitted adapter service; declare an adapter-aware workflow or omit adapter_selection"
            );
            anyhow::ensure!(
                options
                    .hidden_state_output
                    .as_ref()
                    .is_none_or(|name| name == &contract.output),
                "hidden_state_output must name the declared embedding output '{}'; change the profile to select a different output",
                contract.output
            );
            if let Some(limit) = self.effective_max_context(&generation_options) {
                anyhow::ensure!(
                    input_ids.len() <= limit,
                    "embedding has {} input tokens, exceeding model context {limit}; shorten the input",
                    input_ids.len()
                );
            }
            let outputs = self
                .run_pipeline_outputs(crate::PipelineGenerateRequest::new(
                    crate::GenerateRequest {
                        prompt: crate::GeneratePrompt::TokenIds(input_ids.to_vec()),
                        options: generation_options,
                    },
                ))
                .context("embedding workflow execution failed")?;
            let value=outputs.aggregate(&contract.output).with_context(||format!("embedding workflow did not emit declared output '{}'; emit one aggregate tensor",contract.output))?;
            let shape = value.shape();
            let (positions, features, pooling, normalize) = if let Some(pooling) = contract.pooling
            {
                anyhow::ensure!(
                    (2..=3).contains(&shape.len()) && (shape.len() != 3 || shape[0] == 1),
                    "embedding output '{}' must contain one sequence batch row, got {shape:?}",
                    contract.output
                );
                let kind = match pooling.kind {
                    onnx_genai_metadata::PoolingKind::Mean => EmbeddingPooling::Mean,
                    onnx_genai_metadata::PoolingKind::Max => EmbeddingPooling::Max,
                    onnx_genai_metadata::PoolingKind::Cls => EmbeddingPooling::Cls,
                    onnx_genai_metadata::PoolingKind::LastToken => EmbeddingPooling::LastToken,
                };
                (
                    usize::try_from(shape[shape.len() - 2])?,
                    usize::try_from(shape[shape.len() - 1])?,
                    kind,
                    pooling.normalize || options.normalize,
                )
            } else {
                anyhow::ensure!(
                    (1..=2).contains(&shape.len()) && (shape.len() != 2 || shape[0] == 1),
                    "embedding output '{}' must contain one final vector, got {shape:?}",
                    contract.output
                );
                (
                    1,
                    usize::try_from(shape[shape.len() - 1])?,
                    EmbeddingPooling::Mean,
                    options.normalize,
                )
            };
            let copied = if value.dtype() == DataType::Float32 {
                0
            } else {
                value.numel()
            };
            let bytes=copied.checked_add(features).and_then(|n|n.checked_mul(4)).context("embedding conversion/pooling allocation size overflow; reduce the output shape")?;
            let holder = crate::engine::memory_plan::Holder::Activations;
            let _staging = onnx_runtime_memory_governor::MemoryGovernor::reserve(
                self.governor.memory(),
                onnx_runtime_memory_api::Tier::Host,
                u64::try_from(bytes)?,
                holder.role(),
                holder.id(),
            )
            .context("reserve host memory for embedding conversion and pooling")?;
            let data = if value.dtype() == DataType::Float32 {
                std::borrow::Cow::Borrowed(value.as_slice_f32().with_context(||format!("embedding output '{}' must be host-readable; declare an explicit host output boundary",contract.output))?)
            } else {
                std::borrow::Cow::Owned(value.to_vec_f32_lossy().with_context(||format!("embedding output '{}' must be host-readable float16/bfloat16; declare an explicit host output boundary",contract.output))?)
            };
            return pool_hidden_states(&data, positions, features, pooling, normalize);
        }
        self.validate_adapter_request(&generation_options)?;
        anyhow::ensure!(
            options
                .adapter_selection
                .as_ref()
                .is_none_or(|selection| selection.rows.iter().all(Vec::is_empty)),
            "adapter-aware embeddings require an embedding v1 workflow profile; declare profiles.<name>.outputs.embedding instead of bypassing the adapter workflow"
        );

        #[cfg(feature = "native-backend")]
        if self.decode_backend == crate::EngineDecodeBackend::Native {
            let native = self.native_session.as_mut().context("native embedding extraction requires a declared decoder component with a hidden-state output")?;
            let (shape, data, name) = native
                .embedding_hidden_sequence(input_ids, options.hidden_state_output.as_deref())?;
            let shape = shape
                .into_iter()
                .map(i64::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            let hidden = validate_hidden_sequence(data, &shape, &name, input_ids.len())?;
            return pool_hidden_states(
                &hidden.data,
                hidden.positions,
                hidden.hidden_size,
                options.pooling,
                options.normalize,
            );
        }

        let session = self
            .session
            .as_deref()
            .context("embeddings are not supported by the native decoder backend")?;
        let io = self.metadata.decoder_io();
        let mut decode_state = DecodeState::new_with_io(session, io)
            .context("failed to initialize embedding model inputs")?;
        // Prefer the caller's explicit request, then the declared hidden-output role.
        let declared_hidden = options
            .hidden_state_output
            .as_deref()
            .or(decode_state.io.hidden_output.as_deref());
        let hidden_output = resolve_hidden_state_output(session, declared_hidden)?.to_string();
        let outputs = run_decode_step(session, &mut decode_state, input_ids, 0)
            .context("embedding model forward pass failed")?;
        let hidden = extract_hidden_sequence(session, &outputs, &hidden_output, input_ids.len())?;
        pool_hidden_states(
            &hidden.data,
            hidden.positions,
            hidden.hidden_size,
            options.pooling,
            options.normalize,
        )
    }
}

struct HiddenSequence {
    data: Vec<f32>,
    positions: usize,
    hidden_size: usize,
}

fn resolve_hidden_state_output<'a>(
    session: &'a Session,
    requested: Option<&str>,
) -> anyhow::Result<&'a str> {
    if let Some(requested) = requested {
        let output = session
            .outputs()
            .iter()
            .find(|output| output.name == requested)
            .with_context(|| {
                format!(
                    "model does not expose requested hidden-state output '{requested}'; available outputs: {:?}",
                    session.output_names()
                )
            })?;
        validate_hidden_output(output)?;
        return Ok(&output.name);
    }

    anyhow::bail!(
        "model does not expose a usable per-token hidden-state output; set hidden_output or EmbeddingOptions::hidden_state_output (available outputs: {:?})",
        session.output_names()
    )
}

fn validate_hidden_output(output: &onnx_genai_model_io::TensorInfo) -> anyhow::Result<()> {
    if !matches!(output.dtype, DataType::Float32 | DataType::Float16) {
        anyhow::bail!(
            "hidden-state output '{}' must be Float32 or Float16, got {:?}",
            output.name,
            output.dtype
        );
    }
    if !matches!(output.shape.len(), 1..=3) {
        anyhow::bail!(
            "hidden-state output '{}' must have rank 1, 2, or 3, got shape {:?}",
            output.name,
            output.shape
        );
    }
    Ok(())
}

fn extract_hidden_sequence(
    session: &Session,
    outputs: &[Value],
    output_name: &str,
    input_len: usize,
) -> anyhow::Result<HiddenSequence> {
    let index = session
        .output_names()
        .iter()
        .position(|name| name == output_name)
        .with_context(|| format!("model did not return hidden-state output '{output_name}'"))?;
    let value = outputs
        .get(index)
        .context("hidden-state output index was out of range")?;
    let shape = value.shape();
    let data = value
        .to_vec_f32_lossy()
        .map_err(|error| anyhow::anyhow!("failed to read hidden-state output: {error}"))?;

    validate_hidden_sequence(data, shape, output_name, input_len)
}

fn validate_hidden_sequence(
    data: Vec<f32>,
    shape: &[i64],
    output_name: &str,
    input_len: usize,
) -> anyhow::Result<HiddenSequence> {
    let (positions, hidden_size) = match shape {
        [hidden] if input_len == 1 && *hidden > 0 => (1, *hidden as usize),
        [positions, hidden] if *positions == input_len as i64 && *positions > 0 && *hidden > 0 => {
            (*positions as usize, *hidden as usize)
        }
        [batch, positions, hidden]
            if *batch == 1 && *positions == input_len as i64 && *positions > 0 && *hidden > 0 =>
        {
            (*positions as usize, *hidden as usize)
        }
        other => anyhow::bail!(
            "hidden-state output '{output_name}' must contain one row per input token; input length is {input_len}, output shape is {other:?}"
        ),
    };
    if data.len() != positions * hidden_size {
        anyhow::bail!(
            "hidden-state output '{output_name}' contains {} values, expected {} positions * {} hidden dimensions",
            data.len(),
            positions,
            hidden_size
        );
    }
    Ok(HiddenSequence {
        data,
        positions,
        hidden_size,
    })
}

fn pool_hidden_states(
    hidden: &[f32],
    positions: usize,
    hidden_size: usize,
    pooling: EmbeddingPooling,
    normalize: bool,
) -> anyhow::Result<Vec<f32>> {
    if positions == 0
        || hidden_size == 0
        || positions.checked_mul(hidden_size) != Some(hidden.len())
    {
        anyhow::bail!(
            "invalid hidden-state matrix: {} values for {positions} positions and hidden size {hidden_size}",
            hidden.len()
        );
    }

    anyhow::ensure!(
        hidden.iter().all(|value| value.is_finite()),
        "embedding hidden-state matrix contains non-finite values; inspect model weights and upstream workflow outputs"
    );
    let mut pooled = match pooling {
        EmbeddingPooling::Mean => {
            let mut pooled = vec![0.0f32; hidden_size];
            for row in hidden.chunks_exact(hidden_size) {
                for (pooled, value) in pooled.iter_mut().zip(row) {
                    *pooled += value;
                }
            }
            let scale = 1.0 / positions as f32;
            for value in &mut pooled {
                *value *= scale;
            }
            pooled
        }
        EmbeddingPooling::LastToken => hidden[(positions - 1) * hidden_size..].to_vec(),
        EmbeddingPooling::Cls => hidden[..hidden_size].to_vec(),
        EmbeddingPooling::Max => {
            let mut pooled = hidden[..hidden_size].to_vec();
            for row in hidden[hidden_size..].chunks_exact(hidden_size) {
                for (value, next) in pooled.iter_mut().zip(row) {
                    *value = value.max(*next);
                }
            }
            pooled
        }
    };

    anyhow::ensure!(
        pooled.iter().all(|value| value.is_finite()),
        "embedding pooling produced non-finite values; reduce activation magnitudes or perform stable pooling in the workflow"
    );
    if normalize {
        let norm = pooled
            .iter()
            .map(|&value| f64::from(value) * f64::from(value))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            let inverse = (1.0 / norm) as f32;
            for value in &mut pooled {
                *value *= inverse;
            }
        }
    }
    Ok(pooled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngineConfig;
    use onnx_genai_ort::SessionOptions;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, MutexGuard};

    fn model_test_lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn fixture(name: &str) -> anyhow::Result<PathBuf> {
        Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(name)
            .canonicalize()?)
    }

    fn engine(name: &str) -> anyhow::Result<Engine> {
        Engine::from_dir_with_session_options(
            &fixture(name)?,
            crate::fixture_engine_config(),
            SessionOptions::default().with_intra_op_threads(1),
        )
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "embedding[{index}] was {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn pooling_refuses_nonfinite_matrices_and_arithmetic_overflow() {
        assert!(
            pool_hidden_states(&[f32::NAN], 1, 1, EmbeddingPooling::Max, false)
                .unwrap_err()
                .to_string()
                .contains("non-finite")
        );
        assert!(
            pool_hidden_states(&[f32::MAX, f32::MAX], 2, 1, EmbeddingPooling::Mean, false)
                .unwrap_err()
                .to_string()
                .contains("pooling")
        );
    }

    #[test]
    fn pools_synthetic_hidden_states_exactly() -> anyhow::Result<()> {
        let hidden = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0];
        assert_eq!(
            pool_hidden_states(&hidden, 2, 3, EmbeddingPooling::Mean, false)?,
            vec![3.0, 5.0, 8.0]
        );
        assert_eq!(
            pool_hidden_states(&hidden, 2, 3, EmbeddingPooling::LastToken, false)?,
            vec![5.0, 8.0, 13.0]
        );
        assert_eq!(
            pool_hidden_states(&hidden, 2, 3, EmbeddingPooling::Cls, false)?,
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            pool_hidden_states(&hidden, 2, 3, EmbeddingPooling::Max, false)?,
            vec![5.0, 8.0, 13.0]
        );
        assert_close(
            &pool_hidden_states(&hidden, 2, 3, EmbeddingPooling::LastToken, true)?,
            &[
                5.0 / 258.0f32.sqrt(),
                8.0 / 258.0f32.sqrt(),
                13.0 / 258.0f32.sqrt(),
            ],
        );
        Ok(())
    }

    #[test]
    fn pools_fixture_hidden_states_with_mean_last_and_normalization() -> anyhow::Result<()> {
        let _guard = model_test_lock();
        let mut engine = Engine::from_dir(
            &fixture("tiny-mtp-full")?,
            EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Ort,
                ..Default::default()
            },
        )?;
        let input_ids = [2, 4, 3];
        let session = engine.session.as_deref().expect("ORT test engine");
        let io = engine
            .metadata
            .decoder_io()
            .cloned()
            .expect("fixture declares a decode ABI");
        let output_name =
            resolve_hidden_state_output(session, io.hidden_output.as_deref())?.to_string();
        let mut decode_state = DecodeState::new_with_io(session, Some(&io))?;
        let outputs = run_decode_step(session, &mut decode_state, &input_ids, 0)?;
        let hidden = extract_hidden_sequence(session, &outputs, &output_name, input_ids.len())?;

        let mut expected_mean = vec![0.0f32; hidden.hidden_size];
        for row in hidden.data.chunks_exact(hidden.hidden_size) {
            for (mean, value) in expected_mean.iter_mut().zip(row) {
                *mean += value;
            }
        }
        for value in &mut expected_mean {
            *value /= hidden.positions as f32;
        }
        let expected_last = hidden.data[(hidden.positions - 1) * hidden.hidden_size..].to_vec();

        let mean = engine.embed_with_options(
            &input_ids,
            EmbeddingOptions {
                pooling: EmbeddingPooling::Mean,
                ..Default::default()
            },
        )?;
        let last = engine.embed_with_options(
            &input_ids,
            EmbeddingOptions {
                pooling: EmbeddingPooling::LastToken,
                ..Default::default()
            },
        )?;
        assert_close(&mean, &expected_mean);
        assert_close(&last, &expected_last);

        #[cfg(feature = "native-backend")]
        {
            let mut native = Engine::from_dir(&fixture("tiny-mtp-full")?, EngineConfig::default())?;
            assert_eq!(native.decode_backend, crate::EngineDecodeBackend::Native);
            assert!(native.session.is_none());
            assert!(native.native_session.is_some());
            for (pooling, expected) in [
                (EmbeddingPooling::Mean, &expected_mean),
                (EmbeddingPooling::LastToken, &expected_last),
            ] {
                let actual = native.embed_with_options(
                    &input_ids,
                    EmbeddingOptions {
                        pooling,
                        ..Default::default()
                    },
                )?;
                assert_close(&actual, expected);
            }
        }

        let normalized = engine.embed_with_options(
            &input_ids,
            EmbeddingOptions {
                pooling: EmbeddingPooling::Mean,
                normalize: true,
                hidden_state_output: None,
                ..Default::default()
            },
        )?;
        let norm = normalized
            .iter()
            .map(|&value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() <= f32::EPSILON * 4.0, "{norm}");
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_embedding_does_not_change_live_conversation() -> anyhow::Result<()> {
        use crate::{GeneratePrompt, GenerateRequest};
        let _guard = model_test_lock();
        let mut actual = engine("tiny-mtp-full")?;
        let mut control = engine("tiny-mtp-full")?;
        let actual_session = actual.create_session()?;
        let control_session = control.create_session()?;
        for (turn, tokens) in [vec![2, 4, 3], vec![5, 7]].into_iter().enumerate() {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens));
            request.options.max_new_tokens = 2;
            request.options.temperature = 0.0;
            request.options.stop_on_eos = false;
            if turn == 1 {
                actual.embed(&[2, 8, 4, 3])?;
            }
            let result = actual.generate_in_session(actual_session, request.clone())?;
            let expected = control.generate_in_session(control_session, request)?;
            assert_eq!(result.token_ids, expected.token_ids);
            assert_eq!(
                actual.session_token_count(actual_session)?,
                control.session_token_count(control_session)?
            );
        }
        Ok(())
    }

    #[test]
    fn logits_only_model_returns_a_clear_capability_error() -> anyhow::Result<()> {
        let _guard = model_test_lock();
        let mut engine = engine("tiny-llm")?;
        let error = engine.embed(&[2, 4, 3]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not expose a usable per-token hidden-state output"),
            "{error:#}"
        );
        Ok(())
    }

    #[test]
    fn rejects_empty_embedding_input() -> anyhow::Result<()> {
        let _guard = model_test_lock();
        let mut engine = engine("tiny-mtp-full")?;
        assert_eq!(
            engine.embed(&[]).unwrap_err().to_string(),
            "embedding input must contain at least one token"
        );
        Ok(())
    }

    #[test]
    fn tokenize_round_trips_and_matches_internal_path() -> anyhow::Result<()> {
        let _guard = model_test_lock();
        let engine = engine("tiny-mtp-full")?;
        let ids = engine.tokenize("hello world")?;
        assert!(!ids.is_empty(), "tokenizer produced no ids");
        // The public seam must agree with the tokenizer path the engine owns.
        let expected = engine.require_tokenizer()?.encode("hello world")?;
        assert_eq!(ids, expected);
        Ok(())
    }

    #[test]
    fn embed_text_agrees_with_tokenize_then_embed() -> anyhow::Result<()> {
        let _guard = model_test_lock();
        let mut engine = engine("tiny-mtp-full")?;
        let text = "hello world";
        let ids = engine.tokenize(text)?;

        let options = EmbeddingOptions {
            pooling: EmbeddingPooling::Mean,
            normalize: true,
            hidden_state_output: None,
            ..Default::default()
        };
        let via_ids = engine.embed_with_options(&ids, options.clone())?;
        let via_text = engine.embed_text_with_options(text, options)?;
        assert_close(&via_text, &via_ids);

        let default_via_ids = engine.embed(&ids)?;
        let default_via_text = engine.embed_text(text)?;
        assert_close(&default_via_text, &default_via_ids);
        Ok(())
    }
}
