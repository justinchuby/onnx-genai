//! One actual workflow per authored joint/packed set; answers publish as a batch.
use super::set_layout::SetLayout;
use super::*;
use crate::{GenerationBoundary, GenerationControl};
use onnx_genai_metadata::DecisionSetMediaOrder;
use onnx_genai_ort::OrtValueExt as _;
use std::sync::Arc;
mod recipe;

pub struct DecisionBatchQuestion {
    pub question: DecisionQuestion,
    pub spoken: Option<Arc<[u8]>>,
}
pub struct DecisionBatchRequest {
    pub state: serde_json::Value,
    pub media: Vec<DecisionMedia>,
    pub questions: Vec<DecisionBatchQuestion>,
    pub limits: DecisionLimits,
}
/// The batch owns every answer. Usage is counted once per actual set.
pub struct DecisionBatchResult {
    answers: Vec<DecisionResult>,
    prompt_tokens: usize,
}
pub struct DecisionBatchAnswer<'a>(&'a DecisionResult);
impl DecisionBatchResult {
    pub fn answers(&self) -> impl ExactSizeIterator<Item = DecisionBatchAnswer<'_>> {
        self.answers.iter().map(DecisionBatchAnswer)
    }
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }
}
impl<'a> DecisionBatchAnswer<'a> {
    pub fn answer(&self) -> &'a DecisionAnswer {
        self.0.answer()
    }
    pub fn probabilities(&self) -> &'a [f64] {
        self.0.probabilities()
    }
    pub fn options(&self) -> &'a [DecisionOption] {
        self.0.options()
    }
    pub fn legend(&self) -> anyhow::Result<BTreeMap<String, serde_json::Value>> {
        self.0.legend()
    }
}
struct PreparedSet {
    ids: Vec<u32>,
    values: Vec<(String, Value)>,
    questions: usize,
    options: usize,
}
fn cells(shape: &[i64]) -> anyhow::Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| {
        let dimension = usize::try_from(d)
            .context("decision tensor dimension must be nonnegative and addressable")?;
        n.checked_mul(dimension)
            .context("decision set tensor geometry overflows; reduce set/input limits")
    })
}
fn i64_input(
    endpoint: &str,
    shape: &[i64],
    fill: impl FnOnce(&mut [i64]) -> anyhow::Result<()>,
) -> anyhow::Result<Value> {
    let count = cells(shape)?;
    let mut data = Vec::new();
    data.try_reserve_exact(count)
        .with_context(||format!("allocate decision input {endpoint:?} shape {shape:?}; reduce input/set sizes or free Host memory"))?;
    data.resize(count, 0);
    fill(&mut data)?;
    Ok(Value::from_vec_i64(data, shape)?)
}
fn f32_input(
    endpoint: &str,
    shape: &[i64],
    fill: impl FnOnce(&mut [f32]) -> anyhow::Result<()>,
) -> anyhow::Result<Value> {
    let count = cells(shape)?;
    let mut data = Vec::new();
    data.try_reserve_exact(count)
        .with_context(||format!("allocate decision attention input {endpoint:?} shape {shape:?}; reduce set size or free Host memory"))?;
    data.resize(count, 0.0);
    fill(&mut data)?;
    Ok(Value::from_vec_f32(data, shape)?)
}
fn media_input(endpoint: &str, bytes: &[u8]) -> anyhow::Result<Value> {
    let length = i64::try_from(bytes.len()).with_context(|| {
        format!("decision media input {endpoint:?} exceeds addressable tensor dimensions")
    })?;
    let mut data = Vec::new();
    data.try_reserve_exact(bytes.len())
        .with_context(|| format!("allocate admitted decision media input {endpoint:?}"))?;
    data.extend_from_slice(bytes);
    let owned = Value::from_raw_bytes(data, &[length], onnx_genai_model_io::DataType::Uint8)?;
    Ok(Value::into_alias_with_shape(owned, &[length])?)
}
fn layout_inputs(
    layout: &SetLayout,
    set: &onnx_genai_metadata::DecisionSetSpec,
) -> anyhow::Result<Vec<(String, Value)>> {
    let n = i64::try_from(layout.tokens().len())?;
    let questions = layout.questions();
    let count = questions
        .iter()
        .map(|q| q.labels().len())
        .try_fold(0usize, |n, value| n.checked_add(value))
        .context("decision label cardinality overflow")?;
    let maximum = questions
        .iter()
        .flat_map(|q| q.labels())
        .map(Vec::len)
        .max()
        .context("decision set has no labels")?;
    let offered = i64::try_from(count)?;
    let width = i64::try_from(maximum)?;
    let mut values = Vec::with_capacity(6);
    values.push((
        set.inputs.attention_bias.clone(),
        f32_input(&set.inputs.attention_bias, &[1, 1, n, n], |output| {
            layout.write_attention_bias(output)
        })?,
    ));
    values.push((
        set.inputs.token_spans.clone(),
        i64_input(&set.inputs.token_spans, &[n, 4], |output| {
            layout.write_token_spans(&set.span_codes, output)
        })?,
    ));
    values.push((
        set.inputs.answer_positions.clone(),
        i64_input(
            &set.inputs.answer_positions,
            &[i64::try_from(questions.len())?],
            |output| {
                for (cell, q) in output.iter_mut().zip(questions) {
                    *cell = i64::try_from(q.answer_position())?;
                }
                Ok(())
            },
        )?,
    ));
    values.push((
        set.inputs.label_ids.clone(),
        i64_input(&set.inputs.label_ids, &[offered, width], |output| {
            for (row, group) in output
                .chunks_exact_mut(maximum)
                .zip(questions.iter().flat_map(|q| q.labels()))
            {
                // Padding is masked, but still uses a genuinely defined label
                // ID; sparse vocabularies need not define numeric token zero.
                row.fill(i64::from(group[0]));
                for (cell, &id) in row.iter_mut().zip(group) {
                    *cell = i64::from(id);
                }
            }
            Ok(())
        })?,
    ));
    values.push((
        set.inputs.label_mask.clone(),
        i64_input(&set.inputs.label_mask, &[offered, width], |output| {
            for (row, group) in output
                .chunks_exact_mut(maximum)
                .zip(questions.iter().flat_map(|q| q.labels()))
            {
                row[..group.len()].fill(1);
            }
            Ok(())
        })?,
    ));
    values.push((
        set.inputs.label_questions.clone(),
        i64_input(&set.inputs.label_questions, &[offered], |output| {
            let mut offset = 0;
            for (question, q) in questions.iter().enumerate() {
                let end = offset + q.labels().len();
                output[offset..end].fill(i64::try_from(question)?);
                offset = end;
            }
            Ok(())
        })?,
    ));
    Ok(values)
}
fn staging_bytes(layouts: &[SetLayout], request: &DecisionBatchRequest) -> anyhow::Result<usize> {
    let mut bytes = 0usize;
    for layout in layouts {
        let n = layout.tokens().len();
        let q = layout.questions().len();
        let offered = layout
            .questions()
            .iter()
            .map(|q| q.labels().len())
            .try_fold(0usize, usize::checked_add)
            .context("decision option geometry overflows")?;
        let width = layout
            .questions()
            .iter()
            .flat_map(|q| q.labels())
            .map(Vec::len)
            .max()
            .context("decision set has no label groups")?;
        let floats = n.checked_mul(n).and_then(|n| n.checked_mul(4));
        let ints = n
            .checked_mul(4)
            .and_then(|n| n.checked_add(q))
            .and_then(|n| n.checked_add(offered.checked_mul(width)?.checked_mul(2)?))
            .and_then(|n| n.checked_add(offered))
            .and_then(|n| n.checked_mul(8));
        bytes = bytes
            .checked_add(
                floats.context("decision attention size overflows; reduce input/set limits")?,
            )
            .and_then(|n| n.checked_add(ints?))
            .context("decision input staging size overflows; reduce input/set limits")?;
    }
    for media in &request.media {
        bytes = bytes
            .checked_add(media.bytes.len())
            .context("decision shared media size overflows")?;
    }
    for question in &request.questions {
        if let Some(audio) = &question.spoken {
            bytes = bytes
                .checked_add(audio.len())
                .context("decision spoken media size overflows")?;
        }
    }
    Ok(bytes)
}
impl Engine {
    pub fn decide_batch(
        &mut self,
        request: DecisionBatchRequest,
    ) -> anyhow::Result<DecisionBatchResult> {
        self.decide_batch_with_control(request, GenerationControl::new())
    }
    pub fn decide_batch_with_control(
        &mut self,
        mut request: DecisionBatchRequest,
        control: GenerationControl,
    ) -> anyhow::Result<DecisionBatchResult> {
        control.check(GenerationBoundary::BeforeWorkflowNode)?;
        let contract =
            Arc::new(decision_contract(self.metadata())?.context(
                "model declares no decision profile; load an authored decision v4 package",
            )?);
        let set = contract.spec().set.as_ref().context("decide_batch requires an authored decision v4 set contract; use decide for independent v1-v3 questions")?;
        ensure!(
            !request.questions.is_empty(),
            "decision batch questions must contain at least one validated question"
        );
        if let Some(maximum) = contract.input_policy().max_questions {
            ensure!(
                request.questions.len() <= maximum.get(),
                "decision batch has {} questions, exceeding the authored {maximum}-question policy",
                request.questions.len()
            );
        }
        for (index, q) in request.questions.iter().enumerate() {
            ensure!(
                q.question.contract().as_ref() == contract.as_ref(),
                "decision question {index} was resolved against a different loaded contract; prepare questions for this model"
            );
            ensure!(
                q.question.is_spoken() == q.spoken.is_some(),
                "decision question {index} must supply encoded spoken bytes exactly when instructions is input_audio"
            );
        }
        contract
            .input_policy()
            .state
            .validate(&request.state, "state")
            .map_err(anyhow::Error::msg)?;
        if set.media_order == DecisionSetMediaOrder::GroupedKinds {
            request.media.sort_by_key(|media| match media.kind {
                onnx_genai_metadata::EncodedMediaKind::Image => 0,
                onnx_genai_metadata::EncodedMediaKind::Audio => 1,
            });
        }
        let media_kinds = request.media.iter().map(|m| m.kind).collect::<Vec<_>>();
        contract.admit_media(&media_kinds)?;
        let token_limit = request.limits.max_input_tokens.get().min(
            self.effective_max_context(&GenerateOptions::default())
                .unwrap_or(usize::MAX),
        );
        ensure!(
            token_limit > 0,
            "decision effective input limit is zero; configure a positive context/input budget"
        );
        self.workflow_runtime().validate_private_workflow_capability()
            .context("admit the decision set's actual execution placement before allocating request tensors")?;
        let count = request.questions.len();
        let mut rows = request
            .questions
            .iter()
            .map(|q| vec![0.0; q.question.option_values().len()])
            .collect::<Vec<_>>();
        let mut answers = Vec::with_capacity(count);
        let option_values = request
            .questions
            .iter()
            .map(
                |q| match serde_json::to_value(q.question.option_values())? {
                    serde_json::Value::Array(values) => Ok(values),
                    _ => anyhow::bail!("validated decision options did not serialize as an array"),
                },
            )
            .collect::<anyhow::Result<Vec<_>>>()?;
        let views = request
            .questions
            .iter()
            .zip(&option_values)
            .map(|(q, options)| recipe::QuestionInput {
                kind: q.question.kind(),
                instructions: q.question.instructions(),
                options,
                spoken: q.question.is_spoken(),
            })
            .collect::<Vec<_>>();
        let (label_output, label_width) = contract
            .label_output()
            .context("decision set lost its actual head output contract")?;
        let layouts = {
            let tokenizer = self.workflow_runtime().package_tokenizer().context("decision.set recipe requires the workflow package tokenizer; declare its actual tokenizer artifact")?;
            recipe::prepare_layouts(
                &contract,
                tokenizer,
                &request.state,
                &views,
                DecisionLimits {
                    max_input_tokens: NonZeroUsize::new(token_limit)
                        .context("decision effective token limit is zero")?,
                    template: request.limits.template,
                },
                &media_kinds,
                &control,
            )?
        };
        // One coarse admission covers the otherwise ungoverned owned input
        // vectors. Native allocator-managed working tensors are not recharged.
        // Small headers, probabilities and views need no individual credits.
        let bytes = staging_bytes(&layouts, &request)?;
        let holder = crate::engine::memory_plan::Holder::Activations;
        let _staging_memory = onnx_runtime_memory_governor::MemoryGovernor::reserve(
            self.governor.memory(), onnx_runtime_memory_api::Tier::Host,
            u64::try_from(bytes)?, holder.role(), holder.id(),
        ).context("admit decision batch input staging; reduce set/input/media sizes or increase --host-ram-limit")?;
        let shared_media = contract
            .media()
            .iter()
            .zip(&request.media)
            .map(|(binding, media)| {
                binding.input.admit_bytes(media.bytes.len())?;
                Ok((
                    binding.input.endpoint().to_owned(),
                    media_input(binding.input.endpoint(), &media.bytes)?,
                ))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut prepared = Vec::with_capacity(layouts.len());
        let mut offset = 0;
        for layout in layouts {
            control.check(GenerationBoundary::BeforeWorkflowNode)?;
            let question_count = layout.questions().len();
            let options = layout.questions().iter().map(|q| q.labels().len()).sum();
            let mut values = layout_inputs(&layout, set)?;
            for (name, value) in &shared_media {
                let alias=value.try_alias_clone().transpose()?.with_context(||format!("decision shared media input '{name}' cannot retain its actual backing; use owned encoded bytes"))?;
                values.push((name.clone(), alias));
            }
            let spoken = request.questions[offset..offset + question_count]
                .iter()
                .filter_map(|q| q.spoken.as_ref())
                .collect::<Vec<_>>();
            ensure!(
                spoken.len() <= 1,
                "this decision set supplies multiple spoken instructions but declares one audio endpoint; use packed spoken=independent or a profile with an explicit multi-question audio mapping"
            );
            if let Some(bytes) = spoken.first() {
                let binding = contract
                    .spoken_input()
                    .context("decision set has no declared spoken endpoint")?;
                binding.admit_bytes(bytes.len())?;
                values.push((
                    binding.endpoint().to_owned(),
                    media_input(binding.endpoint(), bytes)?,
                ));
            }
            prepared.push(PreparedSet {
                ids: layout.into_tokens(),
                values,
                questions: question_count,
                options,
            });
            offset += question_count;
        }
        ensure!(
            offset == count,
            "decision set partition omitted validated questions"
        );
        // Every set/port/media/limit and numeric admission is prepared BEFORE
        // any workflow executes. Later failures cannot publish earlier answers.
        let mut prompt_tokens = 0usize;
        let mut row_offset = 0;
        for prepared in prepared {
            control.check(GenerationBoundary::BeforeWorkflowNode)?;
            let text_tokens = prepared.ids.len();
            let child_parent = control.clone();
            let child = GenerationControl::new()
                .with_checkpoint(move |boundary| child_parent.check(boundary));
            let mut execution = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(prepared.ids),
                options: GenerateOptions {
                    max_new_tokens: 0,
                    ..Default::default()
                },
            })
            .with_generation_control(child);
            for (name, value) in prepared.values {
                execution = execution.with_input(name, value);
            }
            let outputs = self
                .run_decision_program_outputs(&contract, execution)
                .with_context(|| {
                    format!(
                        "execute decision '{}' actual set beginning at question {row_offset}",
                        contract.profile()
                    )
                })?;
            let logits = outputs
                .aggregate(label_output)
                .context("decision set workflow omitted its actual label_logits output")?;
            ensure!(
                logits.shape()
                    == [
                        i64::try_from(prepared.questions)?,
                        i64::try_from(label_width)?
                    ],
                "decision label_logits '{label_output}' has shape {:?}, expected [{},{}]; repair actual head/output contract",
                logits.shape(),
                prepared.questions,
                label_width
            );
            let probabilities = outputs
                .aggregate(contract.output())
                .context("decision set workflow omitted calibrated probabilities")?;
            ensure!(
                probabilities.shape() == [i64::try_from(prepared.options)?],
                "decision set probabilities have shape {:?}, expected [{}] actual offered labels",
                probabilities.shape(),
                prepared.options
            );
            let values = probabilities.to_vec_f32_lossy()?;
            let mut start = 0;
            for (local, row) in rows[row_offset..row_offset + prepared.questions]
                .iter_mut()
                .enumerate()
            {
                let end = start + row.len();
                let values = &values[start..end];
                ensure!(
                    values
                        .iter()
                        .all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
                    "decision workflow probabilities must be finite and within [0,1]"
                );
                let sum = values.iter().map(|p| f64::from(*p)).sum::<f64>();
                ensure!(
                    (sum - 1.0).abs() <= probability_tolerance(probabilities.dtype()) && sum > 0.0,
                    "decision question {} calibrated probabilities sum to {sum}; author per-question calibration/softmax in the workflow",
                    row_offset + local
                );
                for (out, &p) in row.iter_mut().zip(values) {
                    *out = f64::from(p) / sum;
                }
                start = end;
            }
            let usage_name = contract
                .prompt_tokens_output()
                .context("decision sets require authoritative prompt_tokens output")?;
            let usage = outputs
                .aggregate(usage_name)
                .context("decision set workflow omitted prompt token usage")?;
            ensure!(
                usage.numel() == 1,
                "decision prompt_tokens must contain one count for this actual set"
            );
            let usage = usize::try_from(usage.to_vec_i64()?[0]).context(
                "decision prompt_tokens must be a nonnegative representable int64 count",
            )?;
            ensure!(
                usage >= text_tokens && usage <= token_limit,
                "decision actual set reports {usage} tokens for {text_tokens} text tokens and {token_limit}-token admitted limit; include media expansion honestly and reduce the request if needed"
            );
            prompt_tokens = prompt_tokens
                .checked_add(usage)
                .context("decision batch usage overflow")?;
            row_offset += prepared.questions;
        }
        for (q, row) in request.questions.into_iter().zip(rows) {
            answers.push(finish_result(&contract, q.question, row, 0)?);
        }
        control.check(GenerationBoundary::BeforeOutputPublication)?;
        control.require_commit()?;
        control.finish_commit();
        Ok(DecisionBatchResult {
            answers,
            prompt_tokens,
        })
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod tests;
