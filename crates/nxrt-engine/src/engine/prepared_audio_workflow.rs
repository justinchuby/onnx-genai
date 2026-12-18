//! Source-authored turn-based program. Every neural stage is an ordinary invoke;
//! quanta commit explicit session carries through the universal interpreter.
use anyhow::{Context, Result};
use nxrt_ir::Graph;
use nxrt_metadata::*;
use nxrt_mobius::{
    gguf::{
        BuiltModel,
        omni::{MaskGitReveal, OmniSemantics},
    },
    models::{
        audio_codec::BuiltAudioCodec, causal_audio::BuiltCausalAudio, depthformer::BuiltDepthformer,
    },
};
use std::collections::{BTreeMap, BTreeSet};

fn tensor(dtype: &str, shape: &[i64]) -> TensorContract {
    TensorContract {
        dtype: dtype.into(),
        shape: shape
            .iter()
            .map(|n| {
                if *n < 0 {
                    TensorDimension::Any
                } else {
                    TensorDimension::Fixed(*n)
                }
            })
            .collect(),
        optional: false,
        batch_layout: BatchLayout::Shared,
        padding: vec![],
    }
}
fn scalar(dtype: &str) -> TensorContract {
    tensor(dtype, &[])
}
struct Program<'a> {
    semantics: &'a OmniSemantics,
    inputs: BTreeMap<String, WorkflowInput>,
    components: BTreeMap<String, WorkflowComponent>,
    state: BTreeMap<String, WorkflowStateCell>,
    current: BTreeMap<String, String>,
    seeds: BTreeMap<String, String>,
    values: BTreeMap<String, TensorContract>,
    graph_state: BTreeMap<String, Vec<(String, String, String)>>,
    steps: Vec<WorkflowStep>,
    serial: usize,
    context: usize,
    width: usize,
}
impl Program<'_> {
    fn name(&mut self) -> String {
        let name = format!("value.{}", self.serial);
        self.serial += 1;
        name
    }
    fn literal(&mut self, name: &str, contract: TensorContract, value: LiteralValue) -> String {
        self.inputs.insert(
            name.into(),
            WorkflowInput {
                contract: contract.clone(),
                role: SemanticInputRole::Opaque,
                source: WorkflowInputSource::Literal,
                required: false,
                default: Some(value),
                present_as: None,
                externally_suppliable: false,
                prompt_template: None,
            },
        );
        self.values.insert(name.into(), contract);
        name.into()
    }
    fn number(&mut self, name: &str, value: i64) -> String {
        self.literal(
            name,
            scalar("int64"),
            LiteralValue::Scalar(ScalarValue::Integer(value)),
        )
    }
    fn cell(
        &mut self,
        name: &str,
        contract: TensorContract,
        seed_contract: TensorContract,
        value: LiteralValue,
        bound: Option<(usize, usize)>,
        session: bool,
    ) -> Result<()> {
        let seed = self.literal(&format!("seed.{name}"), seed_contract, value);
        let recurrence = if let Some((axis, max)) = bound {
            let limit = self.number(&format!("limit.{name}"), i64::try_from(max)?);
            ShapeRecurrence::Bounded { axis, max: limit }
        } else {
            ShapeRecurrence::Invariant
        };
        self.state.insert(
            name.into(),
            WorkflowStateCell {
                contract: contract.clone(),
                class: WorkflowStateClass::Semantic,
                scope: if session {
                    WorkflowStateScope::Session
                } else {
                    WorkflowStateScope::Invocation
                },
                initializer: seed.clone(),
                recurrence,
                management: StateManagement::Workflow,
                release_boundary: None,
                service_group: None,
                session: None,
            },
        );
        if session || name == "prompt_count" {
            self.current.insert(name.into(), name.into());
        }
        self.seeds.insert(name.into(), seed);
        self.values.insert(name.into(), contract);
        Ok(())
    }
    fn fixed(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[i64],
        value: LiteralValue,
        session: bool,
    ) -> Result<()> {
        let contract = tensor(dtype, shape);
        self.cell(name, contract.clone(), contract, value, None, session)
    }
    fn reset(&mut self, prefix: &str) {
        for (cell, seed) in &self.seeds {
            if cell.starts_with(prefix) && self.current.contains_key(cell) {
                self.current.insert(cell.clone(), seed.clone());
            }
        }
    }
    fn graph(
        &mut self,
        name: &str,
        bindings: &[(&str, String)],
    ) -> Result<BTreeMap<String, String>> {
        let declaration = self
            .components
            .get(name)
            .with_context(|| format!("source workflow lost graph {name}"))?
            .clone();
        let mut inputs = bindings
            .iter()
            .map(|(port, value)| (port.to_string(), value.clone()))
            .collect::<BTreeMap<_, _>>();
        let states = self.graph_state.get(name).cloned().unwrap_or_default();
        for (input, _, cell) in &states {
            inputs.insert(input.clone(), self.current[cell].clone());
        }
        let mut outputs = BTreeMap::new();
        for (port, contract) in &declaration.ports.outputs {
            let value = self.name();
            self.values.insert(value.clone(), contract.clone());
            outputs.insert(port.clone(), value);
        }
        for (_, output, cell) in states {
            self.current.insert(cell, outputs[&output].clone());
        }
        self.steps.push(WorkflowStep::Invoke {
            component: name.into(),
            inputs,
            outputs: outputs.clone(),
            state_groups: Default::default(),
        });
        Ok(outputs)
    }
    fn adapter(
        &mut self,
        action: &str,
        inputs: &[(&str, String)],
        outputs: &[(&str, TensorContract)],
        parameters: &[(&str, ScalarValue)],
    ) -> Result<BTreeMap<String, String>> {
        let name = format!("stream_{}", self.serial);
        self.serial += 1;
        let mut params = parameters
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect::<BTreeMap<_, _>>();
        params.insert("action".into(), ScalarValue::String(action.into()));
        let ports = inputs
            .iter()
            .map(|(port, value)| {
                Ok((
                    port.to_string(),
                    self.values
                        .get(value)
                        .with_context(|| format!("source workflow '{action}' lost input {value}"))?
                        .clone(),
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        self.components.insert(
            name.clone(),
            WorkflowComponent {
                implementation: ComponentImplementation::Adapter {
                    abi: "onnx-genai.streaming-audio".into(),
                    version: "1".into(),
                    artifact: None,
                },
                ports: ComponentPorts {
                    inputs: ports,
                    outputs: outputs
                        .iter()
                        .map(|(p, c)| (p.to_string(), c.clone()))
                        .collect(),
                    roles: BTreeMap::new(),
                },
                contract: Some(ComponentContract {
                    id: "onnx-genai.streaming-audio".into(),
                    version: "1".into(),
                    equivalence: EquivalenceClass::DistributionPreserving,
                    bindings: BTreeMap::new(),
                    parameters: params,
                }),
                application_overridable: false,
                effects: vec![],
                row_scope: None,
                cache_affects_state: BTreeSet::new(),
                batch_capacity: None,
                extensions: Default::default(),
            },
        );
        self.graph(&name, inputs)
    }
    fn publish(&mut self, value: &str, output: &str, mode: WorkflowEmitMode) {
        self.steps.push(WorkflowStep::Emit {
            value: value.into(),
            when: None,
            valid_length: None,
            output: output.into(),
            stream: None,
            mode,
            axis: None,
        });
    }
    fn collect(&mut self, value: &str, output: &str) -> Result<()> {
        let cell = format!("emitted.{output}");
        let out = self.adapter(
            "append",
            &[
                ("previous", self.current[&cell].clone()),
                ("next", value.into()),
                ("limit", format!("limit.{cell}")),
            ],
            &[("value", self.state[&cell].contract.clone())],
            &[],
        )?;
        self.current.insert(cell, out["value"].clone());
        Ok(())
    }
    fn idle(&mut self) -> Result<WorkflowStep> {
        // Structured arms require an operation, even when they preserve all state.
        self.adapter(
            "scalar_add",
            &[
                ("left", self.current["position"].clone()),
                ("right", "zero".into()),
            ],
            &[("value", scalar("int64"))],
            &[],
        )?;
        Ok(self.steps.pop().expect("identity invocation was appended"))
    }
    fn choose(
        &mut self,
        predicate: &str,
        body: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let base = self.current.clone();
        let start = self.steps.len();
        body(self)?;
        let yes = self.current.clone();
        let steps = self.steps.split_off(start);
        let yes_body = if steps.is_empty() {
            self.idle()?
        } else {
            WorkflowStep::Sequence { steps }
        };
        let mut outputs = BTreeMap::new();
        self.current = base.clone();
        let idle = self.idle()?;
        for (cell, previous) in &base {
            if yes[cell] == *previous {
                continue;
            }
            let next = self.name();
            self.values
                .insert(next.clone(), self.state[cell].contract.clone());
            outputs.insert(
                next.clone(),
                WorkflowBranchOutput {
                    cases: BTreeMap::from([
                        ("true".into(), yes[cell].clone()),
                        ("false".into(), previous.clone()),
                    ]),
                    default: None,
                },
            );
            self.current.insert(cell.clone(), next);
        }
        self.steps.push(WorkflowStep::Branch {
            predicate: predicate.into(),
            cases: BTreeMap::from([("true".into(), yes_body), ("false".into(), idle)]),
            default: None,
            outputs,
        });
        Ok(())
    }
    fn add_prompt(&mut self, count: &str) -> Result<()> {
        let next = self.adapter(
            "scalar_add",
            &[
                ("left", self.current["prompt_count"].clone()),
                ("right", count.into()),
            ],
            &[("value", scalar("int64"))],
            &[],
        )?;
        self.current
            .insert("prompt_count".into(), next["value"].clone());
        Ok(())
    }
    fn positions(
        &mut self,
        sequence: &str,
        position: &str,
        expansion: usize,
        context: bool,
    ) -> Result<BTreeMap<String, String>> {
        let mut params = vec![(
            "positions_per_item",
            ScalarValue::Integer(i64::try_from(expansion)?),
        )];
        if context {
            params.push((
                "context_limit",
                ScalarValue::Integer(i64::try_from(self.context)?),
            ));
        }
        self.adapter(
            "layout",
            &[("sequence", sequence.into()), ("position", position.into())],
            &[
                ("positions", tensor("int64", &[1, -1])),
                ("next_position", tensor("int64", &[1])),
            ],
            &params,
        )
    }
    fn last(&mut self, sequence: &str, width: usize) -> Result<String> {
        let out = self.adapter(
            "layout",
            &[
                ("sequence", sequence.into()),
                ("position", "zero.vector".into()),
            ],
            &[("last", tensor("float32", &[1, 1, i64::try_from(width)?]))],
            &[("positions_per_item", ScalarValue::Integer(1))],
        )?;
        Ok(out["last"].clone())
    }
    fn backbone(&mut self, embeddings: &str) -> Result<()> {
        let pos = self.positions(embeddings, &self.current["position"].clone(), 1, true)?;
        let out = self.graph(
            "decoder",
            &[
                ("inputs_embeds", embeddings.into()),
                ("position_ids", pos["positions"].clone()),
            ],
        )?;
        let hidden = self.last(&out["last_hidden_state"], self.width)?;
        self.current.insert("hidden".into(), hidden);
        self.current
            .insert("position".into(), pos["next_position"].clone());
        Ok(())
    }
    fn prefill(&mut self, tokens: &str, count: &str, prompt: bool) -> Result<()> {
        let out = self.graph(
            "embedding",
            &[
                ("token_ids", tokens.into()),
                ("position_offset", self.current["position"].clone()),
            ],
        )?;
        self.backbone(&out["inputs_embeds"])?;
        if prompt {
            self.add_prompt(count)?;
        }
        Ok(())
    }
    fn mel(&mut self, pcm: &str, finalize: bool) -> Result<()> {
        let m = &self.semantics.mel;
        let params = vec![
            ("mel_bins", ScalarValue::Integer(i64::try_from(m.mel_bins)?)),
            (
                "sample_rate",
                ScalarValue::Integer(i64::from(m.sample_rate)),
            ),
            ("fft", ScalarValue::Integer(i64::try_from(m.n_fft)?)),
            ("hop", ScalarValue::Integer(i64::try_from(m.hop_length)?)),
            (
                "window_length",
                ScalarValue::Integer(i64::try_from(m.win_length)?),
            ),
            ("window", ScalarValue::String("periodic_hann".into())),
            (
                "alignment",
                ScalarValue::Integer(i64::try_from(m.encoder_stride)?),
            ),
            (
                "floor",
                ScalarValue::Float(f64::from(10_f32.powf(m.log_floor))),
            ),
            (
                "normalization_offset",
                ScalarValue::Float(f64::from(m.normalization_offset)),
            ),
            (
                "normalization_divisor",
                ScalarValue::Float(f64::from(m.normalization_divisor)),
            ),
            (
                "max_chunk_samples",
                ScalarValue::Integer(i64::try_from(
                    super::prepared_audio::turn_audio_chunk_samples(m, self.context)?,
                )?),
            ),
        ];
        let out = self.adapter(
            "log_mel",
            &[
                ("pcm", pcm.into()),
                ("pending", self.current["input.pending"].clone()),
                ("status", self.current["input.status"].clone()),
                ("position", self.current["input.position"].clone()),
                ("reset", "false".into()),
                (
                    "finalize",
                    if finalize {
                        "true".into()
                    } else {
                        "false".into()
                    },
                ),
            ],
            &[
                (
                    "features",
                    tensor("float32", &[1, 1, i64::try_from(m.mel_bins)?, -1]),
                ),
                ("positions", tensor("int64", &[1, -1])),
                ("next_position", tensor("int64", &[1])),
                ("pending", tensor("float32", &[-1])),
                ("status", tensor("int64", &[2])),
                ("has_features", scalar("bool")),
                ("count", scalar("int64")),
            ],
            &params,
        )?;
        self.current
            .insert("input.pending".into(), out["pending"].clone());
        self.current
            .insert("input.status".into(), out["status"].clone());
        self.current
            .insert("input.position".into(), out["next_position"].clone());
        self.choose(&out["has_features"], |p| {
            let encoded = p.graph(
                "encoder",
                &[
                    ("mel", out["features"].clone()),
                    ("position_ids", out["positions"].clone()),
                ],
            )?;
            p.backbone(&encoded["inputs_embeds"])?;
            p.add_prompt(&out["count"])
        })
    }
    fn synthesis(&mut self, polar: &str, finalize: bool) -> Result<()> {
        let s = &self.semantics.synthesis;
        let out = self.adapter(
            "istft",
            &[
                ("polar", polar.into()),
                ("overlap", self.current["output.overlap"].clone()),
                ("envelope", self.current["output.envelope"].clone()),
                ("status", self.current["output.status"].clone()),
                ("reset", "false".into()),
                (
                    "finalize",
                    if finalize {
                        "true".into()
                    } else {
                        "false".into()
                    },
                ),
            ],
            &[
                ("pcm", tensor("float32", &[-1])),
                ("overlap", tensor("float32", &[s.n_fft as i64])),
                ("envelope", tensor("float32", &[s.n_fft as i64])),
                ("status", tensor("int64", &[3])),
            ],
            &[
                ("fft", ScalarValue::Integer(s.n_fft as i64)),
                ("hop", ScalarValue::Integer(s.hop_length as i64)),
                ("trim_start", ScalarValue::Integer(s.trim_start as i64)),
                ("trim_end", ScalarValue::Integer(s.trim_end as i64)),
                (
                    "max_frames",
                    ScalarValue::Integer(self.semantics.codec.frame_stack as i64),
                ),
                ("window", ScalarValue::String("periodic_hann".into())),
            ],
        )?;
        for port in ["overlap", "envelope", "status"] {
            self.current
                .insert(format!("output.{port}"), out[port].clone());
        }
        self.collect(&out["pcm"], "audio")?;
        Ok(())
    }
    fn interleave(
        &mut self,
        action: &str,
        tokens: &str,
        codes: &str,
    ) -> Result<BTreeMap<String, String>> {
        let t = &self.semantics.tokens;
        let g = &self.semantics.generation;
        let out = self.adapter(
            action,
            &[
                ("state", self.current["turn"].clone()),
                ("history", self.current["history"].clone()),
                ("tokens", tokens.into()),
                ("codes", codes.into()),
                ("ending_tokens", "ending.tokens".into()),
            ],
            &[
                ("state", tensor("int64", &[3])),
                ("history", tensor("int64", &[-1, g.codebooks as i64])),
                ("slot", scalar("int64")),
                ("done", scalar("bool")),
                ("speech", scalar("bool")),
                ("speech_ended", scalar("bool")),
                ("text_eos", scalar("bool")),
                ("tokens", tensor("int64", &[-1])),
                ("codes", tensor("int64", &[1, -1, g.codebooks as i64])),
                ("feedback_codes", tensor("int64", &[1, -1])),
            ],
            &[
                (
                    "text_quota",
                    ScalarValue::Integer(g.interleaved_text_tokens as i64),
                ),
                (
                    "audio_quota",
                    ScalarValue::Integer(g.interleaved_audio_frames as i64),
                ),
                ("codebooks", ScalarValue::Integer(g.codebooks as i64)),
                (
                    "vocabulary",
                    ScalarValue::Integer(g.audio_vocabulary as i64),
                ),
                (
                    "history_limit",
                    ScalarValue::Integer(g.repetition_history as i64),
                ),
                ("audio_start", ScalarValue::Integer(t.audio_start)),
                ("mixed_start", ScalarValue::Integer(t.mixed_start)),
                ("text_end", ScalarValue::Integer(t.text_end)),
                ("audio_eos", ScalarValue::Integer(t.audio_eos)),
            ],
        )?;
        self.current.insert("turn".into(), out["state"].clone());
        self.current
            .insert("history".into(), out["history"].clone());
        self.current.insert("slot".into(), out["slot"].clone());
        Ok(out)
    }
    fn text_slot(&mut self) -> Result<()> {
        let head = self.graph(
            "text_head",
            &[("last_hidden_state", self.current["hidden"].clone())],
        )?;
        let sampled = self.adapter(
            "text_sample",
            &[
                ("logits", head["logits"].clone()),
                ("mask", "request.token_mask".into()),
                ("suppressed_tokens", "text.suppressed".into()),
            ],
            &[
                ("tokens", tensor("int64", &[1])),
                ("token_ids", tensor("int64", &[1, 1])),
            ],
            &[],
        )?;
        let control = self.interleave("text", &sampled["tokens"], "empty.codes")?;
        self.prefill(&sampled["token_ids"], "one", false)?;
        self.current
            .insert("assistant.ended".into(), control["text_eos"].clone());
        self.collect(&control["tokens"], "tokens")?;
        Ok(())
    }
    fn close_assistant(&mut self) -> Result<()> {
        self.choose(&self.current["assistant.open"].clone(), |p| {
            let ended = p.current["assistant.ended"].clone();
            p.choose(&ended, |p| {
                p.prefill("assistant.line", "assistant.line.count", true)
            })?;
            let unfinished = p.invert(&ended)?;
            p.choose(&unfinished, |p| {
                p.prefill("assistant.close", "assistant.close.count", true)
            })?;
            p.current.insert("assistant.open".into(), "false".into());
            Ok(())
        })
    }
    fn audio_slot(&mut self) -> Result<()> {
        let books = self.semantics.generation.codebooks as i64;
        let init = self.adapter(
            "mask_init",
            &[("rng", self.current["rng"].clone())],
            &[
                ("codes", tensor("int64", &[1, books])),
                ("order", tensor("int64", &[books])),
                ("rng", tensor("int64", &[1])),
            ],
            &[("codebooks", ScalarValue::Integer(books))],
        )?;
        let start = self.steps.len();
        let pass = self.graph(
            "depthformer",
            &[
                ("codes", "mask.codes".into()),
                ("hidden_state", self.current["hidden"].clone()),
            ],
        )?;
        let g = &self.semantics.generation;
        let sample = self.adapter(
            "mask_sample",
            &[
                ("codes", "mask.codes".into()),
                ("order", init["order"].clone()),
                ("logits", pass["logits"].clone()),
                ("schedule", "mask.schedule".into()),
                ("round", "mask.round".into()),
                ("history", self.current["history"].clone()),
                ("rng", "mask.rng".into()),
            ],
            &[
                ("codes", tensor("int64", &[1, books])),
                ("rng", tensor("int64", &[1])),
            ],
            &[
                ("codebooks", ScalarValue::Integer(books)),
                (
                    "vocabulary",
                    ScalarValue::Integer(g.audio_vocabulary as i64),
                ),
                (
                    "history_limit",
                    ScalarValue::Integer(g.repetition_history as i64),
                ),
                ("temperature", ScalarValue::Float(f64::from(g.temperature))),
                ("top_k", ScalarValue::Integer(g.top_k.unwrap_or(0) as i64)),
                (
                    "repetition_penalty",
                    ScalarValue::Float(f64::from(g.repetition_penalty)),
                ),
            ],
        )?;
        let body = self.steps.split_off(start);
        self.steps.push(WorkflowStep::Loop {
            setup: vec![],
            steps: body,
            continue_when: "true".into(),
            max_iterations: "mask.passes".into(),
            termination: WorkflowLoopTermination::Predicate,
            iteration: Some(Box::new(WorkflowLoopIteration {
                value: "mask.round".into(),
                contract: scalar("int64"),
            })),
            carried_groups: Vec::new(),
            carried: vec![
                WorkflowCarry {
                    cell: "mask.codes".into(),
                    initial: Some(init["codes"].clone()),
                    next: sample["codes"].clone(),
                },
                WorkflowCarry {
                    cell: "mask.rng".into(),
                    initial: Some(init["rng"].clone()),
                    next: sample["rng"].clone(),
                },
            ],
        });
        self.current.insert("rng".into(), "mask.rng".into());
        let control = self.interleave("audio", "empty.tokens", "mask.codes")?;
        let feedback = self.graph("feedback", &[("codes", control["feedback_codes"].clone())])?;
        self.backbone(&feedback["inputs_embeds"])?;
        self.choose(&control["speech"], |p| {
            // A new speech block owns fresh codec and overlap-add state.
            p.choose(&p.current["speech_closed"].clone(), |p| {
                p.reset("codec.");
                p.reset("output.");
                Ok(())
            })?;
            let positions = p.positions(
                &control["codes"],
                &p.current["output.position"].clone(),
                p.semantics.codec.frame_stack,
                false,
            )?;
            let codec = p.graph(
                "codec",
                &[
                    ("codes", control["codes"].clone()),
                    ("position_ids", positions["positions"].clone()),
                ],
            )?;
            p.current
                .insert("output.position".into(), positions["next_position"].clone());
            p.synthesis(&codec["polar"], false)?;
            p.current.insert("speech_closed".into(), "false".into());
            Ok(())
        })?;
        // An EOS frame is feedback, never a codec input. Flush its preceding block.
        self.choose(&control["speech_ended"], |p| {
            let open = p.invert(&p.current["speech_closed"].clone())?;
            p.choose(&open, |p| {
                p.synthesis("empty.polar", true)?;
                p.current.insert("speech_closed".into(), "true".into());
                Ok(())
            })
        })?;
        Ok(())
    }
    fn invert(&mut self, value: &str) -> Result<String> {
        Ok(self.adapter(
            "not",
            &[("input", value.into())],
            &[("value", scalar("bool"))],
            &[],
        )?["value"]
            .clone())
    }
}

pub(super) struct TurnBoundaries<'a> {
    pub audio_open: &'a [i64],
    pub audio_close: &'a [i64],
    pub assistant_close: &'a [i64],
    pub assistant_line: &'a [i64],
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    decoder: &BuiltModel,
    encoder: &BuiltCausalAudio,
    codec: &BuiltAudioCodec,
    depth: &BuiltDepthformer,
    embedding: &Graph,
    text_head: &Graph,
    semantics: &OmniSemantics,
    boundaries: TurnBoundaries<'_>,
) -> Result<WorkflowSpec> {
    let mut p = Program {
        semantics,
        inputs: BTreeMap::new(),
        components: BTreeMap::new(),
        state: BTreeMap::new(),
        current: BTreeMap::new(),
        seeds: BTreeMap::new(),
        values: BTreeMap::new(),
        graph_state: BTreeMap::new(),
        steps: vec![],
        serial: 0,
        context: decoder.max_sequence_length,
        width: depth.backbone_width,
    };
    anyhow::ensure!(
        encoder.projected_width == depth.backbone_width && codec.codebooks == depth.codebooks,
        "audio workflow neural widths/codebooks disagree; select the companion trained for the decoder"
    );
    for (name, graph, groups) in [
        (
            "decoder",
            &decoder.graph,
            decoder.decoder.state_groups.as_slice(),
        ),
        (
            "encoder",
            &encoder.artifact.graph,
            encoder.state_groups.as_slice(),
        ),
        (
            "codec",
            &codec.artifact.graph,
            codec.state_groups.as_slice(),
        ),
        ("depthformer", &depth.pass.graph, &[][..]),
        ("feedback", &depth.feedback.graph, &[][..]),
        ("embedding", embedding, &[][..]),
        ("text_head", text_head, &[][..]),
    ] {
        p.components
            .insert(name.into(), super::prepared_audio::graph_component(graph)?);
        let mut states = Vec::new();
        for group in groups {
            for port in &group.ports {
                let cell = format!("{name}.{}", port.input);
                let initial = port
                    .initializer
                    .as_ref()
                    .context("audio neural state needs an explicit original initializer")?;
                let mut contract = port.contract.clone();
                contract.batch_layout = BatchLayout::Shared;
                for dim in &mut contract.shape {
                    if matches!(dim, TensorDimension::Symbol(_)) {
                        *dim = TensorDimension::Any;
                    }
                }
                let mut seed = initial.contract.clone();
                seed.batch_layout = BatchLayout::Shared;
                let bound = match port.recurrence {
                    ShapeRecurrence::Bounded { axis, .. }
                    | ShapeRecurrence::Growing { axis, .. } => Some((
                        axis,
                        port.maximum_extent
                            .context("variable neural state needs an explicit maximum")?,
                    )),
                    ShapeRecurrence::Invariant => None,
                };
                p.cell(&cell, contract, seed, initial.value.clone(), bound, true)?;
                states.push((port.input.clone(), port.output.clone(), cell));
            }
        }
        p.graph_state.insert(name.into(), states);
    }
    for (name, dtype, shape) in [
        ("request.operation", "int64", vec![]),
        ("request.output_token_budget", "int64", vec![]),
        (
            "request.audio",
            "float32",
            vec![TensorDimension::Symbol("input_samples".into())],
        ),
        (
            "request.tokens",
            "int64",
            vec![TensorDimension::Symbol("input_tokens".into())],
        ),
        (
            "request.token_mask",
            "bool",
            vec![TensorDimension::Symbol("mask_tokens".into())],
        ),
    ] {
        let mut contract = scalar(dtype);
        contract.shape = shape;
        p.values.insert(name.into(), contract.clone());
        p.inputs.insert(
            name.into(),
            super::prepared_image::application(name, contract, false),
        );
    }
    p.literal(
        "true",
        scalar("bool"),
        LiteralValue::Scalar(ScalarValue::Bool(true)),
    );
    p.literal(
        "false",
        scalar("bool"),
        LiteralValue::Scalar(ScalarValue::Bool(false)),
    );
    p.number("one", 1);
    p.number("zero", 0);
    p.number("unlimited", -1);
    p.number("cancel.operation", 8);
    p.literal(
        "zero.vector",
        tensor("int64", &[1]),
        LiteralValue::Scalar(ScalarValue::Integer(0)),
    );
    p.literal(
        "empty.tokens",
        tensor("int64", &[0]),
        LiteralValue::Elements(vec![]),
    );
    p.literal(
        "empty.codes",
        tensor("int64", &[0]),
        LiteralValue::Elements(vec![]),
    );
    p.literal(
        "empty.pcm",
        tensor("float32", &[0]),
        LiteralValue::Elements(vec![]),
    );
    p.literal(
        "empty.polar",
        tensor("float32", &[0]),
        LiteralValue::Elements(vec![]),
    );
    p.literal(
        "ending.tokens",
        tensor("int64", &[1]),
        LiteralValue::Scalar(ScalarValue::Integer(semantics.tokens.text_eos)),
    );
    let tokens = &semantics.tokens;
    let suppressed = [
        tokens.audio_input,
        tokens.audio_output,
        tokens.image,
        tokens.video,
        tokens.audio_start,
        tokens.mixed_start,
    ];
    p.literal(
        "text.suppressed",
        tensor("int64", &[suppressed.len() as i64]),
        LiteralValue::Elements(suppressed.into_iter().map(ScalarValue::Integer).collect()),
    );
    for (name, tokens) in [
        ("audio.open", boundaries.audio_open),
        ("audio.close", boundaries.audio_close),
        ("assistant.close", boundaries.assistant_close),
        ("assistant.line", boundaries.assistant_line),
    ] {
        p.literal(
            name,
            tensor("int64", &[1, tokens.len() as i64]),
            LiteralValue::Elements(tokens.iter().map(|v| ScalarValue::Integer(*v)).collect()),
        );
        p.number(&format!("{name}.count"), tokens.len() as i64);
    }
    let g = &semantics.generation;
    let m = &semantics.mel;
    let s = &semantics.synthesis;
    for name in ["position", "input.position", "output.position", "rng"] {
        p.fixed(
            name,
            "int64",
            &[1],
            LiteralValue::Scalar(ScalarValue::Integer(0)),
            true,
        )?;
    }
    for (name, value) in [
        ("active", false),
        ("receiving", false),
        ("speech_closed", true),
        ("assistant.open", false),
        ("assistant.ended", false),
    ] {
        p.fixed(
            name,
            "bool",
            &[],
            LiteralValue::Scalar(ScalarValue::Bool(value)),
            true,
        )?;
    }
    p.fixed(
        "turn",
        "int64",
        &[3],
        LiteralValue::Scalar(ScalarValue::Integer(0)),
        true,
    )?;
    p.fixed(
        "slot",
        "int64",
        &[],
        LiteralValue::Scalar(ScalarValue::Integer(0)),
        true,
    )?;
    p.fixed(
        "hidden",
        "float32",
        &[1, 1, depth.backbone_width as i64],
        LiteralValue::Scalar(ScalarValue::Float(0.)),
        true,
    )?;
    p.fixed(
        "input.status",
        "int64",
        &[2],
        LiteralValue::Scalar(ScalarValue::Integer(0)),
        true,
    )?;
    p.cell(
        "input.pending",
        tensor("float32", &[-1]),
        tensor("float32", &[0]),
        LiteralValue::Elements(vec![]),
        Some((0, m.n_fft + m.encoder_stride * m.hop_length)),
        true,
    )?;
    p.cell(
        "history",
        tensor("int64", &[-1, g.codebooks as i64]),
        tensor("int64", &[0, g.codebooks as i64]),
        LiteralValue::Elements(vec![]),
        Some((0, g.repetition_history)),
        true,
    )?;
    for name in ["output.overlap", "output.envelope"] {
        p.fixed(
            name,
            "float32",
            &[s.n_fft as i64],
            LiteralValue::Scalar(ScalarValue::Float(0.)),
            true,
        )?;
    }
    p.fixed(
        "output.status",
        "int64",
        &[3],
        LiteralValue::Elements(vec![
            ScalarValue::Integer(0),
            ScalarValue::Integer(0),
            ScalarValue::Integer(s.trim_start as i64),
        ]),
        true,
    )?;
    p.fixed(
        "prompt_count",
        "int64",
        &[],
        LiteralValue::Scalar(ScalarValue::Integer(0)),
        false,
    )?;
    for (name, dtype, maximum) in [
        ("emitted.tokens", "int64", 1),
        (
            "emitted.audio",
            "float32",
            s.samples_per_codec_frame
                .checked_add(s.n_fft)
                .context("source PCM quantum extent overflows usize")?,
        ),
    ] {
        p.cell(
            name,
            tensor(dtype, &[-1]),
            tensor(dtype, &[0]),
            LiteralValue::Elements(vec![]),
            Some((0, maximum)),
            false,
        )?;
        p.current.insert(name.into(), name.into());
    }
    p.fixed(
        "mask.codes",
        "int64",
        &[1, g.codebooks as i64],
        LiteralValue::Scalar(ScalarValue::Integer(-1)),
        false,
    )?;
    p.fixed(
        "mask.rng",
        "int64",
        &[1],
        LiteralValue::Scalar(ScalarValue::Integer(0)),
        false,
    )?;
    p.values.insert("mask.round".into(), scalar("int64"));
    let MaskGitReveal::RandomPermutation { pass_sizes } = &g.reveal;
    p.literal(
        "mask.schedule",
        tensor("int64", &[pass_sizes.len() as i64]),
        LiteralValue::Elements(
            pass_sizes
                .iter()
                .map(|n| ScalarValue::Integer(*n as i64))
                .collect(),
        ),
    );
    p.number("mask.passes", pass_sizes.len() as i64);
    let was_receiving = p.current["receiving"].clone();
    let admit = p.adapter(
        "quantum",
        &[
            ("operation", "request.operation".into()),
            ("budget", "request.output_token_budget".into()),
            ("active", p.current["active"].clone()),
            ("receiving", p.current["receiving"].clone()),
            ("tokens", "request.tokens".into()),
            ("position", p.current["position"].clone()),
        ],
        &[
            ("operation", scalar("int64")),
            ("token_ids", tensor("int64", &[1, -1])),
            ("has_tokens", scalar("bool")),
            ("token_count", scalar("int64")),
            ("open_audio", scalar("bool")),
            ("close_audio", scalar("bool")),
            ("generate", scalar("bool")),
            ("active", scalar("bool")),
            ("receiving", scalar("bool")),
        ],
        &[],
    )?;
    p.current.insert("active".into(), admit["active"].clone());
    p.current
        .insert("receiving".into(), admit["receiving"].clone());
    let base = p.current.clone();
    let mut cases = BTreeMap::new();
    let mut case_values = BTreeMap::new();
    for op in [0, 3, 4, 5, 6, 7, 8] {
        p.current = base.clone();
        let start = p.steps.len();
        match op {
            0 | 5 => {
                if op == 5 {
                    p.close_assistant()?;
                }
                p.choose(&admit["has_tokens"], |p| {
                    p.prefill(&admit["token_ids"], &admit["token_count"], true)
                })?;
            }
            3 => {
                p.choose(&admit["open_audio"], |p| {
                    p.close_assistant()?;
                    p.reset("encoder.");
                    p.reset("input.");
                    p.prefill("audio.open", "audio.open.count", true)
                })?;
                p.mel("request.audio", false)?;
            }
            4 => p.choose(&admit["close_audio"], |p| {
                p.mel("empty.pcm", true)?;
                p.prefill("audio.close", "audio.close.count", true)
            })?,
            6 => {
                p.close_assistant()?;
                p.choose(&admit["has_tokens"], |p| {
                    p.prefill(&admit["token_ids"], &admit["token_count"], true)
                })?;
                p.interleave("begin", "request.tokens", "empty.codes")?;
                p.reset("codec.");
                p.reset("output.");
                p.reset("rng");
                p.current.insert("speech_closed".into(), "true".into());
                p.current.insert("assistant.open".into(), "true".into());
                p.current.insert("assistant.ended".into(), "false".into());
            }
            8 => {
                p.choose(&was_receiving, |p| {
                    p.prefill("audio.close", "audio.close.count", true)
                })?;
                p.interleave("cancel", "empty.tokens", "empty.codes")?;
            }
            _ => {
                let idle = p.idle()?;
                p.steps.push(idle);
            }
        }
        cases.insert(
            op.to_string(),
            WorkflowStep::Sequence {
                steps: p.steps.split_off(start),
            },
        );
        case_values.insert(op.to_string(), p.current.clone());
    }
    p.current = base;
    let mut phi = BTreeMap::new();
    for cell in p.current.keys().cloned().collect::<Vec<_>>() {
        let next = p.name();
        p.values
            .insert(next.clone(), p.state[&cell].contract.clone());
        phi.insert(
            next.clone(),
            WorkflowBranchOutput {
                cases: case_values
                    .iter()
                    .map(|(op, values)| (op.clone(), values[&cell].clone()))
                    .collect(),
                default: None,
            },
        );
        p.current.insert(cell, next);
    }
    p.steps.push(WorkflowStep::Branch {
        predicate: admit["operation"].clone(),
        cases,
        default: None,
        outputs: phi,
    });
    p.choose(&admit["generate"], |p| {
        let slot = p.current["slot"].clone();
        let base = p.current.clone();
        let start = p.steps.len();
        p.text_slot()?;
        let text = p.current.clone();
        let text_steps = p.steps.split_off(start);
        p.current = base;
        let start = p.steps.len();
        p.audio_slot()?;
        let audio = p.current.clone();
        let audio_steps = p.steps.split_off(start);
        let mut outputs = BTreeMap::new();
        for cell in p.current.keys().cloned().collect::<Vec<_>>() {
            let value = p.name();
            p.values
                .insert(value.clone(), p.state[&cell].contract.clone());
            outputs.insert(
                value.clone(),
                WorkflowBranchOutput {
                    cases: BTreeMap::from([
                        ("0".into(), text[&cell].clone()),
                        ("1".into(), audio[&cell].clone()),
                    ]),
                    default: None,
                },
            );
            p.current.insert(cell, value);
        }
        p.steps.push(WorkflowStep::Branch {
            predicate: slot,
            cases: BTreeMap::from([
                ("0".into(), WorkflowStep::Sequence { steps: text_steps }),
                ("1".into(), WorkflowStep::Sequence { steps: audio_steps }),
            ]),
            default: None,
            outputs,
        });
        Ok(())
    })?;
    let speech_open = p.invert(&p.current["speech_closed"].clone())?;
    let result = p.adapter(
        "finish",
        &[
            ("state", p.current["turn"].clone()),
            ("active", p.current["active"].clone()),
            ("operation", "request.operation".into()),
            ("budget", "request.output_token_budget".into()),
            ("generated", admit["generate"].clone()),
            ("speech_open", speech_open),
        ],
        &[
            ("active", scalar("bool")),
            ("done", scalar("bool")),
            ("needs_input", scalar("bool")),
            ("output_tokens", scalar("int64")),
            ("flush", scalar("bool")),
            ("output_limit_reached", scalar("bool")),
        ],
        &[],
    )?;
    p.current.insert("active".into(), result["active"].clone());
    p.choose(&result["flush"], |p| {
        p.synthesis("empty.polar", true)?;
        p.current.insert("speech_closed".into(), "true".into());
        Ok(())
    })?;
    for role in ["tokens", "audio"] {
        p.publish(
            &p.current[&format!("emitted.{role}")].clone(),
            role,
            WorkflowEmitMode::Replace,
        );
    }
    for role in [
        "done",
        "needs_input",
        "output_tokens",
        "output_limit_reached",
    ] {
        p.publish(&result[role], role, WorkflowEmitMode::Replace);
    }
    p.publish(
        &p.current["prompt_count"].clone(),
        "prompt_tokens",
        WorkflowEmitMode::Replace,
    );
    let carried = p
        .current
        .iter()
        .map(|(cell, next)| WorkflowCarry {
            cell: cell.clone(),
            initial: None,
            next: next.clone(),
        })
        .collect();
    let steps = vec![WorkflowStep::Loop {
        setup: vec![],
        steps: p.steps,
        continue_when: "true".into(),
        max_iterations: "one".into(),
        termination: WorkflowLoopTermination::Predicate,
        iteration: None,
        carried,
        carried_groups: Vec::new(),
    }];
    let outputs=[
        ("tokens",tensor("int64",&[-1])),("audio",tensor("float32",&[-1])),
        ("done",scalar("bool")),("needs_input",scalar("bool")),("prompt_tokens",scalar("int64")),("output_tokens",scalar("int64")),("output_limit_reached",scalar("bool")),
    ].into_iter().map(|(name,mut contract)| {
        if matches!(name,"tokens"|"audio") {
            contract.shape=vec![TensorDimension::Symbol(format!("{name}_samples"))];
        }
        (name.to_string(),serde_json::json!({"contract":contract,"role":"tensor","family":{"kind":"materialized"},"stage":"pre_adapter"}))
    }).collect::<BTreeMap<_,_>>();
    serde_json::from_value(serde_json::json!({
        "manifest":{"adapter_abis":{"onnx-genai.streaming-audio":"1"}},
        "publication_mode":"commit_only","inputs":p.inputs,"outputs":outputs,
        "components":p.components,"state":p.state,"steps":steps
    }))
    .context("construct complete source-authored native audio quantum workflow")
}
