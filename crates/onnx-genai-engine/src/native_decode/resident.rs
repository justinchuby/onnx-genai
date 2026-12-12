//! Thread-affine state for a trusted fixed-replacement decoder turn.

use std::{cell::RefCell, rc::Rc};

use anyhow::{Context, ensure};
use onnx_runtime_ep_api::abi::{
    PluginDeviceInput, PluginDeviceOutput, PluginDeviceTensor, PluginOutputDisposition,
};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider};

use super::*;

pub(super) struct ResidentPlan {
    provider: Arc<PluginExecutionProvider>,
    replacements: Vec<Option<usize>>,
    logits_slot: usize,
    logits_shape: Vec<usize>,
}

impl NativeDecodeSession {
    pub(super) fn configure_resident_plan(
        &mut self,
        provider: Arc<PluginExecutionProvider>,
        io: &onnx_genai_metadata::DecoderAbi,
    ) -> anyhow::Result<()> {
        ensure!(
            !self.kv_inputs.is_empty()
                && self.state_bindings.replacements().count() == self.kv_inputs.len()
                && self.hidden_output.is_none()
                && self.cuda.is_none()
                && self.compact_gqa.is_empty()
                && self.prefix_window.is_none()
                && self.step_inputs.iter().all(|binding| !matches!(
                    binding.source,
                    NativeStepInputSource::InputsEmbeds | NativeStepInputSource::Routed
                )),
            "trusted Device decoder requires fixed replacement state, token inputs and logits only; select Host for other decoder contracts"
        );
        for name in &self.kv_inputs {
            ensure!(
                io.state_groups
                    .iter()
                    .flat_map(|group| &group.ports)
                    .any(|port| &port.input == name
                        && port.initializer.is_some()
                        && port.recurrence == onnx_genai_metadata::ShapeRecurrence::Invariant),
                "trusted Device decoder state input '{name}' requires an authored invariant replacement and initial value"
            );
        }
        let outputs = self.session.outputs();
        let logits_slot = outputs.iter().position(|port| port.name == self.logits)
            .context("trusted Device decoder is missing its resolved logits output; check decoder I/O metadata")?;
        ensure!(
            outputs.len() == self.kv_inputs.len() + 1,
            "trusted Device decoder requires exactly one logits output and one output per replacement state port"
        );
        let logits = &outputs[logits_slot];
        let logits_shape = onnx_runtime_ir::as_static_shape(&logits.shape)
            .context("trusted Device decoder logits must have a fixed single-token shape")?;
        ensure!(
            logits.dtype == DataType::Float32
                && matches!(logits_shape.as_slice(), [1, width] | [1, 1, width] if *width > 0),
            "trusted Device decoder requires fixed single-row FP32 logits"
        );
        let replacements = self.session.inputs().iter().map(|input| {
            if !self.kv_inputs.contains(&input.name) {
                return Ok(None);
            }
            let slot = outputs.iter().position(|out| self.present_to_past.get(&out.name) == Some(&input.name))
                .with_context(|| format!("trusted Device decoder has no successor for replacement port '{}'; check decoder I/O metadata", input.name))?;
            ensure!(slot != logits_slot && input.shape == outputs[slot].shape
                && input.dtype == outputs[slot].dtype && onnx_runtime_ir::as_static_shape(&input.shape).is_some(),
                "trusted Device decoder replacement '{}' must match its successor's fixed shape and dtype", input.name);
            Ok(Some(if slot > logits_slot { slot - 1 } else { slot }))
        }).collect::<anyhow::Result<Vec<_>>>()?;
        self.resident_plan = Some(ResidentPlan {
            provider,
            replacements,
            logits_slot,
            logits_shape,
        });
        Ok(())
    }

    pub(crate) fn has_resident_plan(&self) -> bool {
        self.resident_plan.is_some()
    }

    pub(super) fn resident_next_logits(
        &mut self,
        candidate: &mut ResidentCandidate,
        pending: &[TokenId],
    ) -> anyhow::Result<LogitsRow> {
        let plan = self
            .resident_plan
            .as_ref()
            .context("missing trusted Device decoder plan; reload the model")?;
        let mut logits = None;
        for token in pending {
            let next = self
                .current_len
                .checked_add(1)
                .context("trusted Device decoder position overflow; shorten the conversation")?;
            self.check_fixed_attention_context(self.current_len, 1)?;
            let mut tensors = self.prepare_cpu_step_inputs(
                std::slice::from_ref(token),
                self.current_len,
                next,
                &[],
                true,
            )?;
            if candidate.current.is_none() {
                for name in &self.kv_inputs {
                    tensors.push((name.clone(), self.make_empty_past(name)?));
                }
            }
            let bindings = self.session.inputs().iter().zip(&plan.replacements).map(|(input, slot)| {
                let host = || tensors.iter().find(|(name, _)| *name == input.name)
                    .with_context(|| format!("trusted Device decoder input '{}' has no Host value; check decoder I/O metadata", input.name))
                    .and_then(|(_, tensor)| Ok(tensor.try_as_host_bytes()?));
                match slot {
                    None => Ok(ResidentBinding::Host(host()?)),
                    Some(index) => Ok(ResidentBinding::Replacement {
                        index: *index, seed: if candidate.current.is_none() { host()? } else { &[] },
                    }),
                }
            }).collect::<anyhow::Result<Vec<_>>>()?;
            let bytes =
                candidate.step(&plan.provider, &self.session, &bindings, plan.logits_slot)?;
            let tensor = self.session.host_tensor_allocator()?.from_raw(
                DataType::Float32,
                plan.logits_shape.clone(),
                &bytes,
            )?;
            logits = LogitsBatch::from_host_rows(tensor::extract_logits(&tensor)?).pop();
            self.current_len = next;
        }
        logits.context("trusted Device decoder requires a nonempty pending token suffix")
    }
}

type Owners = Rc<Vec<PluginDeviceTensor>>;

/// Owned by the local runtime, never by the Send compiled decoder cache.
#[derive(Default)]
pub(crate) struct ResidentState(Rc<RefCell<Option<Owners>>>);

/// Dropping a candidate abandons all turn-private versions.
pub(crate) struct ResidentCandidate {
    committed: Rc<RefCell<Option<Owners>>>,
    current: Option<Owners>,
}

impl ResidentState {
    pub(crate) fn begin(&self) -> ResidentCandidate {
        ResidentCandidate {
            committed: self.0.clone(),
            current: self.0.borrow().clone(),
        }
    }
}

pub(crate) enum ResidentBinding<'a> {
    Host(&'a [u8]),
    Replacement { index: usize, seed: &'a [u8] },
}

impl ResidentCandidate {
    pub(crate) fn commit(self) {
        *self.committed.borrow_mut() = self.current;
    }

    /// `index` addresses resident successors in Session output order, excluding logits.
    pub(crate) fn step(
        &mut self,
        provider: &PluginExecutionProvider,
        session: &InferenceSession,
        bindings: &[ResidentBinding<'_>],
        logits_slot: usize,
    ) -> anyhow::Result<Vec<u8>> {
        let output_count = session.outputs().len();
        ensure!(
            logits_slot < output_count,
            "resolved logits slot {logits_slot} is outside the trusted decoder's {output_count} outputs; check decoder I/O metadata"
        );
        let mut dispositions = vec![PluginOutputDisposition::Resident; output_count];
        dispositions[logits_slot] = PluginOutputDisposition::Host;
        let inputs = bindings
            .iter()
            .map(|binding| match *binding {
                ResidentBinding::Host(bytes) => Ok(PluginDeviceInput::Host(bytes)),
                ResidentBinding::Replacement { index, seed } => {
                    ensure!(index < output_count - 1, "replacement index {index} does not name a resident decoder output; check decoder I/O metadata");
                    match &self.current {
                        None => Ok(PluginDeviceInput::Host(seed)),
                        Some(current) => current
                            .get(index)
                            .map(PluginDeviceInput::Resident)
                            .with_context(|| format!("resident decoder has no successor at index {index}; reload the decoder")),
                    }
                }
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let outputs = provider
            .run_partition_with_output_dispositions(session, inputs, &dispositions)
            .context("execute trusted resident decoder partition; check Device plugin support for the complete decoder graph")?;
        let mut logits = None;
        let mut successors = Vec::with_capacity(output_count - 1);
        for (slot, output) in outputs.into_iter().enumerate() {
            match output {
                PluginDeviceOutput::Host(bytes) if slot == logits_slot => logits = Some(bytes),
                PluginDeviceOutput::Resident(owner) if slot != logits_slot => {
                    successors.push(owner)
                }
                _ => anyhow::bail!(
                    "trusted decoder returned the wrong disposition at output {slot}; check plugin output bindings"
                ),
            }
        }
        let logits = logits
            .context("trusted decoder omitted resolved logits; check plugin output bindings")?;
        ensure!(
            successors.len() == output_count - 1,
            "trusted decoder omitted recurrent successors; check plugin output bindings"
        );
        self.current = Some(Rc::new(successors));
        Ok(logits)
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn fixture_decoder(
    governor: &crate::EngineResourceGovernor,
) -> anyhow::Result<(tempfile::TempDir, NativeDecodeSession)> {
    use onnx_genai_metadata::{
        BatchLayout, DecoderAbi, DecoderStateGroup, DecoderStateInitializer,
        DecoderStateInitializerOrigin, DecoderStatePort, LiteralValue, LoopStatePair, ScalarValue,
        ShapeRecurrence, StateAliasing, StateKind, StateUpdate, TensorContract, TensorDimension,
    };
    let (directory, library) = tests::fixture_library()?;
    let model = directory.path().join("decoder.onnx.textproto");
    std::fs::write(
        &model,
        r#"
        ir_version: 10
        opset_import { domain: "" version: 13 }
        graph {
            name: "resident-decoder"
            node { input: "ids" output: "logits" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
            node { input: "state" input: "logits" output: "next" op_type: "Add" }
            input { name: "ids" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
            input { name: "state" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
            output { name: "logits" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
            output { name: "next" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
        }
    "#,
    )?;
    let contract = TensorContract {
        dtype: "float32".into(),
        shape: vec![TensorDimension::Fixed(1), TensorDimension::Fixed(1)],
        optional: false,
        batch_layout: BatchLayout::Shared,
        padding: vec![],
    };
    let io = DecoderAbi {
        token_input: Some("ids".into()),
        logits_output: Some("logits".into()),
        state_pairs: Some(vec![LoopStatePair {
            input: "state".into(),
            output: "next".into(),
        }]),
        state_groups: vec![DecoderStateGroup {
            name: "carry".into(),
            kind: StateKind::Recurrent,
            properties: None,
            sequence_axis: None,
            layout: "scalar".into(),
            aliasing: StateAliasing::Forbidden,
            update: Some(StateUpdate::Replace),
            reuse: Default::default(),
            capabilities: Default::default(),
            ports: vec![DecoderStatePort {
                contract: contract.clone(),
                recurrence: ShapeRecurrence::Invariant,
                maximum_extent: None,
                initializer: Some(DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract,
                    value: LiteralValue::Scalar(ScalarValue::Float(7.)),
                }),
                role: None,
                layer: None,
                batch_axis: None,
                input: "state".into(),
                output: "next".into(),
            }],
        }],
        ..Default::default()
    };
    // SAFETY: the fixture finishes transfer and compute before each stream is released.
    let trusted = unsafe {
        crate::TrustedDevicePlugin::new(
            library,
            Some("resident-mixed".into()),
            "fixture".into(),
            "custom:42".into(),
            Default::default(),
            true,
        )
    };
    let decoder = NativeDecodeSession::load_with_resources(
        crate::native_model_source::NativeModelSource::File(model),
        crate::NativeDecodeDevice::TrustedDevicePlugin(trusted),
        NativeDecodeLoadOptions {
            onnx_load_limits: &Default::default(),
            state_scope: crate::ProcessorAllocationScope::external_host(
                Arc::new(governor.memory().clone()),
                &governor.process_memory_manager(),
            )?,
            parameter_overlay_sources: &[],
            external_mapping_admission: Some(governor.mapping_admission()),
            keyed_weight_files: &[],
            cpu_resources: governor.cpu_memory_resources(Default::default()),
            #[cfg(feature = "native-cuda")]
            cuda_offload_policy: None,
            #[cfg(feature = "native-cuda")]
            cuda_memory_governor: Arc::new(governor.memory().clone()),
            #[cfg(feature = "native-cuda")]
            process_memory_manager: governor.process_memory_manager(),
            io: Some(&io),
            metadata_max_len: Some(16),
            key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
            decode_precision: onnx_runtime_session::DecodePrecision::Model,
            decode_batch: Some(1),
        },
    )?;
    Ok((directory, decoder))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub(super) fn fixture_library() -> anyhow::Result<(tempfile::TempDir, std::path::PathBuf)> {
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let directory = tempfile::tempdir()?;
        let library = directory.path().join("fixture.so");
        ensure!(
            std::process::Command::new("cc")
                .args(["-shared", "-fPIC", "-I"])
                .arg(crates.join("onnx-genai-ort/ort-sys/third_party/onnxruntime/include"))
                .arg(crates.join("onnx-runtime-session/tests/fixtures/plugin_device_profile.c"))
                .arg("-o")
                .arg(&library)
                .status()?
                .success(),
            "compile the resident Device plugin fixture with cc"
        );
        Ok((directory, library))
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn resident_plugin_handoff_abort_and_commit() -> anyhow::Result<()> {
        let (directory, library) = fixture_library()?;
        let cpu = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                Default::default(),
            )?,
        );
        // SAFETY: the fixture finishes transfer and compute before each stream is released.
        let provider = Arc::new(unsafe {
            PluginExecutionProvider::new_trusted_device(
                library,
                Some("resident-mixed".into()),
                "fixture",
                "custom:42",
                cpu,
                Default::default(),
                true,
            )?
        });
        let model = directory.path().join("decoder.onnx.textproto");
        std::fs::write(
            &model,
            r#"
            ir_version: 10
            opset_import { domain: "" version: 13 }
            graph {
                name: "resident-turn"
                node { input: "state" output: "next" op_type: "Neg" }
                node { input: "next" output: "logits" op_type: "Neg" }
                input { name: "state" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
                output { name: "next" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
                output { name: "logits" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
            }
        "#,
        )?;
        let session = InferenceSession::builder()
            .model(model)
            .device(onnx_runtime_session::DevicePreference::Cpu)
            .execution_provider(provider.clone())
            .build()?;
        let seed = 7_f32.to_ne_bytes();
        let bindings = [ResidentBinding::Replacement {
            index: 0,
            seed: &seed,
        }];
        let state = ResidentState::default();
        let mut first = state.begin();
        assert_eq!(first.step(&provider, &session, &bindings, 1)?, seed);
        first.commit();
        {
            let mut abort = state.begin();
            assert_eq!(
                abort.step(&provider, &session, &bindings, 1)?,
                8_f32.to_ne_bytes()
            );
            assert_eq!(
                abort.step(&provider, &session, &bindings, 1)?,
                9_f32.to_ne_bytes()
            );
        }
        let mut retry = state.begin();
        assert_eq!(
            retry.step(&provider, &session, &bindings, 1)?,
            8_f32.to_ne_bytes()
        );
        retry.commit();
        assert_eq!(
            state.begin().step(&provider, &session, &bindings, 1)?,
            9_f32.to_ne_bytes()
        );
        Ok(())
    }

    #[test]
    fn resident_decoder_keeps_compiled_session_send() {
        fn require_send<T: Send>() {}
        require_send::<super::super::NativeDecodeSession>();
    }
}
