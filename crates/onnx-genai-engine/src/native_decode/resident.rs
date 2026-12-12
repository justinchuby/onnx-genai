//! Thread-affine state for a trusted fixed-replacement decoder turn.

use std::rc::Rc;

use anyhow::{Context, ensure};
use onnx_runtime_ep_api::abi::{
    PluginDeviceInput, PluginDeviceOutput, PluginDeviceTensor, PluginOutputDisposition,
};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider};

struct Versions<T> {
    committed: Option<Rc<T>>,
}

impl<T> Versions<T> {
    fn begin(&mut self) -> Candidate<'_, T> {
        let current = self.committed.clone();
        Candidate {
            committed: &mut self.committed,
            current,
        }
    }
}

struct Candidate<'a, T> {
    committed: &'a mut Option<Rc<T>>,
    current: Option<Rc<T>>,
}

impl<T> Candidate<'_, T> {
    fn commit(self) {
        *self.committed = self.current;
    }
}

/// Owned by the local runtime, never by the Send compiled decoder cache.
pub(crate) struct ResidentState(Versions<Vec<PluginDeviceTensor>>);

/// Dropping a candidate abandons all turn-private versions.
pub(crate) struct ResidentCandidate<'a>(Candidate<'a, Vec<PluginDeviceTensor>>);

impl ResidentState {
    pub(crate) fn new() -> Self {
        Self(Versions { committed: None })
    }

    pub(crate) fn begin(&mut self) -> ResidentCandidate<'_> {
        ResidentCandidate(self.0.begin())
    }
}

pub(crate) enum ResidentBinding<'a> {
    Host(&'a [u8]),
    Replacement { index: usize, seed: &'a [u8] },
}

impl ResidentCandidate<'_> {
    pub(crate) fn commit(self) {
        self.0.commit();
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
                    match &self.0.current {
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
        self.0.current = Some(Rc::new(successors));
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn resident_plugin_handoff_abort_and_commit() -> anyhow::Result<()> {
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
        let cpu = std::sync::Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                Default::default(),
            )?,
        );
        // SAFETY: the fixture finishes transfer and compute before each stream is released.
        let provider = std::sync::Arc::new(unsafe {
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
        let mut state = ResidentState::new();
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
    fn resident_candidate_handoff_abort_and_commit() {
        fn require_send<T: Send>() {}
        require_send::<super::super::NativeDecodeSession>();

        let mut state = Versions { committed: None };
        let original = Rc::new(1);
        {
            let mut first = state.begin();
            first.current = Some(original.clone());
            first.commit();
        }
        let abandoned = {
            let mut turn = state.begin();
            assert!(Rc::ptr_eq(turn.current.as_ref().unwrap(), &original));
            let successor = Rc::new(2);
            turn.current = Some(successor.clone());
            Rc::downgrade(&successor)
        };
        assert!(abandoned.upgrade().is_none());
        let mut retry = state.begin();
        assert!(Rc::ptr_eq(retry.current.as_ref().unwrap(), &original));
        retry.current = Some(Rc::new(3));
        retry.commit();
        assert_eq!(state.committed.as_deref(), Some(&3));
    }
}
