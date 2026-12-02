//! Backend-independent proposer graph execution and the explicit ORT adapter.
use crate::session_owner::OrtSessionOwner;
use crate::{GraphIo, IoBinding, MemoryInfo, OrtError, Result, TensorInfo, Value};
/// Execute the declared head graph. KV and recurrent state remain owned by
/// the decode session, independently of the selected graph backend.
pub trait ProposerGraphExecution: GraphIo {
    fn run(&mut self, inputs: &[(&str, &Value)]) -> Result<Vec<Value>>;
    /// Explicit host boundary required by the public proposal/projection API.
    /// Device executors materialize only requested hidden/state outputs here;
    /// KV values remain opaque and can stay on their original device.
    fn materialize_f32_on_host(&self, value: &Value) -> Result<Vec<f32>> {
        value.to_vec_f32_lossy()
    }
}

pub(crate) struct OrtProposerGraphExecution<'a> {
    // The binding releases before its session owner.
    binding: IoBinding<'a>,
    session: OrtSessionOwner<'a>,
}
impl<'a> OrtProposerGraphExecution<'a> {
    pub(crate) fn new(session: OrtSessionOwner<'a>) -> Result<Self> {
        Ok(Self {
            binding: session.binding()?,
            session,
        })
    }
}
impl GraphIo for OrtProposerGraphExecution<'_> {
    fn inputs(&self) -> &[TensorInfo] {
        self.session.inputs()
    }
    fn outputs(&self) -> &[TensorInfo] {
        self.session.outputs()
    }
    fn input_names(&self) -> &[String] {
        self.session.input_names()
    }
    fn output_names(&self) -> &[String] {
        self.session.output_names()
    }
}
impl ProposerGraphExecution for OrtProposerGraphExecution<'_> {
    fn run(&mut self, inputs: &[(&str, &Value)]) -> Result<Vec<Value>> {
        self.binding.clear()?;
        let result = (|| {
            for (name, value) in inputs {
                self.binding.bind_input(name, value)?;
            }
            for name in self.session.output_names() {
                self.binding
                    .bind_output_to_device(name, &MemoryInfo::cpu()?)?;
            }
            self.session.run_with_binding(&self.binding)?;
            self.binding.output_values()
        })();
        // Release references before the caller's temporary input storage drops,
        // including on errors. Returned output owners survive binding clear.
        let cleanup = self.binding.clear();
        match (result, cleanup) {
            (Ok(outputs), Ok(())) => Ok(outputs),
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Err(source), Err(cleanup)) => Err(OrtError::Context {
                operation: format!(
                    "Proposer graph execution failed and clearing its reference binding also failed: {cleanup}; rebuild the head runner"
                ),
                source: Box::new(source),
            }),
        }
    }
}
