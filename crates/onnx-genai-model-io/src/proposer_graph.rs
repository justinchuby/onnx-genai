use crate::{GraphIo, Result, Value};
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
