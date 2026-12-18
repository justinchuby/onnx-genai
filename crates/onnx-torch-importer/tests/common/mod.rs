use nxrt_session::{DevicePreference, InferenceSession};
use onnx_torch_importer::ImportedProgram;

#[track_caller]
pub fn native_cpu_session(imported: ImportedProgram) -> InferenceSession {
    InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .build()
        .expect("imported graph and weights should build a native CPU session")
}
