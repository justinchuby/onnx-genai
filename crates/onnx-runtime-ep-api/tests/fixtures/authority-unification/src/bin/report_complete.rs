use onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactState;

fn main() {
    let _forged = ExecutorArtifactState::Complete {
        route_residency: ExecutorArtifactState::Declined,
    };
}
