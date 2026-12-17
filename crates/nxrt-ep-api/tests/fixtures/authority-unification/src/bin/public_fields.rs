fn main() {
    let _forged = nxrt_session::executor::ExecutorArtifactConfig {
        policy: unsafe { std::mem::zeroed() },
        executor: nxrt_ep_api::executor_artifacts::ExecutorInstanceId::UNSCOPED,
        generation: nxrt_ep_api::executor_artifacts::ExecutorArtifactGeneration::from_raw(
            1,
        ),
    };
}
