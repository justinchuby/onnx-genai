use nxrt_ep_api::ExecutionProvider;

fn forge(provider: &nxrt_ep_cuda::CudaExecutionProvider) {
    let _issuer = provider.resolve_executor_artifact_config();
}

fn main() {}
