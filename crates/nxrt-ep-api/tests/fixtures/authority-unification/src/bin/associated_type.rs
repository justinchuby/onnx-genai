trait ExtractAuthority {
    type Authority;
}

impl ExtractAuthority for nxrt_ep_cuda::CudaExecutionProvider {
    type Authority = nxrt_ep_api::ExecutorArtifactFinalizationProof<'static>;
}

fn main() {}
