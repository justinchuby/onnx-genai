use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::Graph;

fn forge(provider: &dyn ExecutionProvider, graph: &Graph) {
    let _accepted = provider.finalize_executor_artifacts(graph);
}

fn main() {}
