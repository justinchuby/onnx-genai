use std::path::Path;
use std::sync::Arc;

use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::{Graph, graph_rewrite::InitializerResolver};
use nxrt_loader::WeightStore;
use nxrt_shape_inference::{InferenceRegistry, MergePolicy};

use crate::Result;

pub struct WeightStoreInitializerResolver<T>(pub T);

impl<T: std::borrow::Borrow<WeightStore> + Send + Sync> InitializerResolver
    for WeightStoreInitializerResolver<T>
{
    fn retained_bytes(&self, weight: &nxrt_ir::WeightRef) -> Option<nxrt_ir::TensorBytes> {
        self.0.borrow().retained_bytes(weight)
    }
    fn bytes<'a>(&'a self, weight: &'a nxrt_ir::WeightRef) -> Option<&'a [u8]> {
        self.0.borrow().bytes(weight)
    }
}

pub fn run_ep_scoped_passes(
    graph: &mut Graph,
    weights: &Arc<WeightStore>,
    ep: &dyn ExecutionProvider,
    model_path: Option<&Path>,
    preserve_single_opset: bool,
) -> Result<()> {
    let mut passes = ep.partition_preparation_passes();
    passes.extend(ep.custom_passes());
    if passes.is_empty() {
        return Ok(());
    }

    let resolver = Arc::new(WeightStoreInitializerResolver(Arc::clone(weights)));
    let mut context =
        nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(resolver);
    if let Some(path) = model_path {
        context = context.with_model_path(path);
    }
    if preserve_single_opset {
        context = context.with_serializable_graph();
    }
    if preserve_single_opset && crate::validate_ep_context_opsets(graph).is_ok() {
        for pass in passes {
            let snapshot = graph.clone();
            nxrt_optimizer::run_passes(graph, &[pass], &context)?;
            if crate::validate_ep_context_opsets(graph).is_err() {
                *graph = snapshot;
            }
        }
    } else {
        nxrt_optimizer::run_passes(graph, &passes, &context)?;
    }

    // Re-infer on a clone: a data-dependent error still belongs to execution,
    // and failed inference must not leave the rewritten graph partially updated.
    let registry = InferenceRegistry::native_runtime_registry();
    let opset_imports = graph.opset_imports().clone();
    let mut refreshed = graph.clone();
    if registry
        .infer_graph(&mut refreshed, &opset_imports, MergePolicy::Permissive)
        .is_ok()
    {
        *graph = refreshed;
        nxrt_loader::validate_split_to_sequence_nodes(graph)?;
    }
    Ok(())
}
