use std::ffi::CString;
use std::path::PathBuf;

use onnx_runtime_ep_api::abi::{OrtGraphView, PluginLibrary, PluginSessionOptions};
use onnx_runtime_ir::FrozenGraph;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let model = PathBuf::from(
        args.next()
            .ok_or("usage: query_plugin_claims <model.onnx> <plugin.dylib> [registration-name] [key=value ...]")?,
    );
    let plugin = PathBuf::from(
        args.next()
            .ok_or("usage: query_plugin_claims <model.onnx> <plugin.dylib> [registration-name] [key=value ...]")?,
    );
    let mut registration_name = None;
    let mut options = Vec::new();
    for arg in args {
        let s = arg.to_string_lossy();
        if let Some((k, v)) = s.split_once('=') {
            options.push((k.to_owned(), v.to_owned()));
        } else if registration_name.is_none() {
            registration_name = Some(CString::new(s.as_bytes())?);
        }
    }

    let (model_graph, weights) = onnx_runtime_loader::load_model_with_weights(
        &model,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    struct Resolver(std::sync::Arc<onnx_runtime_loader::WeightStore>);
    impl onnx_runtime_ir::graph_rewrite::InitializerResolver for Resolver {
        fn bytes<'a>(&'a self, weight: &'a onnx_runtime_ir::WeightRef) -> Option<&'a [u8]> {
            self.0.bytes(weight)
        }
        fn retained_bytes(
            &self,
            weight: &onnx_runtime_ir::WeightRef,
        ) -> Option<onnx_runtime_ir::TensorBytes> {
            self.0.retained_bytes(weight)
        }
    }
    let resolver = Resolver(weights);
    let graph = FrozenGraph::build(model_graph)?;
    let graph_view = graph.view();
    let view = OrtGraphView::new(&graph_view);
    // SAFETY: the user explicitly selected this native plugin.
    let mut plugin = unsafe { PluginLibrary::open(&plugin) }?;
    if !options.is_empty() {
        plugin = plugin.with_session_config(PluginSessionOptions::new(options)?);
    }
    let claims =
        view.query_plugin_capabilities(&plugin, registration_name.as_deref(), Some(&resolver))?;

    println!("claims={}", claims.len());
    for (i, claim) in claims.iter().enumerate() {
        let names: Vec<_> = claim
            .node_ids
            .iter()
            .map(|&id| {
                let node = graph_view.graph().node(id);
                if node.name.is_empty() {
                    format!("#{}:{}", id.0, node.op_type)
                } else {
                    format!("#{}:{}:{}", id.0, node.op_type, node.name)
                }
            })
            .collect();
        println!(
            "claim[{i}] nodes={} inputs={} outputs={}",
            claim.node_ids.len(),
            claim.input_values.len(),
            claim.output_values.len()
        );
        println!("  {}", names.join(", "));
    }
    Ok(())
}
