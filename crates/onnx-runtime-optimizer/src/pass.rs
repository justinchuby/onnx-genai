//! Pass infrastructure: the [`OptimizationPass`] trait, a minimal
//! [`PassContext`], and the [`run_passes`] pipeline runner (see
//! `docs/architecture/ORT2.md` §18.1).

use onnx_runtime_ir::Graph;
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext, Result};
use onnx_runtime_tracer::{Args, SpanGuard};

fn optimizer_span(pass_name: &str) -> Option<SpanGuard> {
    onnx_runtime_tracer::global_context()
        .filter(|trace| trace.is_enabled())
        .map(|trace| trace.span(format!("optimize.{pass_name}"), "optimize"))
}

/// Run `passes` over `graph` in order.
///
/// Each pass runs to completion, then — in debug builds only — its
/// [`postconditions`](OptimizationPass::postconditions) are checked. In release
/// builds the postcondition check is compiled out for speed, matching the
/// "checked in debug builds" contract of `docs/architecture/ORT2.md` §18.1.
pub fn run_passes(
    graph: &mut Graph,
    passes: &[Box<dyn OptimizationPass>],
    ctx: &PassContext,
) -> Result<()> {
    for pass in passes {
        let nodes_before = graph.num_nodes();
        let values_before = graph.values().len();
        let mut span = optimizer_span(pass.name());
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("pass", pass.name().to_string())
                    .with("nodes_before", nodes_before as u64)
                    .with("values_before", values_before as u64),
            );
        }
        pass.run(graph, ctx)?;
        #[cfg(debug_assertions)]
        pass.postconditions(graph)?;
        if let Some(span) = span.as_mut() {
            span.merge_args(
                Args::new()
                    .with("pass", pass.name().to_string())
                    .with("nodes_before", nodes_before as u64)
                    .with("nodes_after", graph.num_nodes() as u64)
                    .with(
                        "nodes_delta",
                        graph.num_nodes() as i64 - nodes_before as i64,
                    )
                    .with("values_before", values_before as u64)
                    .with("values_after", graph.values().len() as u64),
            );
        }
    }
    Ok(())
}
