//! Session-side EPContext admission and export.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use nxrt_ep_api::{EpContext, EpId, ExecutionProvider};
pub use nxrt_executor::EpContextPlacement;
use nxrt_ir::{Graph, NodeId};
use nxrt_loader::{
    EpContextDumpConfig, EpContextPartition, Model, dump_ep_context, ep_context_nodes,
    resolve_ep_context,
};

use crate::error::{Result, SessionError};

/// Restore compiled contexts using the caller-selected provider registry.
pub fn load_ep_context_nodes(
    graph: &Graph,
    model_dir: &Path,
    eps: &[(EpId, &dyn ExecutionProvider)],
) -> Result<EpContextPlacement> {
    Ok(nxrt_executor::restore_ep_context_nodes(
        graph, model_dir, eps,
    )?)
}

/// Pre-validate `com.microsoft::EPContext` nodes recursively across the root
/// graph and all nested subgraphs before handing them to an ORT plugin EP's
/// `GetCapability`/`Compile` callbacks: every `main_context=1` external sidecar
/// path must pass the loader's model-relative containment and readability
/// checks, and every `main_context=0` reference must have a primary context
/// (`main_context=1`) for the same `source` (allowing distinct `partition_name`
/// values across multi-partition plugin contexts).
pub(crate) fn validate_ep_context_nodes_before_plugin(
    graph: &Graph,
    model_dir: &Path,
) -> Result<()> {
    fn collect_and_validate(
        graph: &Graph,
        model_dir: &Path,
        primary_sources: &mut HashSet<Option<String>>,
        secondaries: &mut Vec<(Option<String>, Option<String>)>,
    ) -> Result<()> {
        for node in ep_context_nodes(graph) {
            if node.main_context {
                let _ = resolve_ep_context(model_dir, &node)?;
                primary_sources.insert(node.source.map(str::to_owned));
            } else {
                secondaries.push((
                    node.source.map(str::to_owned),
                    node.partition_name.map(str::to_owned),
                ));
            }
        }
        for sub in graph.subgraphs().values() {
            collect_and_validate(sub, model_dir, primary_sources, secondaries)?;
        }
        Ok(())
    }

    let mut primary_sources = HashSet::new();
    let mut secondaries = Vec::new();
    collect_and_validate(graph, model_dir, &mut primary_sources, &mut secondaries)?;
    for (source_key, partition_name) in secondaries {
        if !primary_sources.contains(&source_key) {
            return Err(SessionError::DanglingEpContext {
                source_key,
                partition_name,
            });
        }
    }
    Ok(())
}

// ── EPContext DUMP / WRITER path (§55.4) ──────────────────────────────────────

/// One compiled partition the session hands to the EPContext writer (§55.4).
///
/// The session owns compilation and partition boundaries; it names the owning
/// EP and the graph nodes that EP compiled. The driver ([`dump_session_ep_context`])
/// pulls the compiled blob + SDK version from the EP via
/// [`ExecutionProvider::save_context`] and the `source` key from
/// [`ExecutionProvider::context_source_keys`] — nothing is hardcoded (§55.6).
pub struct CompiledPartition<'a> {
    /// The EP that compiled this partition (and owns its context).
    pub ep: &'a dyn ExecutionProvider,
    /// The ORT-partition name emitted as the node's `partition_name` attribute.
    pub partition_name: String,
    /// The graph nodes this partition covers (replaced by one EPContext node).
    pub covered_nodes: Vec<NodeId>,
}

/// Drive the §55.4 dump path: serialise `model` to a `*_ctx.onnx` context-cache
/// model, replacing each compiled `partition`'s subgraph with a single
/// `com.microsoft::EPContext` node.
///
/// For each partition the driver calls [`ExecutionProvider::save_context`] to
/// obtain the runtime context (blob + `ep_version`) and takes the EP's first
/// declared [`ExecutionProvider::context_source_keys`] as the node's `source`
/// key (§55.6 — model-agnostic; no vendor name is hardcoded here). It then hands
/// the neutral partition views to the loader-owned writer
/// ([`nxrt_loader::dump_ep_context`]). Returns the written model path.
///
/// If [`EpContextDumpConfig::enable`] is `false` this is a no-op: it does **not**
/// call any EP's `save_context`, writes no files, and returns the path it *would*
/// have written to — so a disabled config has no side effects by construction.
///
/// # Errors
///
/// * [`nxrt_ep_api::EpError::UnsupportedContext`] — an EP with no compile step (its
///   `save_context` default).
/// * [`SessionError::Internal`] — an EP that participates in compilation but
///   declares no `source` key (it cannot be dispatched on reload).
/// * loader errors from the writer (I/O, encoding).
pub fn dump_session_ep_context(
    model: &Model,
    orig_path: &Path,
    partitions: &[CompiledPartition],
    config: &EpContextDumpConfig,
) -> Result<PathBuf> {
    // Honour `ep.context_enable` before any side effect (no `save_context`, no
    // I/O): a disabled config is a no-op. Delegate the would-be path to the
    // loader so both drivers agree on the default `<stem>_ctx.onnx` location.
    if !config.enable {
        return Ok(dump_ep_context(model, orig_path, &[], config)?);
    }

    // Materialise each EP's runtime context first so the loader partition views
    // can borrow its bytes / version for the duration of the dump.
    struct Owned {
        source: String,
        ctx: EpContext,
        partition_name: String,
        covered_nodes: Vec<NodeId>,
    }
    let mut owned = Vec::with_capacity(partitions.len());
    for part in partitions {
        let ctx = part.ep.save_context()?;
        let source = part
            .ep
            .context_source_keys()
            .into_iter()
            .next()
            .ok_or_else(|| {
                SessionError::Internal(format!(
                    "EP {:?} produced a context but declares no `source` key — the \
                 EPContext node could not be dispatched on reload (§55.6)",
                    part.ep.name()
                ))
            })?;
        owned.push(Owned {
            source,
            ctx,
            partition_name: part.partition_name.clone(),
            covered_nodes: part.covered_nodes.clone(),
        });
    }

    let loader_parts: Vec<EpContextPartition<'_>> = owned
        .iter()
        .map(|o| EpContextPartition {
            source: &o.source,
            ep_sdk_version: &o.ctx.ep_version,
            partition_name: &o.partition_name,
            // The session emits primaries; multi-graph `main_context=0`
            // referencing is an EP-packing concern handled on the load side.
            main_context: true,
            blob: &o.ctx.data,
            covered_nodes: &o.covered_nodes,
        })
        .collect();

    Ok(dump_ep_context(model, orig_path, &loader_parts, config)?)
}
