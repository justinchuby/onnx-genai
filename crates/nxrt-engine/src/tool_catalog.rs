//! One request graph, with independent wire and argument branch views.
//! Raw text and native compiler limits bound this catalog; consumers share
//! immutable grammar data without a per-view accounting protocol.
use crate::byte_grammar::{GrammarByteCursor, GrammarCandidate};
use crate::{GenerateConstraint, GenerateOptions, ToolCallPolicy};
use anyhow::{Context, ensure};
use onnx_genai_llguidance::api::GrammarRootStatus;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CatalogSource {
    documents: BTreeMap<String, serde_json::Value>,
    wire: Option<String>,
    spelling: Option<crate::GrammarSpelling>,
    selected: Option<BTreeSet<String>>,
    argument_limit: usize,
    wire_limit: usize,
}
impl CatalogSource {
    fn for_request(
        options: &GenerateOptions,
        policy: &ToolCallPolicy,
    ) -> anyhow::Result<Option<Self>> {
        let (documents, wire, selected, spelling) = match &options.constraint {
            Some(GenerateConstraint::LarkCatalog {
                parameters,
                grammar,
                selected,
                spelling,
                ..
            }) => {
                if let Some(observed) = policy.parameter_schemas() {
                    ensure!(
                        parameters == observed,
                        "wire and observer parameter documents differ; prepare one ordered catalog from the same request tools"
                    );
                }
                (
                    parameters.clone(),
                    Some(grammar.clone()),
                    selected.clone(),
                    Some(*spelling),
                )
            }
            _ => match policy.parameter_schemas() {
                Some(documents) => (documents.clone(), None, None, None),
                None => return Ok(None),
            },
        };
        ensure!(
            !documents.is_empty(),
            "tool catalog has no offered functions; supply tools before selecting a catalog"
        );
        ensure!(
            options.max_constraint_bytes > 0,
            "tool argument/wire byte limit is zero; increase max_constraint_bytes"
        );
        Ok(Some(Self {
            documents,
            wire,
            spelling,
            selected,
            argument_limit: options.max_constraint_bytes,
            wire_limit: options.max_constraint_bytes,
        }))
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "function {function:?} argument spelling has {requested} bytes, exceeding {limit} max_constraint_bytes; shorten arguments or increase the request limit"
)]
pub(crate) struct ToolArgumentBytesExceeded {
    pub(crate) function: String,
    pub(crate) requested: usize,
    pub(crate) limit: usize,
}

pub(crate) struct PreparedToolArgumentCatalog {
    source: CatalogSource,
    master: Option<GrammarByteCursor>,
    roots: BTreeMap<String, (usize, GrammarRootStatus)>,
}
impl std::fmt::Debug for PreparedToolArgumentCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedToolArgumentCatalog")
            .field("roots", &self.roots.keys())
            .field("has_wire", &self.source.wire.is_some())
            .finish_non_exhaustive()
    }
}
impl PreparedToolArgumentCatalog {
    pub(crate) fn prepare(
        execution: &crate::text_execution::PreparedTextExecution,
        options: &GenerateOptions,
        policy: &ToolCallPolicy,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        // Borrowed eligibility is allocation-free; unrelated text requests do
        // not pay a tool-catalog preparation operation or clone source.
        if !matches!(
            options.constraint,
            Some(GenerateConstraint::LarkCatalog { .. })
        ) && policy.parameter_schemas().is_none()
        {
            return Ok(None);
        }
        if crate::decoded_text_control::probe()() {
            return Err(crate::pipeline::GenerationCancelled {
                boundary: crate::pipeline::GenerationBoundary::BeforeOutputPublication,
            }
            .into());
        }
        let Some(source) = CatalogSource::for_request(options, policy)? else {
            return Ok(None);
        };
        let mut cached = execution.tool_catalog_cache().lock().map_err(|_| {
            anyhow::anyhow!(
                "request tool catalog preparation was interrupted; prepare a new request owner"
            )
        })?;
        if let Some(existing) = cached.as_ref() {
            ensure!(
                existing.source == source,
                "tool catalog source or byte limits changed after admission; prepare a new request instead of relinking an issued graph"
            );
            existing.validate_requirement(policy)?;
            return Ok(Some(existing.clone()));
        }
        let documents = source.documents.values().cloned().collect::<Vec<_>>();
        // Link exactly once, validate root selection before initializing the
        // matcher. A forced empty wire must name its actual selected function,
        // rather than fail first as a generic nonproductive parser start.
        let (master, roots) = match &source.wire {
            Some(wire) => {
                let linked = GrammarByteCursor::link_wire_schema_catalog(
                    wire,
                    &documents,
                    source.wire_limit,
                    source.argument_limit,
                )
                .context("link request wire and independent parameter roots in one tool catalog before generation")?;
                let roots = Self::ordered_roots(&source, linked.root_statuses())?;
                Self::validate_selection(&source, &roots, policy)?;
                let (master, _) = linked.instantiate().context(
                    "initialize the already linked and selection-validated request tool catalog",
                )?;
                (Some(master), roots)
            }
            None => {
                let (master, statuses) = GrammarByteCursor::json_schema_catalog(&documents, source.argument_limit)
                    .context("link automatic tool argument roots before generation; ordinary response text remains unconstrained")?;
                let roots = Self::ordered_roots(&source, &statuses)?;
                Self::validate_selection(&source, &roots, policy)?;
                (master, roots)
            }
        };
        let catalog = Arc::new(Self {
            source,
            master,
            roots,
        });
        *cached = Some(catalog.clone());
        Ok(Some(catalog))
    }
    fn ordered_roots(
        source: &CatalogSource,
        statuses: &[GrammarRootStatus],
    ) -> anyhow::Result<BTreeMap<String, (usize, GrammarRootStatus)>> {
        ensure!(
            statuses.len() == source.documents.len(),
            "tool catalog compiler changed ordered root count; reject this request before generation"
        );
        Ok(source
            .documents
            .keys()
            .cloned()
            .enumerate()
            .zip(statuses)
            .map(|((ordinal, name), status)| {
                let status = match status {
                    GrammarRootStatus::Compiled => GrammarRootStatus::Compiled,
                    GrammarRootStatus::NoInstances => GrammarRootStatus::NoInstances,
                };
                (name, (ordinal, status))
            })
            .collect())
    }
    fn validate_selection(
        source: &CatalogSource,
        roots: &BTreeMap<String, (usize, GrammarRootStatus)>,
        policy: &ToolCallPolicy,
    ) -> anyhow::Result<()> {
        let usable = |name: &str| matches!(roots.get(name), Some((_, GrammarRootStatus::Compiled)));
        if let Some(documents) = policy.parameter_schemas() {
            ensure!(
                documents == &source.documents,
                "observer parameter documents differ from the issued catalog; bind the actual request tools before observing output"
            );
        }
        if let Some(selected) = &source.selected {
            ensure!(
                !selected.is_empty(),
                "forced tool wire has no selected names; repair tool_choice"
            );
            for name in selected {
                ensure!(
                    roots.contains_key(name),
                    "selected function {name:?} has no offered parameter root; repair tools/tool_choice"
                );
            }
        }
        match policy.requirement() {
            ToolCallPolicy::Required => ensure!(
                roots.keys().any(|name| usable(name)),
                "required tool policy has no usable parameter schema: every offered root is compiler-proven empty ({roots:?}); repair parameters or allow automatic choice"
            ),
            ToolCallPolicy::Specific { function } => ensure!(
                usable(function)
                    && source
                        .selected
                        .as_ref()
                        .is_none_or(|selected| selected.contains(function)),
                "specific function {function:?} root {:?} is absent, outside the wire selection, or compiler-proven empty; offer a satisfiable schema or select another function",
                roots
                    .get(function)
                    .map(|(ordinal, _)| format!("parameter_{ordinal}"))
            ),
            _ => {}
        }
        if let Some(selected) = &source.selected {
            ensure!(
                selected.iter().any(|name| usable(name)),
                "selected tool wire has no usable parameter root: {selected:?} in {roots:?} are compiler-proven empty; repair parameters or allow automatic choice"
            );
        }
        Ok(())
    }
    pub(crate) fn validate_requirement(&self, policy: &ToolCallPolicy) -> anyhow::Result<()> {
        Self::validate_selection(&self.source, &self.roots, policy)
    }
    pub(crate) fn wire_view(&self, max_bytes: usize) -> anyhow::Result<GrammarByteCursor> {
        ensure!(
            self.source.wire.is_some(),
            "argument-only catalog has no wire branch; automatic tool observation must not constrain ordinary text"
        );
        self.master
            .as_ref()
            .context("admitted wire catalog lost its master graph")?
            .selected_root("wire:", max_bytes)
    }
    pub(crate) fn permits_name_prefix(&self, prefix: &str, complete: bool) -> bool {
        self.roots.iter().any(|(name, (_, status))| {
            *status == GrammarRootStatus::Compiled
                && if complete {
                    name == prefix
                } else {
                    name.starts_with(prefix)
                }
        })
    }
    pub(crate) fn preview(
        &self,
        name: &str,
        arguments: &str,
    ) -> anyhow::Result<Option<GrammarCandidate>> {
        if arguments.len() > self.source.argument_limit {
            return Err(ToolArgumentBytesExceeded {
                function: name.to_owned(),
                requested: arguments.len(),
                limit: self.source.argument_limit,
            }
            .into());
        }
        match self.roots.get(name) {
            Some((ordinal, GrammarRootStatus::Compiled)) => self
                .master
                .as_ref()
                .context("admitted parameter root lost its master graph")?
                .preview_selected_json_root(&format!("selector_{ordinal}:"), arguments)
                .map(Some),
            Some((_, GrammarRootStatus::NoInstances)) | None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn execution() -> Arc<crate::text_execution::PreparedTextExecution> {
        crate::text_execution::PreparedTextExecution::prepare(
            None,
            None,
            GenerateOptions {
                max_constraint_bytes: 32,
                ..Default::default()
            }
            .text_resources()
            .unwrap(),
            &crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        )
        .unwrap()
    }
    fn options(selected: Option<BTreeSet<String>>) -> GenerateOptions {
        GenerateOptions {
            max_constraint_bytes: 32,
            constraint: Some(GenerateConstraint::LarkCatalog {
                grammar: "start: \"plain\" | \"call:\" @parameter_1".into(),
                parameters: BTreeMap::from([
                    ("empty".into(), serde_json::json!(false)),
                    (
                        "read".into(),
                        serde_json::json!({"type":"object","properties":{"x":{"const":1}},"required":["x"],"additionalProperties":false}),
                    ),
                ]),
                selected,
                prefix: String::new(),
                spelling: crate::GrammarSpelling::Literal,
            }),
            ..Default::default()
        }
    }
    #[test]
    fn one_catalog_keeps_order_and_shared_owner_for_wire_prefix_arguments_and_retry() {
        let execution = execution();
        let options = options(Some(BTreeSet::from(["read".into()])));
        let policy = ToolCallPolicy::Required;
        let catalog = execution
            .prepare_tool_catalog(&options, &policy)
            .unwrap()
            .unwrap();
        let same = execution
            .prepare_tool_catalog(&options, &policy)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&catalog, &same));
        assert!(catalog.preview("empty", "{}").unwrap().is_none());
        assert!(matches!(
            catalog.preview("read", "{\"x\":1}").unwrap(),
            Some(GrammarCandidate::Viable { complete: true })
        ));
        assert!(matches!(
            catalog.preview("read", "{\"x\":2}").unwrap(),
            Some(GrammarCandidate::Rejected { .. })
        ));
        let mut wire = catalog.wire_view(32).unwrap();
        wire.commit(b"call:").unwrap();
        wire.commit(b"{\"x\":").unwrap();
        assert!(matches!(
            wire.preview(b"1}").unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        wire.reset().unwrap();
        assert!(matches!(
            wire.preview_root(b"plain").unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        assert!(catalog.preview("read", &" ".repeat(33)).is_err());
    }
    #[test]
    fn empty_parameter_roots_do_not_erase_plain_wire_but_forced_choice_refuses() {
        let execution = execution();
        let mut options = options(None);
        let Some(GenerateConstraint::LarkCatalog { parameters, .. }) = &mut options.constraint
        else {
            unreachable!()
        };
        parameters.insert("read".into(), serde_json::json!(false));
        let catalog = execution
            .prepare_tool_catalog(&options, &ToolCallPolicy::Disabled)
            .unwrap()
            .unwrap();
        assert!(matches!(
            catalog
                .wire_view(32)
                .unwrap()
                .preview_root(b"plain")
                .unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        assert!(
            catalog
                .validate_requirement(&ToolCallPolicy::Required)
                .is_err()
        );
        assert!(
            catalog
                .validate_requirement(&ToolCallPolicy::Specific {
                    function: "read".into()
                })
                .is_err()
        );
    }
    #[test]
    fn automatic_catalog_has_only_argument_views_and_never_restricts_ordinary_text() {
        let execution = execution();
        let options = GenerateOptions {
            max_constraint_bytes: 32,
            ..Default::default()
        };
        let policy = ToolCallPolicy::Auto.with_parameter_schemas(BTreeMap::from([(
            "read".into(),
            serde_json::json!({"type":"object"}),
        )]));
        let catalog = execution
            .prepare_tool_catalog(&options, &policy)
            .unwrap()
            .unwrap();
        assert!(catalog.wire_view(32).is_err());
        assert!(matches!(
            catalog.preview("read", "{}").unwrap(),
            Some(GrammarCandidate::Viable { complete: true })
        ));
    }
    #[test]
    fn catalog_aliases_outlive_the_request_cache_without_a_cycle() {
        let execution = execution();
        let catalog = execution
            .prepare_tool_catalog(&options(None), &ToolCallPolicy::Required)
            .unwrap()
            .unwrap();
        let weak_execution = Arc::downgrade(&execution);
        let weak_catalog = Arc::downgrade(&catalog);
        let alias = catalog.clone();
        drop(execution);
        assert!(weak_execution.upgrade().is_none());
        drop(catalog);
        assert!(matches!(
            alias.preview("read", r#"{"x":1}"#).unwrap(),
            Some(GrammarCandidate::Viable { complete: true })
        ));
        drop(alias);
        assert!(weak_catalog.upgrade().is_none());
    }
    #[test]
    fn issued_catalog_rejects_changed_documents_spelling_and_resources_without_relinking() {
        let execution = execution();
        let original = options(Some(BTreeSet::from(["read".into()])));
        let catalog = execution
            .prepare_tool_catalog(&original, &ToolCallPolicy::Required)
            .unwrap()
            .unwrap();
        let changed_policy = ToolCallPolicy::Auto.with_parameter_schemas(BTreeMap::from([(
            "read".into(),
            serde_json::json!({"type":"object","maxProperties":0}),
        )]));
        assert!(catalog.validate_requirement(&changed_policy).is_err());
        let mut changed = original.clone();
        let Some(GenerateConstraint::LarkCatalog { spelling, .. }) = &mut changed.constraint else {
            unreachable!()
        };
        *spelling = crate::GrammarSpelling::CanonicalXml;
        assert!(
            execution
                .prepare_tool_catalog(&changed, &ToolCallPolicy::Required)
                .is_err()
        );
        let mut changed = original.clone();
        changed.max_constraint_bytes = 64;
        assert!(
            execution
                .prepare_tool_catalog(&changed, &ToolCallPolicy::Required)
                .is_err()
        );
        assert!(Arc::ptr_eq(
            &catalog,
            &execution.prepared_tool_catalog().unwrap()
        ));
    }
    #[test]
    fn forced_false_wire_and_specific_false_beside_usable_keep_root_identity() {
        let mut all_false = options(Some(BTreeSet::from(["empty".into()])));
        let Some(GenerateConstraint::LarkCatalog { grammar, .. }) = &mut all_false.constraint
        else {
            unreachable!()
        };
        *grammar = "start: \"call:\" @parameter_0".into();
        let error = execution()
            .prepare_tool_catalog(
                &all_false,
                &ToolCallPolicy::Specific {
                    function: "empty".into(),
                },
            )
            .unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("empty")
                && message.contains("parameter_0")
                && message.contains("compiler-proven empty"),
            "{message}"
        );
        let mut all_false = all_false;
        let Some(GenerateConstraint::LarkCatalog {
            parameters,
            selected,
            ..
        }) = &mut all_false.constraint
        else {
            unreachable!()
        };
        parameters.insert("read".into(), serde_json::json!(false));
        *selected = Some(BTreeSet::from(["empty".into(), "read".into()]));
        let error = execution()
            .prepare_tool_catalog(&all_false, &ToolCallPolicy::Required)
            .unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("empty")
                && message.contains("read")
                && message.contains("compiler-proven empty"),
            "{message}"
        );
    }
    #[test]
    fn cancelled_request_refuses_catalog_preparation_without_populating_cache() {
        let control = crate::GenerationControl::new();
        let _binding = crate::decoded_text_control::bind(Some(&control));
        let execution = execution();
        assert!(control.cancel());
        let error = execution
            .prepare_tool_catalog(&options(None), &ToolCallPolicy::Disabled)
            .unwrap_err();
        assert!(
            error.is::<crate::pipeline::GenerationCancelled>(),
            "{error:#}"
        );
        assert!(execution.tool_catalog_cache().lock().unwrap().is_none());
    }
}
