//! One actual request text authority for framing, decoder work and catalogs.
//! Compilers live at model load. This plan borrows those immutable programs;
//! publication, tools and grammar clone the same work/allocation counter.
use crate::{ProcessorAllocationScope, TextResources, response_template::ResponseTemplate};
use anyhow::{Context, ensure};
use fancy_regex::budget::ExecutionBudget;
use std::sync::Arc;

/// Whether an actual non-framing consumer also needs this request owner.
#[derive(Clone, Copy)]
pub(crate) enum TextExecutionDemand {
    IfProjected,
    Required,
}
/// Engine-issued shared matcher authority for one admitted response request.
/// Clone this capability only between views of that same request.
pub struct PreparedTextExecution {
    // Private fresh index columns retire before their original providers. They
    // are never exposed as model/source memory or a published output buffer.
    tool_catalog: std::sync::Mutex<Option<Arc<crate::tool_catalog::PreparedToolArgumentCatalog>>>,
    imports: Arc<crate::regex_program::ProgramImports>,
    template: Option<Arc<ResponseTemplate>>,
    budget: Arc<ExecutionBudget>,
    scope: ProcessorAllocationScope,
    resources: TextResources,
}
impl std::fmt::Debug for PreparedTextExecution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedTextExecution")
            .field("imported_program_bytes", &self.imports.requested_bytes)
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}
impl PreparedTextExecution {
    pub(crate) fn prepare(
        template: Option<Arc<ResponseTemplate>>,
        tokenizer: Option<&onnx_genai_ort::Tokenizer>,
        resources: TextResources,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Arc<Self>> {
        let workspace = u64::try_from(resources.workspace_bytes()?)?;
        let budget = ExecutionBudget::owned_precompiled(
            resources.work_units(),
            resources.work_units().saturating_mul(32),
            Some(workspace),
            crate::decoded_text_control::probe(),
            crate::regex_memory::authority(scope),
        );
        let _binding = budget.enter();
        // Traffic retains the established work*32 allowance; the separate
        // live workspace counts registered Scope arrays and owned VM scratch.
        // Neither counter claims allocator/RSS metadata or opaque graph heaps.
        let mut programs = |callback: &mut dyn FnMut(&fancy_regex::Regex) -> anyhow::Result<()>| {
            if let Some(decoder) = tokenizer.and_then(|tokenizer| tokenizer.inner().get_decoder()) {
                crate::regex_program::visit(decoder, &mut |replace| {
                    callback(replace.compiled_regex().as_ref())
                })?;
            }
            if let Some(template) = &template {
                for program in template.matcher_programs() {
                    callback(program.as_ref())?;
                }
            }
            Ok(())
        };
        let imports = crate::regex_program::ProgramImports::prepare_programs(
            &mut programs,
            resources.program_bytes(),
            scope,
            &budget,
        )
        .context(
            "prepare one actual response/tokenizer import authority before request admission",
        )?;
        Ok(Arc::new(Self {
            tool_catalog: std::sync::Mutex::new(None),
            imports: Arc::new(imports),
            template,
            budget,
            scope: scope.clone(),
            resources,
        }))
    }
    pub(crate) fn tool_catalog_cache(
        &self,
    ) -> &std::sync::Mutex<Option<Arc<crate::tool_catalog::PreparedToolArgumentCatalog>>> {
        &self.tool_catalog
    }
    pub(crate) fn prepare_tool_catalog(
        &self,
        options: &crate::GenerateOptions,
        policy: &crate::ToolCallPolicy,
    ) -> anyhow::Result<Option<Arc<crate::tool_catalog::PreparedToolArgumentCatalog>>> {
        crate::tool_catalog::PreparedToolArgumentCatalog::prepare(self, options, policy)
    }
    pub(crate) fn prepared_tool_catalog(
        &self,
    ) -> anyhow::Result<Arc<crate::tool_catalog::PreparedToolArgumentCatalog>> {
        self.tool_catalog.lock().map_err(|_| anyhow::anyhow!("tool catalog preparation interrupted; prepare a new request"))?.clone().context("tool catalog was not prepared before the processor/observer; admit the request once before generation")
    }
    pub(crate) fn validate_template(&self, template: &Arc<ResponseTemplate>) -> anyhow::Result<()> {
        ensure!(
            self.template
                .as_ref()
                .is_some_and(|actual| Arc::ptr_eq(actual, template)),
            "response parser capability belongs to another compiled template; prepare this request's actual response declaration before parsing"
        );
        Ok(())
    }
    pub(crate) fn validate_scope(&self, scope: &ProcessorAllocationScope) -> anyhow::Result<()> {
        ensure!(
            self.scope.same_scope(scope),
            "response matcher capability belongs to another request processor scope; prepare it against the actual Engine request before allocating decoder or constraint state"
        );
        Ok(())
    }
    pub(crate) fn budget(&self) -> &Arc<ExecutionBudget> {
        &self.budget
    }
    pub(crate) fn imports(&self) -> &Arc<crate::regex_program::ProgramImports> {
        &self.imports
    }
    pub(crate) fn resources(&self) -> TextResources {
        self.resources
    }
    pub(crate) fn validate_resources(&self, resources: TextResources) -> anyhow::Result<()> {
        ensure!(
            self.resources == resources,
            "text-resource policy changed after matcher admission; prepare the actual Engine request again instead of changing limits on an issued owner"
        );
        Ok(())
    }
    pub(crate) fn scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
    pub(crate) fn enter(&self) -> fancy_regex::budget::BudgetGuard {
        self.budget.enter()
    }
}
