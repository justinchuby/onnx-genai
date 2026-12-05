//! Prepared response semantics and local regex-operation limits.
//! Compiled programs remain owned by the template/tokenizer; this is not a
//! universal request budget or an identity protocol for memory credits.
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
/// Prepared text programs, a shared catalog cache and local operation limits.
pub struct PreparedTextExecution {
    channel_xml: std::sync::OnceLock<
        Option<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlOptions>,
    >,
    // One request shares its immutable tool graph without per-view accounting.
    tool_catalog: std::sync::Mutex<Option<Arc<crate::tool_catalog::PreparedToolArgumentCatalog>>>,
    template: Option<Arc<ResponseTemplate>>,
    cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    workspace_bytes: u64,
    scope: ProcessorAllocationScope,
    resources: TextResources,
}
impl std::fmt::Debug for PreparedTextExecution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedTextExecution")
            .finish_non_exhaustive()
    }
}
impl PreparedTextExecution {
    pub(crate) fn prepare(
        template: Option<Arc<ResponseTemplate>>,
        tokenizer: Option<&onnx_genai_model_io::Tokenizer>,
        resources: TextResources,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Arc<Self>> {
        let workspace_bytes = u64::try_from(resources.workspace_bytes()?)?;
        if let Some(decoder) = tokenizer.and_then(|tokenizer| tokenizer.inner().get_decoder()) {
            crate::regex_program::check_decoder(decoder, resources.program_bytes())?;
        }
        if let Some(template) = &template {
            for program in template.matcher_programs() {
                crate::regex_program::check(program.as_ref(), resources.program_bytes())?;
            }
        }
        Ok(Arc::new(Self {
            channel_xml: std::sync::OnceLock::new(),
            tool_catalog: std::sync::Mutex::new(None),
            template,
            cancelled: crate::decoded_text_control::probe(),
            workspace_bytes,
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
        let configured = options
            .response_projection
            .as_ref()
            .and_then(|projection| projection.channel_xml_options())
            .cloned();
        self.configure_channel_xml(configured)?;
        crate::tool_catalog::PreparedToolArgumentCatalog::prepare(self, options, policy)
    }
    pub(crate) fn configure_channel_xml(
        &self,
        options: Option<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlOptions>,
    ) -> anyhow::Result<()> {
        if let Some(current) = self.channel_xml.get() {
            ensure!(
                *current == options,
                "channel framing changed after request preparation; construct a fresh generation request"
            );
        } else {
            self.channel_xml.set(options).map_err(|_| {
                anyhow::anyhow!(
                    "channel framing was prepared concurrently; prepare generation before dispatch"
                )
            })?;
        }
        Ok(())
    }
    pub(crate) fn channel_xml_options(
        &self,
    ) -> Option<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlOptions> {
        self.channel_xml.get().cloned().flatten()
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
    /// Each dangerous regex operation receives independent native limits.
    pub(crate) fn budget(&self) -> Arc<ExecutionBudget> {
        ExecutionBudget::precompiled(
            self.resources.work_units(),
            self.workspace_bytes,
            self.cancelled.clone(),
        )
    }
    pub(crate) fn resources(&self) -> TextResources {
        self.resources
    }
    pub(crate) fn scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
}
