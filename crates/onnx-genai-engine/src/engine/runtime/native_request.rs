//! Scope immutable conditioning over a complete Native request, including its
//! prompt preparation, transaction rollback, and committed publication quanta.
use super::*;
use crate::native_decode::NativeRequestInputValues;
use std::ops::{Deref, DerefMut};

struct EngineNativeRequestScope<'a> {
    engine: &'a mut Engine,
}
impl Deref for EngineNativeRequestScope<'_> {
    type Target = Engine;
    fn deref(&self) -> &Self::Target {
        self.engine
    }
}
impl DerefMut for EngineNativeRequestScope<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.engine
    }
}
impl Drop for EngineNativeRequestScope<'_> {
    fn drop(&mut self) {
        if let Some(native) = self.engine.native_session.as_mut() {
            native.leave_request_bindings();
        }
    }
}
struct EngineNativeParameterScope<'a> {
    engine: &'a mut Engine,
    checkpoint: Option<crate::native_decode::NativeParameterBindingCheckpoint>,
}
impl Drop for EngineNativeParameterScope<'_> {
    fn drop(&mut self) {
        if let Some(native) = self.engine.native_session.as_mut()
            && let Some(checkpoint) = self.checkpoint.take()
        {
            native.pop_parameter_bindings(checkpoint);
        }
    }
}

impl Engine {
    pub(super) fn prepare_native_adapter_bindings(
        &mut self,
        options: &mut GenerateOptions,
    ) -> anyhow::Result<Option<crate::native_decode::NativeRequestBindings>> {
        let Some(adapters) = self.native_adapters.as_mut() else {
            anyhow::ensure!(
                options
                    .adapter_selection
                    .as_ref()
                    .is_none_or(|selection| selection.rows.iter().all(Vec::is_empty)),
                "this Native decoder has no admitted adapter service; select a package with resolved Native adapter targets or omit adapter_selection"
            );
            return Ok(None);
        };
        let native = self.native_session.as_ref().context(
            "admitted Native adapters lost their decoder participant; reload the worker",
        )?;
        let empty = crate::pipeline::AdapterSelection::default().with_row([]);
        let bindings =
            adapters.bind(options.adapter_selection.as_ref().unwrap_or(&empty), native)?;
        // This selection has become worker-owned physical factor bindings.
        // The canonical hosted loop still prepares ordinary workflow seeds,
        // but must not reinterpret an already-consumed Native selection as
        // workflow SSA adapter ports. Do this only after actual admission,
        // including validated inactive/empty selections; errors leave it intact.
        options.adapter_selection = None;
        Ok(bindings)
    }

    /// Bind explicit decoder inputs on this worker before preparing any prompt.
    /// The closure runs the ordinary Engine transaction/publication APIs; it
    /// does not select a fallback executor or change their atomicity contract.
    pub fn with_native_request_inputs<T>(
        &mut self,
        values: &NativeRequestInputValues,
        run: impl FnOnce(&mut Engine) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        let native = self.native_session.as_mut().context(
            "request-static Native inputs require a Native decoder participant; select a supported Native CPU decoder or use the declared workflow tensor API",
        )?;
        let bindings = native.bind_request_inputs(values)?;
        native.install_request_bindings(bindings)?;
        let mut scope = EngineNativeRequestScope { engine: self };
        run(&mut scope)
    }

    /// Internal factor application composes with a public audio/media scope.
    /// The caller supplies only owner-bound, factory-created private bindings.
    pub(super) fn with_native_parameter_bindings<T>(
        &mut self,
        bindings: Option<crate::native_decode::NativeRequestBindings>,
        run: impl FnOnce(&mut Engine) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        let Some(bindings) = bindings else {
            return run(self);
        };
        let native = self.native_session.as_mut().context("Native adapter application requires the admitted decoder participant; reload a supported Native package")?;
        let checkpoint = native.push_parameter_bindings(bindings)?;
        let scope = EngineNativeParameterScope {
            engine: self,
            checkpoint: Some(checkpoint),
        };
        run(&mut *scope.engine)
    }

    /// An ordinary request is explicitly unconditioned. Establish that state
    /// before token/prefix reuse decisions, while an outer request scope keeps
    /// its own conditioning for the entire operation.
    pub(super) fn establish_native_request_conditioning(&mut self) -> anyhow::Result<()> {
        let native = self
            .native_session
            .as_mut()
            .context("Native request preparation has no decoder participant")?;
        native.prepare_request_conditioning()
    }
}
