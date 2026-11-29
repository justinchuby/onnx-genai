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
impl Engine {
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
