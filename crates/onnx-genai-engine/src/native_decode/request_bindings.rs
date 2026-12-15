//! Sealed request-static Host inputs for an actual Native decoder owner.
//!
//! These are distinct from routed per-step tensors: the caller explicitly binds
//! a whole request, and its admitted immutable copy is borrowed by every forward.

use super::*;
use sha2::{Digest, Sha256};
use std::ops::{Deref, DerefMut};

/// Identity of the actual, frozen conditioning bytes, never an allocation address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NativeConditioningIdentity([u8; 32]);

impl NativeConditioningIdentity {
    pub(crate) fn bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Portable logical inputs. Binding copies their payload once into the selected
/// decoder owner's governed Host allocation domain; foreign mutable aliases do
/// not become immutable merely by placing their handles in an Arc.
pub struct NativeRequestInputValues(Vec<NativeRequestInputValue>);
struct NativeRequestInputValue {
    name: String,
    dtype: DataType,
    shape: Vec<usize>,
    payload: NativeRequestPayload,
}
enum NativeRequestPayload {
    Tensor(Tensor),
    Pipeline(onnx_genai_model_io::Value),
}
impl NativeRequestInputValue {
    fn bytes(&self) -> anyhow::Result<&[u8]> {
        match &self.payload {
            NativeRequestPayload::Tensor(tensor) => {
                anyhow::ensure!(tensor.device().is_host_accessible() && tensor.layout.is_contiguous(&tensor.shape), "request-static Native input '{}' requires contiguous Host storage; transfer/gather explicitly before binding", self.name);
                Ok(tensor.as_bytes())
            }
            NativeRequestPayload::Pipeline(value) => value.as_raw_bytes().with_context(|| format!("read request-static Native input '{}' as contiguous Host bytes; transfer explicitly before binding", self.name)),
        }
    }
}
impl NativeRequestInputValues {
    pub fn new(inputs: Vec<(String, Tensor)>) -> Self {
        Self(
            inputs
                .into_iter()
                .map(|(name, tensor)| NativeRequestInputValue {
                    name,
                    dtype: tensor.dtype,
                    shape: tensor.shape.clone(),
                    payload: NativeRequestPayload::Tensor(tensor),
                })
                .collect(),
        )
    }

    /// Retain actual workflow input owners without an intermediate payload copy.
    /// The selected Native owner will freeze these bytes into its governed Host
    /// domain once; an Arc<Value> alone is not an immutability proof.
    pub fn from_pipeline_values(
        inputs: HashMap<String, onnx_genai_model_io::Value>,
    ) -> anyhow::Result<Self> {
        let inputs = inputs.into_iter().map(|(name, value)| -> anyhow::Result<_> {
            let shape = value.shape().iter().map(|&extent| usize::try_from(extent).with_context(|| format!("request-static Native input '{name}' has negative/overflowing concrete extent {extent}; supply a materialized Host value"))).collect::<anyhow::Result<Vec<_>>>()?;
            let dtype = value.dtype();
            anyhow::ensure!(value.is_host_resident().with_context(|| format!("inspect request-static Native input '{name}' storage location"))?, "request-static Native input '{name}' resides off Host; request an explicit Host transfer or use a supported device workflow");
            Ok(NativeRequestInputValue { name, dtype, shape, payload: NativeRequestPayload::Pipeline(value) })
        }).collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Self(inputs))
    }
}

/// Resolved input contract and immutable backing for one physical decoder.
/// There is deliberately no tensor extraction or mutable borrowing API.
pub struct NativeRequestBindings {
    origin: Arc<()>,
    identity: Option<NativeConditioningIdentity>,
    pub(super) inputs: Vec<(String, Arc<Tensor>)>,
}
impl NativeRequestBindings {
    /// Only Native factories can seal already admitted immutable backing.
    /// Source payloads may not escape through this constructor's private input.
    pub(super) fn from_frozen_inputs(
        origin: Arc<()>,
        mut inputs: Vec<(String, Arc<Tensor>)>,
    ) -> anyhow::Result<Self> {
        inputs.sort_by(|a, b| a.0.cmp(&b.0));
        let identity = Self::identity_for(
            inputs
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor.as_ref())),
        )?;
        Ok(Self {
            origin,
            identity,
            inputs,
        })
    }
    fn identity_for<'a>(
        inputs: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
    ) -> anyhow::Result<Option<NativeConditioningIdentity>> {
        let mut digest = Sha256::new();
        digest.update(b"nxrt.native.request-static.v1\0");
        let mut previous = None;
        let mut any = false;
        for (name, tensor) in inputs {
            anyhow::ensure!(
                previous != Some(name),
                "duplicate frozen Native input '{name}'; compose each exact public/private port once"
            );
            previous = Some(name);
            any = true;
            digest.update((name.len() as u64).to_le_bytes());
            digest.update(name.as_bytes());
            digest.update([tensor.dtype as u8]);
            digest.update((tensor.shape.len() as u64).to_le_bytes());
            for &extent in &tensor.shape {
                digest.update((extent as u64).to_le_bytes());
            }
            digest.update((tensor.as_bytes().len() as u64).to_le_bytes());
            digest.update(tensor.as_bytes());
        }
        Ok(any.then(|| NativeConditioningIdentity(digest.finalize().into())))
    }
    pub(super) fn from_pending_inputs(
        origin: Arc<()>,
        mut pending: Vec<(String, onnx_runtime_session::PendingHostTensor)>,
    ) -> anyhow::Result<Self> {
        pending.sort_by(|a, b| a.0.cmp(&b.0));
        let identity = Self::identity_for(
            pending
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor.tensor())),
        )?;
        let mut inputs = Vec::new();
        inputs.try_reserve_exact(pending.len()).context(
            "reserve complete Native input descriptor storage before publishing any candidate",
        )?;
        // All validation/admission is complete. Existing shared inputs never
        // enter this path and are not assigned a candidate retirement intent.
        for (name, tensor) in pending {
            inputs.push((name, Arc::new(tensor.publish())));
        }
        Ok(Self {
            origin,
            identity,
            inputs,
        })
    }
    // The binding factory sorts and seals these names once; no per-step scan
    // across all request tensors or an extra cloned-name index is needed.
    pub(super) fn contains_input(&self, name: &str) -> bool {
        self.inputs
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name))
            .is_ok()
    }

    pub fn identity(&self) -> Option<NativeConditioningIdentity> {
        self.identity
    }
}

/// A private-factor extension retains the exact outer frame for restoration.
/// It is not a KV snapshot and never authorizes resetting/restoring decoder state.
pub(crate) struct NativeParameterBindingCheckpoint {
    origin: Arc<()>,
    previous: Option<NativeRequestBindings>,
}

/// Exclusive request scope. A dropped/cancelled scope releases its input owners;
/// a subsequent request must establish its own scope before reusing conditioned
/// KV. No process-global mutable inputs or owner-address cache keys are used.
pub struct NativeRequestBindingScope<'a> {
    session: &'a mut NativeDecodeSession,
}
impl NativeRequestBindingScope<'_> {
    /// End a quantum while retaining its immutable owners for the next quantum.
    /// The next scope must still be entered before Engine KV/prompt preparation.
    pub fn finish(self) -> NativeRequestBindings {
        self.session
            .request_bindings
            .take()
            .expect("an active request binding scope owns its installed inputs")
    }
}
impl Deref for NativeRequestBindingScope<'_> {
    type Target = NativeDecodeSession;
    fn deref(&self) -> &Self::Target {
        self.session
    }
}
impl DerefMut for NativeRequestBindingScope<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.session
    }
}
impl Drop for NativeRequestBindingScope<'_> {
    fn drop(&mut self) {
        self.session.request_bindings = None;
    }
}

impl NativeDecodeSession {
    pub(super) fn has_request_static_inputs(&self) -> bool {
        self.request_bindings
            .as_ref()
            .is_some_and(|frame| !frame.inputs.is_empty())
    }
    /// Resolve exact public graph port names, dtype, rank, static extents and
    /// repeated symbols before allocating any payload. Generated/KV ports cannot
    /// be shadowed. CUDA requires its own explicit static binding capability.
    pub fn bind_request_inputs(
        &self,
        values: &NativeRequestInputValues,
    ) -> anyhow::Result<NativeRequestBindings> {
        anyhow::ensure!(
            self.cuda.is_none() && self.session.device_id().is_host_accessible(),
            "request-static inputs require the Native Host binding capability; select Native CPU or route per-step inputs through a supported device workflow"
        );
        let mut inputs = values.0.iter().collect::<Vec<_>>();
        inputs.sort_by(|a, b| a.name.cmp(&b.name));
        let mut symbols = HashMap::new();
        for (index, input) in inputs.iter().enumerate() {
            let name = &input.name;
            let tensor = input;
            anyhow::ensure!(
                index == 0 || inputs[index - 1].name != *name,
                "duplicate request-static Native input '{name}'; provide one value per exact graph port"
            );
            anyhow::ensure!(
                !self.parameter_inputs.iter().any(|ports| [
                    ports.active(),
                    ports.left_factor(),
                    ports.right_factor(),
                    ports.output_mask()
                ]
                .contains(&name.as_str())),
                "request-static Native input '{name}' is a private parameter-overlay port; select an admitted adapter through the request adapter service instead of overriding generated factor inputs"
            );
            anyhow::ensure!(
                self.step_inputs.iter().any(|binding| binding.name == *name
                    && binding.source == NativeStepInputSource::Routed),
                "request-static Native input '{name}' is not an ordinary routed decoder port; generated token/position/mask, embedding and KV ports cannot be overridden here"
            );
            let value = self
                .session
                .graph()
                .inputs()
                .iter()
                .map(|&id| self.session.graph().value(id))
                .find(|value| value.name.as_deref() == Some(name.as_str()))
                .with_context(|| {
                    format!("request-static Native input '{name}' is absent from the decoder graph")
                })?;
            anyhow::ensure!(
                value.tensor_dtype() == Some(tensor.dtype),
                "request-static Native input '{name}' dtype {:?} differs from declared {:?}; provide the declared element type",
                tensor.dtype,
                value.tensor_dtype()
            );
            anyhow::ensure!(
                tensor.dtype.byte_size() != 0,
                "request-static Native input '{name}' requires a contiguous fixed-width Host tensor; transfer/gather explicitly before binding"
            );
            if let Some(shape) = value.tensor_shape() {
                anyhow::ensure!(
                    shape.len() == tensor.shape.len(),
                    "request-static Native input '{name}' rank {} differs from declared rank {}; use its explicit graph shape",
                    tensor.shape.len(),
                    shape.len()
                );
                for (axis, (&dim, &actual)) in shape.iter().zip(&tensor.shape).enumerate() {
                    match dim {
                        Dim::Static(expected) => anyhow::ensure!(
                            expected == actual,
                            "request-static Native input '{name}' axis {axis} is {actual}, expected {expected}"
                        ),
                        Dim::Symbolic(symbol) => {
                            if let Some(previous) = symbols.insert(symbol, actual) {
                                anyhow::ensure!(
                                    previous == actual,
                                    "request-static Native input '{name}' axis {axis} conflicts with shared symbolic extent {previous}; bind consistent shapes"
                                );
                            }
                        }
                    }
                }
            }
        }
        let allocator = self.session.host_tensor_allocator()?;
        let mut frozen = Vec::with_capacity(inputs.len());
        for input in inputs {
            let name = &input.name;
            let tensor = allocator.from_raw(input.dtype, input.shape.clone(), input.bytes()?).with_context(|| format!("admit immutable request-static Native input '{name}'; release Host owners or increase the Host budget"))?;
            frozen.push((
                name.clone(),
                onnx_runtime_session::PendingHostTensor::new(tensor),
            ));
        }
        NativeRequestBindings::from_pending_inputs(Arc::clone(&self.physical_output_origin), frozen)
    }

    /// Enter before Engine prompt/KV preparation, including for an empty request.
    /// Changed conditioning invalidates physical KV before any token reuse.
    pub fn enter_request_bindings(
        &mut self,
        bindings: NativeRequestBindings,
    ) -> anyhow::Result<NativeRequestBindingScope<'_>> {
        self.install_request_bindings(bindings)?;
        if let Err(error) = self.prepare_request_conditioning() {
            self.leave_request_bindings();
            return Err(error);
        }
        Ok(NativeRequestBindingScope { session: self })
    }

    pub(crate) fn install_request_bindings(
        &mut self,
        bindings: NativeRequestBindings,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&bindings.origin, &self.physical_output_origin),
            "Native request inputs were bound to another decoder owner; bind the logical values on the actual execution owner"
        );
        anyhow::ensure!(
            self.request_bindings.is_none(),
            "Native request-static scope is already active; finish or cancel that request before entering another scope"
        );
        self.request_bindings = Some(bindings);
        Ok(())
    }

    /// Extend the active public-media frame with factory-owned private factors.
    /// Existing immutable payload owners are shared, never copied per quantum.
    /// No physical KV changes occur here: preparation stays inside its admitted
    /// turn after the old-state checkpoint has been captured.
    pub(crate) fn push_parameter_bindings(
        &mut self,
        bindings: NativeRequestBindings,
    ) -> anyhow::Result<NativeParameterBindingCheckpoint> {
        anyhow::ensure!(
            Arc::ptr_eq(&bindings.origin, &self.physical_output_origin),
            "Native parameter factors belong to another decoder owner; bind on the actual request worker"
        );
        anyhow::ensure!(
            bindings
                .inputs
                .iter()
                .all(|(name, _)| self.parameter_inputs.iter().any(|ports| [
                    ports.active(),
                    ports.left_factor(),
                    ports.right_factor(),
                    ports.output_mask()
                ]
                .contains(&name.as_str()))),
            "Native parameter extension contains a public/unknown port; preserve the outer media frame and bind only factory-created parameter inputs"
        );
        let mut inputs = self
            .request_bindings
            .as_ref()
            .map_or_else(Vec::new, |outer| outer.inputs.clone());
        inputs.extend(bindings.inputs);
        let combined = NativeRequestBindings::from_frozen_inputs(
            Arc::clone(&self.physical_output_origin),
            inputs,
        )?;
        let previous = self.request_bindings.replace(combined);
        Ok(NativeParameterBindingCheckpoint {
            origin: Arc::clone(&self.physical_output_origin),
            previous,
        })
    }

    pub(crate) fn pop_parameter_bindings(&mut self, checkpoint: NativeParameterBindingCheckpoint) {
        // An Engine replacement may discard the participant while a closure is
        // active. Never install saved owners into a different physical decoder.
        if Arc::ptr_eq(&checkpoint.origin, &self.physical_output_origin) {
            self.request_bindings = checkpoint.previous;
        }
    }

    pub(crate) fn leave_request_bindings(&mut self) {
        self.request_bindings = None;
    }

    pub(crate) fn request_conditioning_matches_materialized(&self) -> bool {
        self.active_request_conditioning_identity() == self.conditioning_identity
    }

    pub(super) fn active_request_conditioning_identity(
        &self,
    ) -> Option<NativeConditioningIdentity> {
        self.request_bindings
            .as_ref()
            .and_then(|bindings| bindings.identity)
    }

    // Engine calls this only inside an admitted turn with its old-state
    // checkpoint already captured. Direct Native callers own their own scope.
    pub(crate) fn prepare_request_conditioning(&mut self) -> anyhow::Result<()> {
        let desired = self
            .request_bindings
            .as_ref()
            .and_then(|bindings| bindings.identity);
        if self.conditioning_identity != desired {
            self.reset().context("reset Native KV before changing request-static conditioning inside the admitted turn")?;
            self.conditioning_identity = desired;
        }
        Ok(())
    }

    pub fn conditioning_identity(&self) -> Option<NativeConditioningIdentity> {
        self.conditioning_identity
    }

    pub(super) fn ensure_full_snapshot_context(
        &self,
        identity: Option<NativeConditioningIdentity>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.request_bindings
                .as_ref()
                .is_none_or(|bindings| bindings.identity == identity),
            "Native snapshot conditioning differs from the active request; bind matching inputs or restore outside that request scope before preparing a new turn"
        );
        Ok(())
    }

    pub(super) fn ensure_partial_snapshot_context(
        &self,
        identity: Option<NativeConditioningIdentity>,
    ) -> anyhow::Result<()> {
        self.ensure_full_snapshot_context(identity)?;
        anyhow::ensure!(
            self.conditioning_identity == identity,
            "Native recurrent snapshot conditioning differs from materialized KV; restore a complete matching snapshot or evaluate a fresh prompt instead of mixing carries with another conditioning"
        );
        Ok(())
    }

    pub(super) fn ensure_request_binding_scope(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.request_bindings
                .as_ref()
                .and_then(|bindings| bindings.identity)
                == self.conditioning_identity,
            "Native KV retains request-static conditioning but its request scope has ended; bind the next request (including empty inputs) before prompt preparation"
        );
        Ok(())
    }
}
