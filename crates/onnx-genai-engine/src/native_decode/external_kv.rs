//! Own caller-allocated KV buffers across fixed-shape native plugin forwards.

use std::{
    collections::{BTreeMap, VecDeque},
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use anyhow::{Context, bail, ensure};
use onnx_genai_metadata::DecoderAbi;
use onnx_runtime_ep_api::{ExecutionProvider, ExternalDeviceAllocation};
use onnx_runtime_ep_cpu::{CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_ir::{DataType, as_static_shape};
use onnx_runtime_session::{
    DeviceBindingTransferStats, ExternalTensorBinding, InferenceSession, PluginExecutionProvider,
    PreparedSessionModel,
};

use super::{NativeDecodeDevice, NativeDecodeSession, TokenId};
use crate::LogitsBatch;

/// Extent consumed by one model port axis during native decode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeDecodeExtent {
    Query,
    Past,
    QueryAndPast,
}

impl NativeDecodeExtent {
    pub(crate) fn resolve(self, query: usize, past: usize, total: usize) -> usize {
        match self {
            Self::Query => query,
            Self::Past => past,
            Self::QueryAndPast => total,
        }
    }
}

struct KvTensor<B> {
    output: String,
    dtype: DataType,
    shape: Vec<usize>,
    buffer: B,
}

/// A native generation cursor using externally allocated KV tensors.
///
/// The caller supplies model ABI metadata and a device allocator. Each forward
/// selects the exact shape profile for its query and current prefix. A shape
/// change compiles a new executor from the same admitted model and original
/// weights. State is committed only after the full forward and logits
/// validation succeed.
pub struct NativeExternalKvDecoder<B> {
    source: Arc<ExternalKvModel>,
    executor: Option<CompiledProfile>,
    cache: Option<Arc<ProfileCache>>,
    past: BTreeMap<String, KvTensor<B>>,
    prefix_len: usize,
    binding_stats: Vec<DeviceBindingTransferStats>,
}

type ShapeProfile = (usize, usize);
type CompiledProfile = (ShapeProfile, NativeDecodeSession);

struct ProfileCache {
    capacity: NonZeroUsize,
    idle: Mutex<VecDeque<CompiledProfile>>,
}

impl ProfileCache {
    fn take(&self, profile: ShapeProfile) -> Option<CompiledProfile> {
        let mut idle = self
            .idle
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let index = idle.iter().position(|(shape, _)| *shape == profile)?;
        idle.remove(index)
    }

    fn recycle(&self, profile: CompiledProfile) {
        let mut idle = self
            .idle
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if idle.iter().any(|(shape, _)| *shape == profile.0) {
            return;
        }
        let evicted = if idle.len() >= self.capacity.get() {
            idle.pop_front()
        } else {
            None
        };
        idle.push_back(profile);
        drop(idle);
        drop(evicted);
    }
}

impl<B> Drop for NativeExternalKvDecoder<B> {
    fn drop(&mut self) {
        if let Some(cache) = &self.cache
            && let Some(executor) = self.executor.take()
        {
            cache.recycle(executor);
        }
    }
}

struct ExternalKvModel {
    model: PreparedSessionModel,
    model_path: PathBuf,
    provider: Arc<PluginExecutionProvider>,
    cpu: Arc<dyn ExecutionProvider>,
    plugin_host_resources: Option<(PathBuf, crate::NativePluginHostResources)>,
    base_dimensions: Vec<(String, usize, usize)>,
    abi: DecoderAbi,
    shape_axes: Vec<(String, usize, NativeDecodeExtent)>,
}

impl<B: ExternalDeviceAllocation> NativeExternalKvDecoder<B> {
    pub fn new(
        model: PathBuf,
        device: NativeDecodeDevice,
        abi: DecoderAbi,
        shape_axes: Vec<(String, usize, NativeDecodeExtent)>,
    ) -> anyhow::Result<Self> {
        Self::with_host_resources(
            model,
            device,
            abi,
            shape_axes,
            CpuMemoryResources::default(),
        )
    }

    /// Use the Engine's original Host resources when preparing each shape profile.
    /// Explicit plugin arenas require Host funding in these resources.
    pub fn with_host_resources(
        model: PathBuf,
        device: NativeDecodeDevice,
        abi: DecoderAbi,
        shape_axes: Vec<(String, usize, NativeDecodeExtent)>,
        host_resources: CpuMemoryResources,
    ) -> anyhow::Result<Self> {
        device.require_retained_state_support()?;
        let NativeDecodeDevice::Plugin {
            library,
            registration_name,
            session_options,
            provider_name,
            require_full_graph: true,
            dimension_overrides: base_dimensions,
            plugin_host_resources,
        } = device
        else {
            bail!(
                "external KV decode requires a native plugin configured with require_full_graph=true"
            );
        };
        ensure!(
            !shape_axes.is_empty(),
            "declare the native decoder port axes for query and KV lengths"
        );
        let cpu: Arc<dyn ExecutionProvider> = Arc::new(
            CpuExecutionProvider::initialized_with_resources(host_resources)
                .context("initialize host services for the external KV decoder")?,
        );
        let source_funding = match plugin_host_resources {
            None => None,
            Some(selection) => {
                let (_, funding) = crate::native_decode_device::plugin_host_funding(cpu.as_ref())
                    .context(
                    "validate external KV decoder Host resources before model admission",
                )?;
                (selection == crate::NativePluginHostResources::MappedWeights).then_some(funding)
            }
        };
        let plugin_host_resources =
            plugin_host_resources.map(|selection| (library.clone(), selection));
        let provider = Arc::new(
            crate::native_decode_device::plugin_execution_provider(
                library,
                registration_name,
                provider_name,
                true,
                Arc::clone(&cpu),
                session_options.clone(),
            )
            .context("initialize strict external KV plugin")?,
        );
        let model_path = model
            .canonicalize()
            .with_context(|| format!("resolve external KV ONNX model '{}'", model.display()))?;
        let mut builder = InferenceSession::builder()
            .model(&model)
            .execution_provider(provider.clone());
        if let Some(funding) = source_funding {
            builder = builder.external_weight_mapping_admission(Arc::new(
                onnx_runtime_ep_api::sources::ResourceMappingAdmission::new(funding)?,
            ));
        }
        for file in super::load::native_decoder_weight_files(&model)? {
            builder = builder.keyed_weight_file(file);
        }
        let model = builder
            .prepare_model()
            .with_context(|| format!("admit external KV model '{}'", model.display()))?;
        Ok(Self::from_source(Arc::new(ExternalKvModel {
            model,
            model_path,
            provider,
            cpu,
            plugin_host_resources,
            base_dimensions,
            abi,
            shape_axes,
        })))
    }

    fn from_source(source: Arc<ExternalKvModel>) -> Self {
        Self {
            source,
            executor: None,
            cache: None,
            past: BTreeMap::new(),
            prefix_len: 0,
            binding_stats: Vec::new(),
        }
    }

    pub(crate) fn shared_tensor_allocator(
        &self,
    ) -> anyhow::Result<Arc<onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>>
    {
        self.source
            .provider
            .shared_tensor_allocator()
            .context("discover the selected native plugin's shared tensor allocator")?
            .context("the selected native plugin does not advertise shared tensor allocation")
    }

    /// Keep up to this many successfully used shape executors idle between requests.
    /// Each executor retains its compiled graph and any provider-owned allocations.
    pub fn with_profile_cache(mut self, capacity: NonZeroUsize) -> Self {
        self.cache = Some(Arc::new(ProfileCache {
            capacity,
            idle: Mutex::new(VecDeque::new()),
        }));
        self
    }

    pub(crate) fn request_factory(&self) -> impl Fn() -> Self + Send + Sync + 'static {
        let source = Arc::clone(&self.source);
        let cache = self.cache.clone();
        move || {
            let mut request = Self::from_source(Arc::clone(&source));
            request.cache = cache.clone();
            request
        }
    }

    #[cfg(test)]
    pub(crate) fn idle_profiles(&self) -> Vec<(usize, usize)> {
        self.cache.as_ref().map_or_else(Vec::new, |cache| {
            cache
                .idle
                .lock()
                .unwrap()
                .iter()
                .map(|(shape, _)| *shape)
                .collect()
        })
    }

    pub(crate) fn model_path(&self) -> &std::path::Path {
        &self.source.model_path
    }

    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// The currently compiled shape profile, available after the first load.
    pub fn compiled_graph(&self) -> Option<&onnx_runtime_ir::Graph> {
        self.executor
            .as_ref()
            .map(|(_, executor)| executor.compiled_graph())
    }

    /// Return the Session transfer counters from the last committed forward.
    pub fn binding_transfer_stats(&self) -> &[DeviceBindingTransferStats] {
        &self.binding_stats
    }

    /// Borrow the currently committed KV buffers without exporting host copies.
    pub fn cached_buffers(&self) -> impl Iterator<Item = (&str, &B)> {
        self.past
            .iter()
            .map(|(name, tensor)| (name.as_str(), &tensor.buffer))
    }

    /// Write the next prefix into fresh allocations and return native logits.
    ///
    /// The allocator is invoked with each present port's dtype and exact shape.
    /// On failure, the previous prefix and its original buffers stay available.
    pub fn forward(
        &mut self,
        tokens: &[TokenId],
        mut allocate: impl FnMut(DataType, &[usize]) -> anyhow::Result<B>,
    ) -> anyhow::Result<LogitsBatch> {
        ensure!(
            !tokens.is_empty(),
            "external KV forward requires at least one token"
        );
        let query = tokens.len();
        let past = self.prefix_len;
        let total = past
            .checked_add(query)
            .context("external KV prefix length overflows")?;
        let profile = (query, past);
        let mut pending = if self
            .executor
            .as_ref()
            .is_some_and(|(active, _)| *active == profile)
        {
            None
        } else if let Some(executor) = self.cache.as_ref().and_then(|cache| cache.take(profile)) {
            Some(executor)
        } else {
            Some((profile, self.compile_profile(query, past, total)?))
        };
        let (_, decoder) = pending
            .as_mut()
            .or(self.executor.as_mut())
            .context("external KV executor was not prepared")?;
        let mut next = BTreeMap::new();
        for port in decoder.session.outputs() {
            let Some(input) = decoder.present_to_past.get(&port.name) else {
                continue;
            };
            ensure!(
                !next.contains_key(input),
                "multiple present KV outputs map to '{input}'; declare one output per past port"
            );
            let shape = as_static_shape(&port.shape).with_context(|| {
                format!("external KV output '{}' needs a concrete shape", port.name)
            })?;
            let buffer = allocate(port.dtype, &shape).with_context(|| {
                format!(
                    "allocate external KV output '{}' with shape {shape:?}",
                    port.name
                )
            })?;
            next.insert(
                input.clone(),
                KvTensor {
                    output: port.name.clone(),
                    dtype: port.dtype,
                    shape,
                    buffer,
                },
            );
        }
        let mut bindings = Vec::with_capacity(self.past.len() + next.len());
        for (input, tensor) in &self.past {
            bindings.push(ExternalTensorBinding::input(
                input,
                tensor.dtype,
                &tensor.shape,
                &tensor.buffer,
            ));
        }
        for tensor in next.values_mut() {
            bindings.push(ExternalTensorBinding::output(
                &tensor.output,
                tensor.dtype,
                &tensor.shape,
                &mut tensor.buffer,
            ));
        }
        // SAFETY: the selected plugin executes these shared dense bindings
        // synchronously. The allocator contract requires memory for its device.
        let (result, stats) =
            unsafe { decoder.decode_with_external_kv(tokens, past, &mut bindings) }?;
        drop(bindings);
        self.binding_stats = stats;
        if let Some(executor) = pending
            && let Some(previous) = self.executor.replace(executor)
            && let Some(cache) = &self.cache
        {
            cache.recycle(previous);
        }
        self.past = next;
        self.prefix_len = total;
        Ok(result)
    }

    fn compile_profile(
        &self,
        query: usize,
        past: usize,
        total: usize,
    ) -> anyhow::Result<NativeDecodeSession> {
        let mut builder = InferenceSession::builder()
            .prepared_model(self.source.model.clone())
            .option("optimization", "basic")
            .execution_provider(self.source.provider.clone())
            .cpu_fallback_provider(Arc::clone(&self.source.cpu));
        if let Some((library, selection)) = &self.source.plugin_host_resources
            && let Some(resources) = crate::native_decode_device::prepare_plugin_host_resources(
                self.source.cpu.as_ref(),
                library,
                Some(*selection),
            )?
        {
            builder = builder.execution_resources(Arc::new(resources));
        }
        for (port, axis, extent) in &self.source.base_dimensions {
            builder = builder.dimension_override(port, *axis, *extent);
        }
        for (port, axis, extent) in &self.source.shape_axes {
            let value = extent.resolve(query, past, total);
            builder = builder.dimension_override(port, *axis, value);
        }
        builder = builder.runtime_policy(crate::native_decode_device::session_runtime_policy());
        let session = builder.build().with_context(|| {
            format!("compile external KV decoder for query {query} and past {past}")
        })?;
        NativeDecodeSession::from_session_with_io(session, &self.source.abi)
    }
}

/// Borrow one request's working state while the declared generation workflow runs.
pub(crate) struct ExternalKvLoop<'a, B, F> {
    pub(crate) decoder: &'a mut NativeExternalKvDecoder<B>,
    pub(crate) prompt: &'a [TokenId],
    pub(crate) pending: Vec<TokenId>,
    pub(crate) allocate: F,
}

impl<B, F> crate::decode_loop::DecodeLoopBackend for ExternalKvLoop<'_, B, F>
where
    B: ExternalDeviceAllocation,
    F: FnMut(DataType, &[usize]) -> anyhow::Result<B>,
{
    fn context_len(&self) -> usize {
        self.decoder.prefix_len().saturating_add(self.pending.len())
    }

    fn processor_prompt_tokens(&self) -> &[TokenId] {
        self.prompt
    }

    fn next_logits(&mut self) -> anyhow::Result<crate::logits_batch::LogitsRow> {
        self.decoder
            .forward(&self.pending, &mut self.allocate)?
            .pop()
            .context("external KV decoder produced no logits for the current step")
    }

    fn commit_token(&mut self, token: TokenId) -> anyhow::Result<()> {
        self.pending.clear();
        self.pending.push(token);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{ffi::c_void, ptr::NonNull};

    #[test]
    fn explicit_plugin_host_resources_require_funding_before_model_admission() {
        enum Unallocated {}

        // SAFETY: this uninhabitable allocation is never constructed or bound.
        // Its methods cannot provide an address to the runtime.
        unsafe impl ExternalDeviceAllocation for Unallocated {
            fn address(&self) -> NonNull<c_void> {
                match *self {}
            }
            fn byte_len(&self) -> usize {
                match *self {}
            }
        }

        let device = NativeDecodeDevice::Plugin {
            library: "unused-plugin-library".into(),
            registration_name: None,
            session_options: Default::default(),
            provider_name: "test-provider".into(),
            require_full_graph: true,
            dimension_overrides: vec![],
            plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
                crate::NativePluginHostArenaCapacities {
                    weights: onnx_runtime_ep_api::CapacityRange::exact(4096),
                    session_workspace: onnx_runtime_ep_api::CapacityRange::exact(4096),
                    step_workspace: onnx_runtime_ep_api::CapacityRange::exact(4096),
                },
            )),
        };
        let error = NativeExternalKvDecoder::<Unallocated>::new(
            "unused-model.onnx".into(),
            device,
            DecoderAbi::default(),
            vec![("tokens".into(), 1, NativeDecodeExtent::Query)],
        )
        .err()
        .expect("ungoverned explicit arenas should fail before loading a model");
        assert!(format!("{error:#}").contains("require governed CPU Host resources"));
    }
}
