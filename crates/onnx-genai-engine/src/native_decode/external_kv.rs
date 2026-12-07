//! Own caller-allocated KV buffers across fixed-shape native plugin forwards.

use std::{
    collections::{BTreeMap, VecDeque},
    ffi::c_void,
    num::NonZeroUsize,
    path::PathBuf,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use anyhow::{Context, bail, ensure};
use onnx_genai_metadata::DecoderAbi;
use onnx_runtime_ep_api::ExecutionProvider;
use onnx_runtime_ep_cpu::{CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_ir::{DataType, as_static_shape};
use onnx_runtime_session::{
    DeviceBindingTransferStats, ExternalMemorySpec, InferenceSession, PreparedSessionModel,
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

/// An owned device allocation for one dense KV tensor.
///
/// # Safety
/// The allocation must be exclusive, initialized or GPU-writable as appropriate,
/// on the selected executor's device, and valid at the returned address for
/// `byte_len` bytes for the entire lifetime of its owner. The address cannot
/// change when the owner moves.
pub unsafe trait NativeExternalKvBuffer {
    fn address(&self) -> NonNull<c_void>;
    fn byte_len(&self) -> usize;
}

// SAFETY: the native allocator ABI returns unique owned dense storage that
// remains valid at its binding address until this owner is released.
unsafe impl NativeExternalKvBuffer for onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensor {
    fn address(&self) -> NonNull<c_void> {
        self.address()
    }

    fn byte_len(&self) -> usize {
        self.byte_len()
    }
}

struct KvTensor<B> {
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
    provider: Arc<dyn ExecutionProvider>,
    cpu: Arc<dyn ExecutionProvider>,
    host_arenas: Option<(PathBuf, crate::NativePluginHostArenaCapacities)>,
    base_dimensions: Vec<(String, usize, usize)>,
    abi: DecoderAbi,
    shape_axes: Vec<(String, usize, NativeDecodeExtent)>,
}

impl<B: NativeExternalKvBuffer> NativeExternalKvDecoder<B> {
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
        let NativeDecodeDevice::Plugin {
            library,
            registration_name,
            provider_name,
            require_full_graph: true,
            dimension_overrides: base_dimensions,
            host_arenas,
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
        if host_arenas.is_some() {
            crate::native_decode_device::plugin_host_funding(cpu.as_ref())
                .context("validate external KV decoder Host arenas before model admission")?;
        }
        let host_arenas = host_arenas.map(|capacities| (library.clone(), capacities));
        let provider: Arc<dyn ExecutionProvider> = Arc::new(
            crate::native_decode_device::plugin_execution_provider(
                library,
                registration_name,
                provider_name,
                true,
                Arc::clone(&cpu),
            )
            .context("initialize strict external KV plugin")?,
        );
        let model_path = model
            .canonicalize()
            .with_context(|| format!("resolve external KV ONNX model '{}'", model.display()))?;
        let mut builder = InferenceSession::builder()
            .model(&model)
            .execution_provider(Arc::clone(&provider));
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
            host_arenas,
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
        let mut bindings = Vec::with_capacity(decoder.present_to_past.len() + self.past.len());
        for (input, tensor) in &self.past {
            // SAFETY: these buffers remain read-only throughout this synchronous step.
            bindings.push(unsafe {
                decoder.bind_external_kv(ExternalMemorySpec::input(
                    input,
                    None::<String>,
                    tensor.dtype,
                    tensor.shape.clone(),
                    tensor.shape.clone(),
                    tensor.buffer.address().as_ptr(),
                    tensor.buffer.byte_len(),
                ))
            }?);
        }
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
            // SAFETY: the allocator's buffer owner guarantees a distinct, stable
            // writable allocation. The map retains it until every binding drops.
            bindings.push(unsafe {
                decoder.bind_external_kv(ExternalMemorySpec::output(
                    &port.name,
                    port.dtype,
                    shape.clone(),
                    shape.clone(),
                    buffer.address().as_ptr(),
                    buffer.byte_len(),
                ))
            }?);
            next.insert(
                input.clone(),
                KvTensor {
                    dtype: port.dtype,
                    shape,
                    buffer,
                },
            );
        }
        let result = decoder.decode_with_external_kv(tokens, past, &mut bindings)?;
        self.binding_stats = bindings
            .iter()
            .map(|binding| binding.transfer_stats())
            .collect();
        drop(bindings);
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
            .execution_provider(Arc::clone(&self.source.provider))
            .fallback_execution_provider(Arc::clone(&self.source.cpu));
        if let Some((library, capacities)) = &self.source.host_arenas
            && let Some(resources) = crate::native_decode_device::prepare_plugin_host_arenas(
                self.source.cpu.as_ref(),
                library,
                Some(*capacities),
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
    B: NativeExternalKvBuffer,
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

    #[test]
    fn explicit_host_arenas_require_funding_before_model_admission() {
        enum Unallocated {}

        // SAFETY: this uninhabitable allocation is never constructed or bound.
        // Its methods cannot provide an address to the runtime.
        unsafe impl NativeExternalKvBuffer for Unallocated {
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
            provider_name: "test-provider".into(),
            require_full_graph: true,
            dimension_overrides: vec![],
            host_arenas: Some(crate::NativePluginHostArenaCapacities {
                weights: 4096,
                session_workspace: 4096,
                step_workspace: 4096,
            }),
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
