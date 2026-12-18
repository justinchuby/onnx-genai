//! ORT Session — represents a loaded model.

use crate::value::OrtValueExt as _;
use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

pub use nxrt_runtime_config::CudaAttentionMode;
#[cfg(test)]
use nxrt_runtime_config::EpSelection;

use crate::thread_affinity::{OwnerThread, ThreadAccess, ThreadAffinity};
use crate::{Allocator, DataType, Environment, IoBinding, MemoryInfo, OrtError, Result, Value};

#[cfg(feature = "cuda")]
mod cuda;
mod env_config;
pub mod ep_compat;
mod options;
mod plugin;
mod providers;

pub use ep_compat::{
    EpCapabilities, HardwareKind, ResolvedEp, capability, resolve_execution_provider,
    selectable_execution_providers,
};
pub use options::{
    SessionOptions, USE_ENV_ALLOCATORS, available_execution_providers, ep_selection,
};

#[cfg(test)]
use env_config::requested_strict_provider;
use env_config::{
    cuda_device_id_from_env, device_kv_enabled_from_env, effective_intra_op_threads,
    fixed_capacity_present_binding_supported, requested_non_cpu_provider,
    shared_kv_present_binding_opt_in_from_env,
};
use providers::{
    ExecutionProviderAppendError, add_session_config_entry, append_execution_providers,
    apply_webgpu_provider_options,
};

#[cfg(all(test, feature = "cuda"))]
use cuda::{
    cuda_library_search_path, cuda_provider_library_name, cuda_provider_options,
    cuda_provider_unavailable_error,
};
#[cfg(test)]
use providers::{append_execution_provider, named_provider_options, provider_is_available};

use nxrt_model_io::{GraphIo, TensorInfo};

impl GraphIo for Session {
    fn inputs(&self) -> &[TensorInfo] {
        &self.inputs
    }

    fn outputs(&self) -> &[TensorInfo] {
        &self.outputs
    }

    fn input_names(&self) -> &[String] {
        &self.input_names
    }

    fn output_names(&self) -> &[String] {
        &self.output_names
    }
}

fn cpu_fallback_allowed(options: &SessionOptions) -> bool {
    options.allow_cpu_fallback
        && requested_non_cpu_provider(options)
        && !options
            .execution_providers
            .iter()
            .any(ResolvedEp::is_unsupported_name)
}

fn cpu_provider() -> ResolvedEp {
    resolve_execution_provider(&ep_selection("cpu"))
}

fn implicit_cpu_ep_fallback_disabled(options: &SessionOptions) -> bool {
    requested_non_cpu_provider(options)
        && !options.allow_cpu_fallback
        && !options.has_session_config("session.disable_cpu_ep_fallback")
}

#[derive(Clone)]
struct ExecutionProviderCandidate {
    providers: Vec<ResolvedEp>,
    allow_cpu_nodes: bool,
    whole_session_cpu_fallback: bool,
}

fn execution_provider_candidates(options: &SessionOptions) -> Vec<ExecutionProviderCandidate> {
    let providers = &options.execution_providers;
    if providers.is_empty() {
        return vec![ExecutionProviderCandidate {
            providers: vec![cpu_provider()],
            allow_cpu_nodes: false,
            whole_session_cpu_fallback: false,
        }];
    }

    let first_cpu = providers
        .iter()
        .position(|provider| provider.caps.is_host())
        .unwrap_or(providers.len());
    let mut candidates = Vec::new();
    let cpu_permitted = first_cpu < providers.len() || cpu_fallback_allowed(options);
    for start in 0..first_cpu {
        let accelerator_suffix = providers[start..first_cpu].to_vec();
        candidates.push(ExecutionProviderCandidate {
            providers: accelerator_suffix.clone(),
            allow_cpu_nodes: false,
            whole_session_cpu_fallback: false,
        });
        if cpu_permitted {
            candidates.push(ExecutionProviderCandidate {
                providers: accelerator_suffix,
                allow_cpu_nodes: true,
                whole_session_cpu_fallback: false,
            });
        }
    }

    if first_cpu < providers.len() {
        candidates.push(ExecutionProviderCandidate {
            providers: vec![providers[first_cpu].clone()],
            allow_cpu_nodes: false,
            whole_session_cpu_fallback: first_cpu > 0,
        });
    } else if cpu_fallback_allowed(options) {
        candidates.push(ExecutionProviderCandidate {
            providers: vec![cpu_provider()],
            allow_cpu_nodes: false,
            whole_session_cpu_fallback: true,
        });
    } else if candidates.is_empty() {
        candidates.push(ExecutionProviderCandidate {
            providers: vec![providers[0].clone()],
            allow_cpu_nodes: false,
            whole_session_cpu_fallback: false,
        });
    }

    candidates
}

fn provider_names(providers: &[ResolvedEp]) -> String {
    providers
        .iter()
        .map(|provider| provider.selection.name.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn prune_failed_provider_from_candidates(
    candidates: &mut [ExecutionProviderCandidate],
    failed: &ResolvedEp,
) {
    for candidate in candidates {
        candidate
            .providers
            .retain(|provider| !provider.same_configuration_as(failed));
    }
}

fn query_node_cpu_fallback_used(
    _session: NonNull<nxrt_ort_sys::OrtSession>,
    allowed: bool,
) -> Option<bool> {
    if !allowed {
        return Some(false);
    }
    // ORT's stable C API reports available providers and lets us disable CPU EP
    // fallback, but it does not expose finalized per-node EP assignment for a
    // loaded session. Keep "allowed" and "used" distinct: callers can see that
    // CPU node fallback was permitted, but must not treat that as proof that CPU
    // executed nodes. A provider-specific runner with placement telemetry can
    // fill this in later.
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedExecutionProvider {
    pub name: String,
    pub reason: String,
}

/// Queryable execution-provider placement selected for a loaded session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionProviderStatus {
    pub active: Vec<String>,
    pub skipped: Vec<SkippedExecutionProvider>,
    pub whole_session_cpu_fallback: bool,
    pub node_cpu_fallback_allowed: bool,
    /// Whether CPU actually executed graph nodes through ORT's internal
    /// per-node fallback. `None` means the linked ORT C API does not expose
    /// enough placement metadata to distinguish "allowed" from "used".
    pub node_cpu_fallback_used: Option<bool>,
}

impl ExecutionProviderStatus {
    #[must_use]
    pub fn summary(&self) -> String {
        let mut summary = if self.active.is_empty() {
            "cpu".to_string()
        } else {
            self.active.join(", ")
        };
        match self.node_cpu_fallback_used {
            Some(true) => summary.push_str(" (CPU node fallback used)"),
            Some(false) => {}
            None if self.node_cpu_fallback_allowed => {
                summary.push_str(" (CPU node fallback allowed; actual placement unavailable)")
            }
            None => {}
        }
        if self.whole_session_cpu_fallback {
            summary.push_str(" (CPU session fallback)");
        }
        if !self.skipped.is_empty() {
            let skipped = self
                .skipped
                .iter()
                .map(|provider| provider.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            summary.push_str(&format!("; skipped: {skipped}"));
        }
        summary
    }
}

/// A run failure tagged with whether the model was actually invoked.
#[derive(Debug)]
pub enum RunPhaseError {
    Setup(OrtError),
    Invoked(OrtError),
}

struct GraphRunOptions {
    ptr: NonNull<nxrt_ort_sys::OrtRunOptions>,
    api: &'static nxrt_ort_sys::OrtApi,
}

impl GraphRunOptions {
    fn new(graph_id: i32) -> Result<Self> {
        let api = crate::error::api()?;
        let create = api
            .CreateRunOptions
            .ok_or(OrtError::ApiUnavailable("CreateRunOptions"))?;
        let add_entry = api
            .AddRunConfigEntry
            .ok_or(OrtError::ApiUnavailable("AddRunConfigEntry"))?;
        api.ReleaseRunOptions
            .ok_or(OrtError::ApiUnavailable("ReleaseRunOptions"))?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: ORT fills the out-parameter with a newly owned handle.
        crate::error::check_status(unsafe { create(&mut ptr) })?;
        let options = Self {
            ptr: NonNull::new(ptr).ok_or(OrtError::NullPointer)?,
            api,
        };
        let value = CString::new(graph_id.to_string()).expect("integer has no NUL");
        // SAFETY: all handles and C strings are live until the call returns.
        crate::error::check_status(unsafe {
            add_entry(
                options.ptr.as_ptr(),
                c"gpu_graph_id".as_ptr(),
                value.as_ptr(),
            )
        })?;
        Ok(options)
    }

    fn ptr_or_null(options: Option<&Self>) -> *const nxrt_ort_sys::OrtRunOptions {
        options.map_or(std::ptr::null(), |options| options.ptr.as_ptr())
    }
}

impl Drop for GraphRunOptions {
    fn drop(&mut self) {
        if let Some(release) = self.api.ReleaseRunOptions {
            // SAFETY: this is the unique owner of the run options handle.
            unsafe { release(self.ptr.as_ptr()) };
        }
    }
}

impl RunPhaseError {
    pub fn into_inner(self) -> OrtError {
        match self {
            Self::Setup(err) | Self::Invoked(err) => err,
        }
    }
}

#[derive(Debug)]
enum SessionAttemptError {
    ProviderAppend(ExecutionProviderAppendError),
    Other(OrtError),
}

impl SessionAttemptError {
    fn into_ort_error(self) -> OrtError {
        match self {
            Self::ProviderAppend(err) => err.source,
            Self::Other(err) => err,
        }
    }
}

impl From<OrtError> for SessionAttemptError {
    fn from(value: OrtError) -> Self {
        Self::Other(value)
    }
}

/// Create one ORT session, trying the requested execution-provider chain and its
/// declared fallbacks in order.
///
/// Shared by the from-path and from-bytes constructors so an execution island
/// linked in memory selects its provider exactly like a package component loaded
/// from disk. Returns the session pointer, the options that actually succeeded,
/// whether the whole session fell back to CPU, and every provider that was tried
/// and rejected along the way.
fn create_session_with_provider_fallback(
    options: &SessionOptions,
    create_session: impl Fn(
        &SessionOptions,
    )
        -> std::result::Result<*mut nxrt_ort_sys::OrtSession, SessionAttemptError>,
) -> Result<(
    *mut nxrt_ort_sys::OrtSession,
    SessionOptions,
    bool,
    Vec<SkippedExecutionProvider>,
)> {
    let mut candidates = execution_provider_candidates(options);
    let mut skipped_providers: Vec<SkippedExecutionProvider> = Vec::new();
    let mut last_error = None;
    let mut loaded = None;
    let mut index = 0;

    while index < candidates.len() {
        if candidates[index].providers.is_empty() {
            index += 1;
            continue;
        }
        let candidate_plan = candidates[index].clone();
        let candidate = options.for_execution_providers(
            candidate_plan.providers.clone(),
            candidate_plan.allow_cpu_nodes,
        );
        match create_session(&candidate) {
            Ok(ptr) => {
                loaded = Some((ptr, candidate, candidate_plan.whole_session_cpu_fallback));
                break;
            }
            Err(err)
                if candidate_plan
                    .providers
                    .iter()
                    .any(ResolvedEp::is_unsupported_name) =>
            {
                return Err(err.into_ort_error());
            }
            Err(SessionAttemptError::ProviderAppend(append_error)) => {
                let failed_provider = append_error.provider_name.clone();
                let failed_position = append_error.provider_index + 1;
                let reason = append_error.source.to_string();
                tracing::warn!(
                    "ORT session creation failed while appending execution provider {failed_provider} (position {failed_position}) in requested chain {}; removing only that provider and retrying the remaining explicitly requested alternatives: {}",
                    provider_names(&candidate_plan.providers),
                    reason
                );
                if !skipped_providers
                    .iter()
                    .any(|provider| provider.name == failed_provider)
                {
                    skipped_providers.push(SkippedExecutionProvider {
                        name: failed_provider.clone(),
                        reason: reason.clone(),
                    });
                }
                prune_failed_provider_from_candidates(
                    &mut candidates[index..],
                    &candidate_plan.providers[append_error.provider_index],
                );
                if candidates[index].providers.is_empty() {
                    index += 1;
                }
                last_error = Some(append_error.source);
            }
            Err(err)
                if candidates[index + 1..]
                    .iter()
                    .any(|plan| !plan.providers.is_empty()) =>
            {
                let err = err.into_ort_error();
                let current_first = candidate_plan
                    .providers
                    .first()
                    .map(|provider| provider.selection.name.as_str());
                let next_first = candidates[index + 1..]
                    .iter()
                    .find(|plan| !plan.providers.is_empty())
                    .and_then(|plan| {
                        plan.providers
                            .first()
                            .map(|provider| provider.selection.name.as_str())
                    });
                tracing::warn!(
                    "ORT session creation failed for requested execution provider chain {}; trying the next explicitly requested provider alternative: {err}",
                    provider_names(&candidate_plan.providers)
                );
                if current_first != next_first
                    && let Some(skipped) = current_first
                    && !skipped_providers
                        .iter()
                        .any(|provider| provider.name == skipped)
                {
                    skipped_providers.push(SkippedExecutionProvider {
                        name: skipped.to_string(),
                        reason: err.to_string(),
                    });
                }
                last_error = Some(err);
                index += 1;
            }
            Err(err) => {
                last_error = Some(err.into_ort_error());
                break;
            }
        }
    }

    let (ptr, effective_options, cpu_fallback_used) = if let Some(loaded) = loaded {
        loaded
    } else {
        return Err(last_error.unwrap_or_else(|| {
            OrtError::InvalidArgument("no execution provider was available to try".into())
        }));
    };
    Ok((ptr, effective_options, cpu_fallback_used, skipped_providers))
}

/// An ORT inference session (a loaded model).
pub struct Session {
    ptr: NonNull<nxrt_ort_sys::OrtSession>,
    _model_path: String,
    input_names: Vec<String>,
    output_names: Vec<String>,
    inputs: Vec<TensorInfo>,
    outputs: Vec<TensorInfo>,
    /// Execution providers active for this session (priority order). Used to
    /// decide whether device-resident KV buffers can be allocated.
    execution_providers: Vec<ResolvedEp>,
    /// Whether the session was created with EP graph capture enabled
    /// (CUDA `enable_cuda_graph=1`). Decode runners use this to drive the
    /// static-shape captured-graph replay path.
    graph_capture: bool,
    /// Whether session creation explicitly retried on CPU after a requested
    /// non-CPU provider failed.
    cpu_fallback_used: bool,
    /// Providers that were tried before the active provider and rejected.
    skipped_providers: Vec<SkippedExecutionProvider>,
    /// ORT's internal per-node CPU fallback is allowed for this session.
    node_cpu_fallback_allowed: bool,
    /// Whether ORT actually placed nodes on CPU through internal fallback.
    node_cpu_fallback_used: Option<bool>,
    /// Guards `Run` against overlapping calls when this session's providers or
    /// graph-capture state make concurrent runs unsafe. Sessions that
    /// [`Session::supports_concurrent_run`] are guarded as
    /// [`ThreadAffinity::Shared`], i.e. the guard costs one branch and never
    /// refuses.
    run_affinity: OwnerThread,
}

/// The exact encoded representation admitted before entering ORT.
struct AdmittedModelSnapshot {
    source_path: std::path::PathBuf,
    bytes: Vec<u8>,
    options: SessionOptions,
}
impl AdmittedModelSnapshot {
    fn read(path: &Path, options: SessionOptions) -> Result<Self> {
        let options = options.for_model_snapshot(path)?;
        let bytes =
            nxrt_loader::read_model_binary(path, &options.onnx_load_limits).map_err(|error| {
                OrtError::InvalidArgument(format!("admit ONNX model '{}': {error}", path.display()))
            })?;
        nxrt_loader::proto::admit_model(&bytes, &options.onnx_load_limits).map_err(|error| {
            OrtError::InvalidArgument(format!("inspect ONNX model '{}': {error}", path.display()))
        })?;
        Ok(Self {
            source_path: path.to_path_buf(),
            bytes,
            options,
        })
    }
}

impl Session {
    /// Load an ONNX model from serialized protobuf bytes.
    ///
    /// This is used by workflow execution-island lowering, which links several
    /// package components into one optimizer-visible ORT session without
    /// materializing a generated model file.
    pub fn from_model_bytes(
        env: &Environment,
        model_name: impl Into<String>,
        bytes: &[u8],
        options: SessionOptions,
    ) -> Result<Self> {
        Self::from_model_bytes_with_external_files(env, model_name, bytes, &[], options)
    }

    /// Load an in-memory model and supply its external-data files from memory.
    ///
    /// File names must exactly match `TensorProto.external_data.location`.
    /// ORT copies the referenced initializer ranges during session creation, so
    /// the provided buffers need not outlive this call.
    pub fn from_model_bytes_with_external_files(
        env: &Environment,
        model_name: impl Into<String>,
        bytes: &[u8],
        external_files: &[(String, Vec<u8>)],
        options: SessionOptions,
    ) -> Result<Self> {
        nxrt_loader::proto::admit_model(bytes, &options.onnx_load_limits).map_err(|error| {
            OrtError::InvalidArgument(format!("admit in-memory ONNX model: {error}"))
        })?;
        let api = crate::error::api()?;
        let create_session = |opts: &SessionOptions| -> std::result::Result<
            *mut nxrt_ort_sys::OrtSession,
            SessionAttemptError,
        > {
            let session_options = RawSessionOptions::new(env, opts)?;
            if !external_files.is_empty() {
                let add = api.AddExternalInitializersFromFilesInMemory.ok_or(
                    OrtError::ApiUnavailable("AddExternalInitializersFromFilesInMemory"),
                )?;
                #[cfg(not(windows))]
                let names = external_files
                    .iter()
                    .map(|(name, _)| {
                        CString::new(name.as_str()).map_err(|_| {
                            OrtError::InvalidArgument(format!(
                                "external initializer file name contains NUL: {name}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                #[cfg(windows)]
                let names = external_files
                    .iter()
                    .map(|(name, _)| {
                        if name.contains('\0') {
                            return Err(OrtError::InvalidArgument(format!(
                                "external initializer file name contains NUL: {name}"
                            )));
                        }
                        Ok(name
                            .encode_utf16()
                            .chain(std::iter::once(0))
                            .collect::<Vec<_>>())
                    })
                    .collect::<Result<Vec<_>>>()?;
                let name_ptrs = names.iter().map(|name| name.as_ptr()).collect::<Vec<_>>();
                let buffers = external_files
                    .iter()
                    .map(|(_, bytes)| bytes.as_ptr().cast_mut().cast())
                    .collect::<Vec<_>>();
                let lengths = external_files
                    .iter()
                    .map(|(_, bytes)| bytes.len())
                    .collect::<Vec<_>>();
                // SAFETY: all arrays contain `external_files.len()` entries
                // and their strings/buffers remain live through the call.
                crate::error::check_status(unsafe {
                    add(
                        session_options.as_ptr().cast_mut(),
                        name_ptrs.as_ptr(),
                        buffers.as_ptr(),
                        lengths.as_ptr(),
                        external_files.len(),
                    )
                })?;
            }
            let create = api
                .CreateSessionFromArray
                .ok_or(OrtError::ApiUnavailable("CreateSessionFromArray"))?;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `env` and `session_options` are live handles, `bytes`
            // remains valid for the call, and `ptr` is an out-parameter.
            crate::error::check_status(unsafe {
                create(
                    env.as_ptr(),
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    session_options.as_ptr(),
                    &mut ptr,
                )
            })?;
            Ok(ptr)
        };
        // An in-memory model picks its execution provider exactly like a model
        // loaded from disk: an execution island is linked package components, so
        // it must not silently land on a different provider than the components
        // it replaces.
        let (ptr, effective_options, cpu_fallback_used, skipped_providers) =
            create_session_with_provider_fallback(&options, create_session)?;
        let model_name = model_name.into();
        tracing::info!("Loading in-memory model: {model_name}");
        Self::from_created_session(
            ptr,
            model_name,
            &effective_options,
            cpu_fallback_used,
            skipped_providers,
        )
    }

    /// Load a model from an ONNX file.
    pub fn new(env: &Environment, path: &Path, options: SessionOptions) -> Result<Self> {
        Self::from_admitted_snapshot(env, AdmittedModelSnapshot::read(path, options)?)
    }

    fn from_admitted_snapshot(env: &Environment, snapshot: AdmittedModelSnapshot) -> Result<Self> {
        let AdmittedModelSnapshot {
            source_path,
            bytes,
            options,
        } = snapshot;
        let path = source_path.as_path();
        let api = crate::error::api()?;

        // Every attempt consumes this same admitted snapshot. Resource config
        // retains the original model directory without reopening the model file.
        let create_session = |opts: &SessionOptions| -> std::result::Result<
            *mut nxrt_ort_sys::OrtSession,
            SessionAttemptError,
        > {
            let session_options = RawSessionOptions::new(env, opts)?;
            let mut ptr = std::ptr::null_mut();
            let create = api
                .CreateSessionFromArray
                .ok_or(OrtError::ApiUnavailable("CreateSessionFromArray"))?;
            // SAFETY: handles are valid, bytes retain the admitted owned snapshot
            // through every synchronous attempt, and ptr is a valid out-param.
            crate::error::check_status(unsafe {
                create(
                    env.as_ptr(),
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    session_options.as_ptr(),
                    &mut ptr,
                )
            })?;
            Ok(ptr)
        };

        let (ptr, effective_options, cpu_fallback_used, skipped_providers) =
            create_session_with_provider_fallback(&options, create_session)?;
        tracing::info!("Loading model: {}", path.display());

        Self::from_created_session(
            ptr,
            path.display().to_string(),
            &effective_options,
            cpu_fallback_used,
            skipped_providers,
        )
    }

    /// Record a freshly created ORT session together with the provider outcome
    /// that produced it, querying the graph I/O and CPU-fallback placement once.
    fn from_created_session(
        ptr: *mut nxrt_ort_sys::OrtSession,
        model_path: String,
        effective_options: &SessionOptions,
        cpu_fallback_used: bool,
        skipped_providers: Vec<SkippedExecutionProvider>,
    ) -> Result<Self> {
        let node_cpu_fallback_allowed =
            requested_non_cpu_provider(effective_options) && effective_options.allow_cpu_fallback;
        let ptr = NonNull::new(ptr).ok_or(OrtError::NullPointer)?;
        let node_cpu_fallback_used = query_node_cpu_fallback_used(ptr, node_cpu_fallback_allowed);
        let inputs = query_io(ptr.as_ptr(), IoKind::Input)?;
        let outputs = query_io(ptr.as_ptr(), IoKind::Output)?;
        let input_names = inputs.iter().map(|info| info.name.clone()).collect();
        let output_names = outputs.iter().map(|info| info.name.clone()).collect();

        let execution_providers = effective_options.execution_providers.clone();
        let graph_capture = effective_options.graph_capture;
        let run_affinity = OwnerThread::new(
            "Session",
            match concurrent_run_support(&execution_providers, graph_capture) {
                ConcurrentRunSupport::Supported => ThreadAffinity::Shared,
                ConcurrentRunSupport::Unsupported { .. } => ThreadAffinity::Exclusive,
            },
        );

        Ok(Self {
            ptr,
            _model_path: model_path,
            input_names,
            output_names,
            inputs,
            outputs,
            execution_providers,
            graph_capture,
            cpu_fallback_used,
            skipped_providers,
            node_cpu_fallback_allowed,
            node_cpu_fallback_used,
            run_affinity,
        })
    }

    /// Run uncaptured inference with named inputs, returns named outputs.
    pub fn run(&self, inputs: &[(&str, &Value)]) -> Result<Vec<Value>> {
        let _access = self.enter_run("run")?;
        let input_names: Vec<CString> = inputs
            .iter()
            .map(|(name, _)| {
                CString::new(*name).map_err(|_| {
                    OrtError::InvalidArgument(format!("input name contains NUL: {name}"))
                })
            })
            .collect::<Result<_>>()?;
        let input_name_ptrs: Vec<*const std::ffi::c_char> =
            input_names.iter().map(|name| name.as_ptr()).collect();
        let input_value_ptrs: Vec<*const nxrt_ort_sys::OrtValue> = inputs
            .iter()
            .map(|(_, value)| value.as_ptr())
            .collect::<Result<_>>()?;

        let output_names: Vec<CString> = self
            .output_names
            .iter()
            .map(|name| {
                CString::new(name.as_str()).map_err(|_| {
                    OrtError::InvalidArgument(format!("output name contains NUL: {name}"))
                })
            })
            .collect::<Result<_>>()?;
        let output_name_ptrs: Vec<*const std::ffi::c_char> =
            output_names.iter().map(|name| name.as_ptr()).collect();
        let mut output_ptrs = vec![std::ptr::null_mut(); output_names.len()];

        let api = crate::error::api()?;
        let run = api.Run.ok_or(OrtError::ApiUnavailable("Run"))?;
        let run_options = self.uncaptured_run_options()?;
        // SAFETY: All name arrays contain NUL-terminated strings alive for the
        // call. Input OrtValues are valid borrowed handles. `output_ptrs` is an
        // array of nulls for ORT to fill with newly allocated OrtValues.
        crate::error::check_status(unsafe {
            run(
                self.ptr.as_ptr(),
                GraphRunOptions::ptr_or_null(run_options.as_ref()),
                input_name_ptrs.as_ptr(),
                input_value_ptrs.as_ptr(),
                input_value_ptrs.len(),
                output_name_ptrs.as_ptr(),
                output_name_ptrs.len(),
                output_ptrs.as_mut_ptr(),
            )
        })?;

        output_ptrs
            .into_iter()
            .map(|ptr| {
                // SAFETY: On successful Run, ORT filled each output pointer with
                // a newly allocated OrtValue that this wrapper now owns.
                unsafe { Value::from_raw(ptr) }
            })
            .collect()
    }

    /// Run uncaptured inference using pre-bound I/O.
    pub fn run_with_binding(&self, binding: &IoBinding<'_>) -> Result<()> {
        let _session_access = self.enter_run("run_with_binding")?;
        let _binding_access = binding.enter_run("run_with_binding")?;
        let api = crate::error::api()?;
        let run = api
            .RunWithBinding
            .ok_or(OrtError::ApiUnavailable("RunWithBinding"))?;
        let run_options = self.uncaptured_run_options()?;
        // SAFETY: session and binding are valid ORT handles. The optional
        // run options remain live until the call returns.
        crate::error::check_status(unsafe {
            run(
                self.ptr.as_ptr(),
                GraphRunOptions::ptr_or_null(run_options.as_ref()),
                binding.as_ptr(),
            )
        })
    }

    fn uncaptured_run_options(&self) -> Result<Option<GraphRunOptions>> {
        self.graph_capture
            .then(|| GraphRunOptions::new(-1))
            .transpose()
    }

    /// Whether this session was created with EP graph capture enabled.
    pub fn graph_capture(&self) -> bool {
        self.graph_capture
    }

    /// Whether ORT permits several threads to run this session at once.
    ///
    /// A session worker pool may only share one [`Session`] across threads when
    /// this is `true`; otherwise each worker needs its own session. It answers
    /// from the providers this session actually resolved to plus its
    /// graph-capture state, never from a model or vendor name, and fails closed
    /// when a provider does not declare [`capability::CONCURRENT_RUN`].
    ///
    /// Use [`Session::concurrent_run_support`] when the caller has to explain
    /// the refusal.
    #[must_use]
    pub fn supports_concurrent_run(&self) -> bool {
        matches!(
            self.concurrent_run_support(),
            ConcurrentRunSupport::Supported
        )
    }

    /// [`Session::supports_concurrent_run`], with the reason for a refusal.
    #[must_use]
    pub fn concurrent_run_support(&self) -> ConcurrentRunSupport {
        concurrent_run_support(&self.execution_providers, self.graph_capture)
    }

    /// Take this session for one run.
    ///
    /// Sessions whose providers support concurrent `Run` are shared, so this
    /// costs a branch and never refuses. For the rest — a graph-capturing
    /// session above all, whose capture/replay state machine lives in the
    /// session and not in the call — it turns a second concurrent run into a
    /// named error instead of a corrupted capture.
    fn enter_run(&self, operation: &'static str) -> Result<ThreadAccess<'_>> {
        self.run_affinity.enter(operation).map_err(Into::into)
    }

    /// The guard that decides whether two threads may run this session at once.
    #[must_use]
    pub fn run_thread_affinity(&self) -> &OwnerThread {
        &self.run_affinity
    }

    /// Execution providers this session actually runs on, in priority order.
    pub fn execution_providers(&self) -> &[ResolvedEp] {
        &self.execution_providers
    }

    /// Whether session creation explicitly retried on CPU after a non-CPU EP
    /// failed. Benchmark harnesses should reject results when this is true.
    pub fn cpu_fallback_used(&self) -> bool {
        self.cpu_fallback_used
    }

    /// Providers skipped before choosing the active provider.
    pub fn skipped_execution_providers(&self) -> &[SkippedExecutionProvider] {
        &self.skipped_providers
    }

    /// Whether ORT's internal per-node CPU fallback was left allowed for this
    /// session because the caller explicitly requested fallback semantics.
    pub fn node_cpu_fallback_allowed(&self) -> bool {
        self.node_cpu_fallback_allowed
    }

    /// Whether ORT actually placed nodes on CPU through internal fallback.
    ///
    /// `None` means the linked ORT C API does not expose per-node placement
    /// metadata for this session, so callers must not treat "allowed" as "used".
    pub fn node_cpu_fallback_used(&self) -> Option<bool> {
        self.node_cpu_fallback_used
    }

    /// Queryable placement summary for status and benchmark harnesses.
    pub fn execution_provider_status(&self) -> ExecutionProviderStatus {
        ExecutionProviderStatus {
            active: self
                .execution_providers
                .iter()
                .map(|provider| provider.selection.name.clone())
                .collect(),
            skipped: self.skipped_providers.clone(),
            whole_session_cpu_fallback: self.cpu_fallback_used,
            node_cpu_fallback_allowed: self.node_cpu_fallback_allowed,
            node_cpu_fallback_used: self.node_cpu_fallback_used,
        }
    }

    /// The CUDA device id this session runs on, if CUDA is active.
    pub fn cuda_device_id(&self) -> Option<i32> {
        self.execution_providers.iter().find_map(|ep| {
            if ep.caps.is_nvidia() && ep.caps.is_gpu() {
                ep.caps.device_id()
            } else {
                None
            }
        })
    }

    /// Run inference using pre-bound I/O, selecting a CUDA-graph annotation.
    ///
    /// `graph_annotation_id` maps to the `gpu_graph_id` run-config entry: `-1`
    /// runs without capture or replay (used for prompt/prefill steps whose
    /// shapes differ), while a stable non-negative id captures the graph on the
    /// first run of that shape and replays it on subsequent runs. This is how
    /// the static-shape decode loop replays a single captured decode graph while
    /// leaving the variable-shape prefill uncaptured.
    pub fn run_with_binding_graph(
        &self,
        binding: &IoBinding<'_>,
        graph_annotation_id: i32,
    ) -> Result<()> {
        self.run_with_binding_graph_phased(binding, graph_annotation_id)
            .map_err(RunPhaseError::into_inner)
    }

    /// Run with graph annotation while distinguishing setup from invocation failures.
    pub fn run_with_binding_graph_phased(
        &self,
        binding: &IoBinding<'_>,
        graph_annotation_id: i32,
    ) -> std::result::Result<(), RunPhaseError> {
        let _session_access = self
            .enter_run("run_with_binding_graph")
            .map_err(RunPhaseError::Setup)?;
        let _binding_access = binding
            .enter_run("run_with_binding_graph")
            .map_err(RunPhaseError::Setup)?;
        let api = crate::error::api().map_err(RunPhaseError::Setup)?;
        let run = api
            .RunWithBinding
            .ok_or(OrtError::ApiUnavailable("RunWithBinding"))
            .map_err(RunPhaseError::Setup)?;
        let run_options =
            GraphRunOptions::new(graph_annotation_id).map_err(RunPhaseError::Setup)?;
        // SAFETY: session, run options, and binding are valid ORT handles.
        crate::error::check_status(unsafe {
            run(
                self.ptr.as_ptr(),
                run_options.ptr.as_ptr(),
                binding.as_ptr(),
            )
        })
        .map_err(RunPhaseError::Invoked)
    }

    /// Release a previously captured CUDA graph so the next run of the matching
    /// annotation id re-captures instead of replaying.
    ///
    /// A captured graph replays against the exact device buffer addresses seen
    /// at capture time. When the [`Session`] is reused across independent
    /// generations (the server binds a fresh prefill each request), the next
    /// generation must re-capture rather than replay a stale graph, so callers
    /// release the captured decode graph on reset.
    pub fn release_captured_graph(&self, graph_annotation_id: i32) -> Result<()> {
        let api = crate::error::api()?;
        let Some(release) = api.SessionReleaseCapturedGraph else {
            return Ok(());
        };
        // SAFETY: `self.ptr` is a valid session handle for the session lifetime.
        crate::error::check_status(unsafe { release(self.ptr.as_ptr(), graph_annotation_id) })
    }

    /// Get input names.
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Get output names.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Get input tensor metadata.
    pub fn inputs(&self) -> &[TensorInfo] {
        &self.inputs
    }

    /// Get output tensor metadata.
    pub fn outputs(&self) -> &[TensorInfo] {
        &self.outputs
    }

    /// Look up a custom ONNX model metadata value by key.
    pub fn custom_metadata_value(&self, key: &str) -> Result<Option<String>> {
        let key = CString::new(key)
            .map_err(|_| OrtError::InvalidArgument("metadata key contains NUL".into()))?;
        let allocator = Allocator::default_cpu()?;
        let api = crate::error::api()?;
        let get_metadata = api
            .SessionGetModelMetadata
            .ok_or(OrtError::ApiUnavailable("SessionGetModelMetadata"))?;
        let lookup = api
            .ModelMetadataLookupCustomMetadataMap
            .ok_or(OrtError::ApiUnavailable(
                "ModelMetadataLookupCustomMetadataMap",
            ))?;
        let release_metadata = api
            .ReleaseModelMetadata
            .ok_or(OrtError::ApiUnavailable("ReleaseModelMetadata"))?;
        let free = api
            .AllocatorFree
            .ok_or(OrtError::ApiUnavailable("AllocatorFree"))?;

        let mut metadata = std::ptr::null_mut();
        // SAFETY: session is valid and metadata is an out-parameter.
        crate::error::check_status(unsafe { get_metadata(self.ptr.as_ptr(), &mut metadata) })?;
        if metadata.is_null() {
            return Ok(None);
        }

        let result = (|| {
            let mut value_ptr = std::ptr::null_mut();
            // SAFETY: metadata, allocator, and key are valid for the call.
            crate::error::check_status(unsafe {
                lookup(metadata, allocator.as_ptr(), key.as_ptr(), &mut value_ptr)
            })?;
            if value_ptr.is_null() {
                return Ok(None);
            }
            // SAFETY: ORT returned a NUL-terminated string allocated by allocator.
            let value = unsafe { CStr::from_ptr(value_ptr) }
                .to_string_lossy()
                .into_owned();
            crate::error::check_status(unsafe { free(allocator.as_ptr(), value_ptr.cast()) })?;
            Ok(Some(value))
        })();

        // SAFETY: metadata was allocated by ORT and is released once.
        unsafe { release_metadata(metadata) };
        result
    }

    pub(crate) fn as_mut_ptr(&self) -> *mut nxrt_ort_sys::OrtSession {
        self.ptr.as_ptr()
    }

    /// Whether a CUDA execution provider is (effectively) active for this session.
    pub fn is_cuda(&self) -> bool {
        self.execution_providers
            .iter()
            .any(|ep| ep.caps.is_nvidia() && ep.caps.is_gpu())
    }

    /// Whether this session's execution provider can accept the runtime-owned,
    /// fixed-capacity present (KV) buffer as a *pre-bound* `present.*` output.
    ///
    /// WHAT: Reports whether the active EP honors ORT's pre-bound,
    /// fixed-capacity present-output contract that the O(1)/token
    /// [`ModelDecodePath::PastPresent`](crate) SharedBuffer decode path depends
    /// on. When TRUE, decode may bind the runtime-owned max-length KV buffer as
    /// the EP's `present.*` output; when FALSE, decode must fall back to the
    /// growing `ZeroCopyRebind` path.
    ///
    /// WHY: CPU, CUDA and WebGPU are the only EPs verified to consume a
    /// fixed-capacity present binding correctly and use the shared buffer
    /// successfully today. The external Metal plugin's growing-shape GQA kernel
    /// instead requests
    /// `capacity + sequence_length` elements at bind time, which fails ORT's
    /// pre-bound output-size check and crashed Metal E2E (see the KV notes in
    /// `nxrt-engine`'s `detect_model_decode_path`). Metal therefore
    /// declares NO fixed-capacity present support by default, preserving today's
    /// `ZeroCopyRebind` behavior. Any unverified current or future EP also
    /// defaults to NO, preventing a new provider from reintroducing this crash
    /// class. Concentrating this EP-identity knowledge in a single semantic
    /// capability keeps `is_metal()` out of decode business logic (RULES.md §2).
    ///
    /// HOW: The CPU, CUDA, and WebGPU allowlist returns TRUE. Everything else,
    /// including Metal, returns FALSE unless the operator explicitly opts in via
    /// `ONNX_GENAI_SHARED_KV_PRESENT_BINDING=1` (see
    /// [`shared_kv_present_binding_opt_in_from_env`]), which lets the default
    /// flip to enabled once the MLX/Metal EP is verified on real Apple-silicon
    /// hardware — with no further code change.
    pub fn supports_fixed_capacity_present_binding(&self) -> bool {
        fixed_capacity_present_binding_supported(
            &self.execution_providers,
            shared_kv_present_binding_opt_in_from_env(),
        )
    }

    /// Create a device-resident allocator for KV buffers, if this session runs
    /// on an execution provider that owns device memory (CUDA or WebGPU).
    ///
    /// Returns `Ok(None)` for CPU/unsupported EPs, so callers keep using the CPU
    /// allocator. If a device EP is selected but ORT cannot produce a matching
    /// allocator (e.g. the EP silently fell back to CPU), the error is logged
    /// and `Ok(None)` is returned so decode still works via CPU buffers.
    pub fn device_kv_allocator(&self) -> Result<Option<Allocator<'_>>> {
        self.device_kv_allocator_with(|memory_info| {
            Allocator::for_session_device(self, memory_info)
        })
    }

    /// Same as [`Session::device_kv_allocator`], but the allocator co-owns the
    /// session instead of borrowing it.
    ///
    /// An owner that stores the session beside the allocator (an execution
    /// island, a workflow component cache) cannot name the borrow the borrowed
    /// form needs, so it takes a strong reference instead: ORT then releases
    /// the allocator before the session no matter which field the owner
    /// declared first.
    pub fn shared_device_allocator(session: &Arc<Session>) -> Result<Option<Allocator<'static>>> {
        session.device_kv_allocator_with(|memory_info| {
            Allocator::for_shared_session_device(Arc::clone(session), memory_info)
        })
    }

    fn device_kv_allocator_with<'a>(
        &self,
        create: impl Fn(MemoryInfo) -> Result<Allocator<'a>>,
    ) -> Result<Option<Allocator<'a>>> {
        if !self
            .execution_providers
            .iter()
            .any(|ep| ep.caps.has(capability::DEVICE_KV))
        {
            return Ok(None);
        }

        // CUDA device-resident KV is on by DEFAULT. Keeping the shared GQA KV
        // buffer in CUDA memory (instead of host memory) eliminates the
        // per-step host<->device KV copies ORT would otherwise insert on every
        // decode step. On Qwen2.5-0.5B this cut `bind_inputs` from ~45ms to
        // ~0.1ms per token and lifted CUDA decode from ~11 to ~265 tok/s
        // (beating Foundry Local) with identical, coherent output. It is
        // therefore no longer gated behind `ONNX_GENAI_WEBGPU_DEVICE_KV`; that
        // flag only opts the still-experimental WebGPU device allocator in.
        #[cfg(feature = "cuda")]
        if let Some(device_id) = self.execution_providers.iter().find_map(|ep| {
            if ep.caps.is_nvidia() && ep.caps.is_gpu() {
                ep.caps.device_id()
            } else {
                None
            }
        }) {
            let memory_info = MemoryInfo::cuda(device_id)?;
            return match create(memory_info) {
                Ok(allocator) => {
                    tracing::info!(device_id, "allocating shared GQA KV on CUDA device memory");
                    Ok(Some(allocator))
                }
                Err(err) => {
                    tracing::warn!(
                        "Could not create CUDA device KV allocator for device {device_id} ({err}); falling back to CPU KV buffers"
                    );
                    Ok(None)
                }
            };
        }

        // WebGPU device-resident KV remains EXPERIMENTAL (ORT 1.27 WebGPU can
        // segfault during multi-step decode), so it stays opt-in via
        // `ONNX_GENAI_WEBGPU_DEVICE_KV=1`.
        if !device_kv_enabled_from_env() {
            return Ok(None);
        }

        let memory_info = match MemoryInfo::webgpu() {
            Ok(info) => info,
            Err(err) => {
                tracing::warn!(
                    "WebGPU device memory info unavailable ({err}); using CPU KV buffers"
                );
                return Ok(None);
            }
        };
        match create(memory_info) {
            Ok(allocator) => {
                tracing::warn!(
                    "ONNX_GENAI_WEBGPU_DEVICE_KV=1: allocating shared GQA KV on the WebGPU device allocator (EXPERIMENTAL; ORT 1.27 WebGPU may segfault during multi-step decode)"
                );
                Ok(Some(allocator))
            }
            Err(err) => {
                tracing::warn!(
                    "Could not create WebGPU device KV allocator ({err}); falling back to CPU KV buffers"
                );
                Ok(None)
            }
        }
    }

    /// Create an allocator for this session's execution device when supported.
    ///
    /// This is the generic counterpart to the decode KV allocation path. It is
    /// used by execution-island I/O binding so CUDA graph capture sees stable,
    /// device-resident input and output addresses.
    pub fn device_allocator(&self) -> Result<Option<Allocator<'_>>> {
        self.device_kv_allocator()
    }

    /// Bind an output for allocation on this session's execution device.
    ///
    /// Returns `false` when the session has no supported device allocator.
    pub fn bind_output_to_execution_device(
        &self,
        binding: &mut IoBinding<'_>,
        name: &str,
    ) -> Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(device_id) = self.cuda_device_id() {
            binding.bind_output_to_device(name, &MemoryInfo::cuda(device_id)?)?;
            return Ok(true);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (binding, name);
        Ok(false)
    }

    /// Check the initialized session's input placements before using a stable
    /// binding. ORT can copy a mismatch at BindInput time; refreshing the
    /// original allocation would then leave the actual bound input stale.
    pub fn inputs_match_binding_placement<'a>(
        &self,
        values: impl IntoIterator<Item = (&'a str, &'a Value)>,
    ) -> Result<bool> {
        let _access = self.enter_run("inputs_match_binding_placement")?;
        let api = crate::error::api()?;
        let get_required = api
            .SessionGetMemoryInfoForInputs
            .ok_or(OrtError::ApiUnavailable("SessionGetMemoryInfoForInputs"))?;
        let get_device_type = api
            .MemoryInfoGetDeviceType
            .ok_or(OrtError::ApiUnavailable("MemoryInfoGetDeviceType"))?;
        let get_memory_type = api
            .MemoryInfoGetDeviceMemType
            .ok_or(OrtError::ApiUnavailable("MemoryInfoGetDeviceMemType"))?;
        let get_vendor = api
            .MemoryInfoGetVendorId
            .ok_or(OrtError::ApiUnavailable("MemoryInfoGetVendorId"))?;
        let get_id = api
            .MemoryInfoGetId
            .ok_or(OrtError::ApiUnavailable("MemoryInfoGetId"))?;
        let mut required = vec![std::ptr::null(); self.inputs().len()];
        // SAFETY: the initialized session owns the descriptors, and the array
        // has exactly one slot per declared input.
        crate::error::check_status(unsafe {
            get_required(self.ptr.as_ptr(), required.as_mut_ptr(), required.len())
        })?;
        let describe = |info: *const nxrt_ort_sys::OrtMemoryInfo| {
            let mut device_type = nxrt_ort_sys::OrtMemoryInfoDeviceType_CPU;
            let mut id = 0;
            // SAFETY: the caller checked the descriptor is live and non-null
            // while holding the session or tensor that owns it.
            unsafe {
                get_device_type(info, &mut device_type);
                crate::error::check_status(get_id(info, &mut id))?;
                Ok::<_, OrtError>((device_type, get_memory_type(info), get_vendor(info), id))
            }
        };
        for (name, value) in values {
            let index = self.inputs().iter().position(|input| input.name == name).ok_or_else(|| {
                OrtError::InvalidArgument(format!(
                    "cannot verify stable binding for unknown input '{name}'; bind a declared session input"
                ))
            })?;
            if required[index].is_null() {
                return Ok(false);
            }
            let actual =
                crate::value::tensor_memory_info(crate::value::OrtValueExt::as_ptr(value)?)?;
            if describe(actual)? != describe(required[index])? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Synchronize this session's CUDA device before or after external buffer copies.
    pub fn synchronize_device(&self) -> Result<()> {
        let Some(device_id) = self.cuda_device_id() else {
            return Ok(());
        };
        #[cfg(feature = "cuda")]
        {
            let _guard = nxrt_cuda_memory::cudart::DeviceGuard::set(device_id)?;
            nxrt_cuda_memory::cudart::device_synchronize().map_err(Into::into)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device_id;
            Err(OrtError::InvalidArgument(
                "CUDA session synchronization requested from a build without CUDA support".into(),
            ))
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Ok(api) = crate::error::api()
            && let Some(release) = api.ReleaseSession
        {
            // SAFETY: `ptr` is owned by this wrapper and released exactly once here.
            unsafe { release(self.ptr.as_ptr()) };
        }
    }
}

/// Whether ORT permits concurrent `Run` calls on one session, and why not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConcurrentRunSupport {
    /// Every resolved provider declares [`capability::CONCURRENT_RUN`] and the
    /// session holds no per-session run state of its own.
    Supported,
    /// Concurrent runs are refused. `reason` names what makes them unsafe and
    /// what a caller can do instead.
    Unsupported { reason: String },
}

impl ConcurrentRunSupport {
    /// The refusal reason, or `None` when concurrent runs are supported.
    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Supported => None,
            Self::Unsupported { reason } => Some(reason),
        }
    }
}

/// Resolve concurrent-run support from what a session actually runs on.
///
/// Two properties decide it, and both are properties of this session rather
/// than of a model or a vendor:
///
/// * **Graph capture.** A capturing session owns a capture/replay state machine
///   keyed by `gpu_graph_id`, and it replays against the exact device addresses
///   seen at capture time. Two threads inside that state machine capture each
///   other's buffers; the corruption is silent, so this fails closed.
/// * **Provider capability.** ORT's session-level contract allows concurrent
///   `Run` only as far as every provider under it does, so an EP that does not
///   declare [`capability::CONCURRENT_RUN`] withdraws it for the whole session.
///   A session with no resolved providers has nothing to declare it, which is
///   also a refusal.
fn concurrent_run_support(
    execution_providers: &[ResolvedEp],
    graph_capture: bool,
) -> ConcurrentRunSupport {
    if graph_capture {
        return ConcurrentRunSupport::Unsupported {
            reason: "this session captures and replays EP graphs, and capture/replay is \
                     per-session state keyed by gpu_graph_id: a second concurrent run would \
                     capture the first run's buffers. Give each worker thread its own \
                     session, or create the session without graph capture."
                .to_owned(),
        };
    }
    if execution_providers.is_empty() {
        return ConcurrentRunSupport::Unsupported {
            reason: "this session resolved no execution provider, so nothing declares that \
                     concurrent Run is safe. Give each worker thread its own session."
                .to_owned(),
        };
    }
    if let Some(provider) = execution_providers
        .iter()
        .find(|ep| !ep.caps.has(capability::CONCURRENT_RUN))
    {
        return ConcurrentRunSupport::Unsupported {
            reason: format!(
                "execution provider '{}' does not declare the '{}' capability, so ORT may not \
                 run this session from two threads at once. Give each worker thread its own \
                 session, or select a provider that declares it.",
                provider.caps.name,
                capability::CONCURRENT_RUN
            ),
        };
    }
    ConcurrentRunSupport::Supported
}

// SAFETY: `Session` owns one `OrtSession` handle plus immutable Rust metadata,
// and the only interior mutability is `run_affinity`, whose atomics are
// synchronized. Moving a session to another thread is therefore sound
// unconditionally: ORT sessions have no thread affinity, and `Drop` still
// requires unique ownership and releases the handle exactly once. This would
// stop being sound if future code cached unsynchronized mutable per-run state
// inside `Session`.
unsafe impl Send for Session {}
// SAFETY: Shared `&Session` access permits reading immutable metadata and
// calling ORT `Run`/`RunWithBinding`. ORT documents concurrent `Run` on one
// session as safe *when the providers underneath it are*, which is precisely
// what `Session::supports_concurrent_run` reports; a session that is not
// concurrently runnable refuses the second overlapping run through
// `run_affinity` with a named error rather than corrupting a capture. Sharing a
// `&Session` never hands out an `IoBinding`, `Allocator`, or `Value` — those are
// `!Send + !Sync` and stay with the thread that created them — so `Sync` here
// does not make the non-thread-safe handles shareable.
unsafe impl Sync for Session {}

struct RawSessionOptions {
    ptr: NonNull<nxrt_ort_sys::OrtSessionOptions>,
}

impl RawSessionOptions {
    fn new(
        env: &Environment,
        options: &SessionOptions,
    ) -> std::result::Result<Self, SessionAttemptError> {
        #[cfg(feature = "cuda")]
        if let Some(config) = options.managed_cuda_allocator() {
            if !options.selects_cuda() {
                return Err(OrtError::InvalidArgument(
                    "managed CUDA allocator registration requires a CUDA execution provider".into(),
                )
                .into());
            }
            if options.cuda_device_id() != Some(config.device_id()) {
                return Err(OrtError::InvalidArgument(format!(
                    "managed CUDA allocator is registered for device {}, but these session \
                     options target CUDA device {:?}",
                    config.device_id(),
                    options.cuda_device_id()
                ))
                .into());
            }
            env.ensure_managed_cuda_allocator(config)?;
        }
        let api = crate::error::api()?;
        let create = api
            .CreateSessionOptions
            .ok_or(OrtError::ApiUnavailable("CreateSessionOptions"))?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-parameter and is owned on success.
        crate::error::check_status(unsafe { create(&mut ptr) })?;
        let this = Self {
            ptr: NonNull::new(ptr).ok_or(OrtError::NullPointer)?,
        };

        if let Some(set_opt) = api.SetSessionGraphOptimizationLevel {
            let level = match options.optimization_level {
                0 => nxrt_ort_sys::ORT_DISABLE_ALL,
                1 => nxrt_ort_sys::ORT_ENABLE_BASIC,
                2 => nxrt_ort_sys::ORT_ENABLE_EXTENDED,
                _ => nxrt_ort_sys::ORT_ENABLE_ALL,
            };
            // SAFETY: `this.ptr` is a valid session options handle.
            crate::error::check_status(unsafe { set_opt(this.ptr.as_ptr(), level) })?;
        }
        let effective_intra_op = effective_intra_op_threads(options);
        if effective_intra_op > 0
            && let Some(set_threads) = api.SetIntraOpNumThreads
        {
            // SAFETY: `this.ptr` is a valid session options handle.
            crate::error::check_status(unsafe {
                set_threads(this.ptr.as_ptr(), effective_intra_op)
            })?;
        }
        if options.inter_op_num_threads > 0
            && let Some(set_threads) = api.SetInterOpNumThreads
        {
            // SAFETY: `this.ptr` is a valid session options handle.
            crate::error::check_status(unsafe {
                set_threads(this.ptr.as_ptr(), options.inter_op_num_threads)
            })?;
        }

        for (key, value) in &options.session_config_entries {
            add_session_config_entry(this.ptr.as_ptr(), key, value)?;
        }
        if implicit_cpu_ep_fallback_disabled(options) {
            add_session_config_entry(this.ptr.as_ptr(), "session.disable_cpu_ep_fallback", "1")?;
        }

        append_execution_providers(env, this.ptr.as_ptr(), options)
            .map_err(SessionAttemptError::ProviderAppend)?;
        apply_webgpu_provider_options(this.ptr.as_ptr(), options)?;

        Ok(this)
    }

    fn as_ptr(&self) -> *const nxrt_ort_sys::OrtSessionOptions {
        self.ptr.as_ptr()
    }
}

impl Drop for RawSessionOptions {
    fn drop(&mut self) {
        if let Ok(api) = crate::error::api()
            && let Some(release) = api.ReleaseSessionOptions
        {
            // SAFETY: `ptr` is owned by this wrapper and released exactly once here.
            unsafe { release(self.ptr.as_ptr()) };
        }
    }
}

enum IoKind {
    Input,
    Output,
}

fn query_io(session: *const nxrt_ort_sys::OrtSession, kind: IoKind) -> Result<Vec<TensorInfo>> {
    let api = crate::error::api()?;
    let mut count = 0usize;
    // SAFETY: `session` is a valid ORT session; `count` is an out-parameter.
    match kind {
        IoKind::Input => {
            let f = api
                .SessionGetInputCount
                .ok_or(OrtError::ApiUnavailable("SessionGetInputCount"))?;
            crate::error::check_status(unsafe { f(session, &mut count) })?;
        }
        IoKind::Output => {
            let f = api
                .SessionGetOutputCount
                .ok_or(OrtError::ApiUnavailable("SessionGetOutputCount"))?;
            crate::error::check_status(unsafe { f(session, &mut count) })?;
        }
    }

    (0..count)
        .map(|index| query_one_io(session, &kind, index))
        .collect()
}

fn query_one_io(
    session: *const nxrt_ort_sys::OrtSession,
    kind: &IoKind,
    index: usize,
) -> Result<TensorInfo> {
    let api = crate::error::api()?;
    let allocator = Allocator::default_cpu()?;
    let mut name_ptr = std::ptr::null_mut();
    match kind {
        IoKind::Input => {
            let f = api
                .SessionGetInputName
                .ok_or(OrtError::ApiUnavailable("SessionGetInputName"))?;
            // SAFETY: `session` and allocator are valid; `name_ptr` is an out-param.
            crate::error::check_status(unsafe {
                f(session, index, allocator.as_ptr(), &mut name_ptr)
            })?;
        }
        IoKind::Output => {
            let f = api
                .SessionGetOutputName
                .ok_or(OrtError::ApiUnavailable("SessionGetOutputName"))?;
            // SAFETY: `session` and allocator are valid; `name_ptr` is an out-param.
            crate::error::check_status(unsafe {
                f(session, index, allocator.as_ptr(), &mut name_ptr)
            })?;
        }
    }
    if name_ptr.is_null() {
        return Err(OrtError::NullPointer);
    }
    // SAFETY: ORT returned a valid NUL-terminated name allocated by allocator.
    let name = unsafe { CStr::from_ptr(name_ptr) }
        .to_string_lossy()
        .into_owned();
    let free = api
        .AllocatorFree
        .ok_or(OrtError::ApiUnavailable("AllocatorFree"))?;
    // SAFETY: `name_ptr` was allocated by `allocator` and is freed once.
    crate::error::check_status(unsafe { free(allocator.as_ptr(), name_ptr.cast()) })?;

    let mut type_info = std::ptr::null_mut();
    match kind {
        IoKind::Input => {
            let f = api
                .SessionGetInputTypeInfo
                .ok_or(OrtError::ApiUnavailable("SessionGetInputTypeInfo"))?;
            // SAFETY: `type_info` is an out-parameter.
            crate::error::check_status(unsafe { f(session, index, &mut type_info) })?;
        }
        IoKind::Output => {
            let f = api
                .SessionGetOutputTypeInfo
                .ok_or(OrtError::ApiUnavailable("SessionGetOutputTypeInfo"))?;
            // SAFETY: `type_info` is an out-parameter.
            crate::error::check_status(unsafe { f(session, index, &mut type_info) })?;
        }
    }
    let (dtype, shape) = tensor_info_from_type_info(type_info)?;
    if let Some(release) = api.ReleaseTypeInfo {
        // SAFETY: `type_info` was allocated by ORT and is released once.
        unsafe { release(type_info) };
    }

    Ok(TensorInfo { name, dtype, shape })
}

fn tensor_info_from_type_info(
    type_info: *mut nxrt_ort_sys::OrtTypeInfo,
) -> Result<(DataType, Vec<i64>)> {
    if type_info.is_null() {
        return Err(OrtError::NullPointer);
    }
    let api = crate::error::api()?;
    let cast = api
        .CastTypeInfoToTensorInfo
        .ok_or(OrtError::ApiUnavailable("CastTypeInfoToTensorInfo"))?;
    let get_type = api
        .GetTensorElementType
        .ok_or(OrtError::ApiUnavailable("GetTensorElementType"))?;
    let get_dim_count = api
        .GetDimensionsCount
        .ok_or(OrtError::ApiUnavailable("GetDimensionsCount"))?;
    let get_dims = api
        .GetDimensions
        .ok_or(OrtError::ApiUnavailable("GetDimensions"))?;

    let mut tensor_info = std::ptr::null();
    // SAFETY: `type_info` is valid and `tensor_info` is an out-parameter.
    crate::error::check_status(unsafe { cast(type_info, &mut tensor_info) })?;
    if tensor_info.is_null() {
        return Err(OrtError::InvalidArgument(
            "model input/output is not a tensor".into(),
        ));
    }

    let mut dtype = nxrt_ort_sys::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    // SAFETY: `tensor_info` is borrowed from `type_info` and valid here.
    crate::error::check_status(unsafe { get_type(tensor_info, &mut dtype) })?;
    let dtype = DataType::from_onnx(dtype as i32).filter(|&d| nxrt_model_io::dtype::require_workflow_dtype(d).is_ok()).ok_or_else(||OrtError::InvalidArgument(format!("unsupported workflow port dtype {dtype}; use an explicitly supported fixed-width tensor port")))?;

    let mut dim_count = 0usize;
    // SAFETY: `tensor_info` is valid and `dim_count` is an out-parameter.
    crate::error::check_status(unsafe { get_dim_count(tensor_info, &mut dim_count) })?;
    let mut shape = vec![0i64; dim_count];
    // SAFETY: `shape` has `dim_count` slots for ORT to fill.
    crate::error::check_status(unsafe { get_dims(tensor_info, shape.as_mut_ptr(), dim_count) })?;

    Ok((dtype, shape))
}

#[cfg(test)]
mod tests;
