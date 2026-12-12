use super::*;
use crate::abi::{PluginSessionOptions, native_arena::NativeArenaFactory};
use crate::{CapacityRange, resources::ExecutionResources};
use onnx_genai_ort_sys::{OrtKernelContext, OrtNodeComputeInfo};
use std::path::Path;

#[repr(C)]
struct ReadRequest {
    query: *const u8,
    query_bytes: usize,
    mask: *const u8,
    mask_bytes: usize,
    output: *mut u8,
    output_bytes: usize,
    lose_join: bool,
}

type Seal = unsafe extern "C" fn(*mut c_void, *const OrtNodeComputeInfo) -> i32;
type Read = unsafe extern "C" fn(
    *mut c_void,
    *const OrtNodeComputeInfo,
    *mut OrtKernelContext,
    *const ReadRequest,
) -> i32;
type Compare = unsafe extern "C" fn(*const c_void, i32, i32, *const u8, *const u8, usize) -> i32;

/// A diagnostic Device image and Step scope pinned independently of Host dispatch.
pub struct DiagnosticResidentImage {
    library: PluginLibrary,
    host: Arc<dyn ExecutionProvider>,
    resources: Arc<ExecutionResources>,
    seal: Seal,
    read: Read,
    compare: Compare,
}

impl DiagnosticResidentImage {
    /// # Safety
    /// `path` must name a trusted, separate test-probe image that has not
    /// selected its memory role. Its callbacks must honor the probe ABI.
    pub unsafe fn open(path: &Path, host: Arc<dyn ExecutionProvider>) -> Result<Self> {
        let config = PluginSessionOptions::new([("ep.mlx.enable_compile".into(), "0".into())])?;
        let library = unsafe { PluginLibrary::open(path)?.with_device_execution() }
            .with_session_config(config);
        let image = library.image.library();
        let load_error = |err| {
            kernel_error(format!(
                "resident diagnostic image {} lacks its scoped Device probe ABI: {err}; build the independent completion probe",
                path.display()
            ))
        };
        let select = unsafe {
            *image
                .get::<extern "C" fn() -> bool>(b"nxrt_mlx_probe_select_device_tensors_v1\0")
                .map_err(load_error)?
        };
        let seal = unsafe {
            *image
                .get::<Seal>(b"nxrt_mlx_probe_seal_owned_prefix_v1\0")
                .map_err(load_error)?
        };
        let read = unsafe {
            *image
                .get::<Read>(b"nxrt_mlx_probe_read_owned_prefix_v1\0")
                .map_err(load_error)?
        };
        let compare = unsafe {
            *image
                .get::<Compare>(b"nxrt_mlx_probe_compare_joined_prefix_row_v2\0")
                .map_err(load_error)?
        };
        if !select() {
            return Err(kernel_error(format!(
                "resident image {} has already selected its tensor mode; use a separate uninitialized Device probe, never the pinned Host oracle",
                path.display()
            )));
        }
        let domain = host.resource_domain().cloned().ok_or_else(|| {
            kernel_error("the pinned Host Session has no resource domain; configure actual model funding before opening resident pairs")
        })?;
        let arena = NativeArenaFactory::load(path)?;
        let scope = arena.prepare_scope(
            &domain.funding(DeviceKey::HOST)?,
            ResourceClass::StepWorkspace,
            CapacityRange::exact(1024 * 1024),
        )?;
        let resources = Arc::new(ExecutionResources::new(domain, vec![scope])?);
        Ok(Self {
            library,
            host,
            resources,
            seal,
            read,
            compare,
        })
    }

    pub fn compile(
        &self,
        append: &Graph,
        binding_reader: &Graph,
        direct_reader: &Graph,
    ) -> Result<DiagnosticResidentPair<'_>> {
        let pair = PluginResidentKv::compile(
            append,
            &[binding_reader],
            1,
            &self.library,
            Arc::clone(&self.host),
        )?
        .ok_or_else(|| kernel_error("the exact paired append or funded v2 binding reader was declined before submission"))?;
        let (_, kernel) = PluginExecutionPlan::compile_resident_body(
            direct_reader,
            &self.library,
            Arc::clone(&self.host),
        )?
        .ok_or_else(|| {
            kernel_error("the Device image did not claim the complete runtime-bounded reader")
        })?;
        if !fp16_fixture_same_device(&pair.readers[0].shared, &kernel.shared)
            || unsafe { (self.seal)(pair.pair, kernel.shared.info) } != 1
        {
            return Err(kernel_error(
                "the runtime-bounded reader did not seal this fresh pair; preserve the audited reader geometry and provider identity",
            ));
        }
        let output = direct_reader
            .outputs
            .as_slice()
            .first()
            .copied()
            .ok_or_else(|| {
                kernel_error("the sealed diagnostic reader must declare its exact FP32 output")
            })?;
        let output_shape = direct_reader
            .value(output)
            .tensor_shape()
            .and_then(|dims| as_static_shape(dims))
            .ok_or_else(|| {
                kernel_error("the sealed diagnostic reader's FP32 output shape is not static")
            })?;
        let query_bytes = checked_expected_bytes(DataType::Float32, &output_shape)
            .ok_or_else(|| kernel_error("the sealed diagnostic reader's FP32 extent overflows"))?;
        let scale = direct_reader
            .nodes
            .values()
            .find_map(|node| {
                if node.is_default_domain() && node.op_type == "Attention" {
                    if let Some(onnx_runtime_ir::Attribute::Float(scale)) =
                        node.attributes.get("scale")
                    {
                        return Some(*scale);
                    }
                }
                None
            })
            .ok_or_else(|| {
                kernel_error("the scoped diagnostic Attention must author its audited scale")
            })?;
        let query_limit = (f64::from(f32::MAX) / 2.0)
            / (f64::from(pair.physical[2]) * 65_504.0 * f64::from(scale.max(1.0)));
        Ok(DiagnosticResidentPair {
            image: self,
            pair,
            kernel,
            query_bytes,
            query_limit,
            joined: false,
        })
    }
}

/// Test-only owner that uses the scoped callback, not v2 reader tokens.
pub struct DiagnosticResidentPair<'a> {
    image: &'a DiagnosticResidentImage,
    pair: PluginResidentKv,
    kernel: PluginCompiledKernel,
    query_bytes: usize,
    query_limit: f64,
    joined: bool,
}

impl DiagnosticResidentPair<'_> {
    pub fn step(
        &mut self,
        position: (ValueId, &[i64]),
        sources: [(ValueId, &[u8]); 2],
        mask: &[u8],
        query: &[u8],
    ) -> Result<Vec<u8>> {
        let committed = self.pair.committed_rows()?;
        if committed >= 2 || (committed > 0 && !self.joined) {
            return Err(kernel_error(
                "the diagnostic pair covers only two joined steps from a fresh cache; do not replay or extend the schedule",
            ));
        }
        ResidentVisibility::FullCapacityBool(mask)
            .prefix(committed as usize + 1, self.pair.physical[1] as usize)?;
        if query.len() != self.query_bytes
            || query.chunks_exact(4).any(|bytes| {
                let lane = f32::from_ne_bytes(bytes.try_into().expect("one FP32 query lane"));
                !lane.is_finite() || f64::from(lane.abs()) > self.query_limit
            })
        {
            return Err(kernel_error(
                "resident query has wrong FP32 extent or exceeds the finite FP16 dot/scale bound; no append was submitted",
            ));
        }
        if !self.pair.append(position, sources)? {
            return Err(kernel_error(
                "resident producer or paired commit declined before writing; do not publish the diagnostic schedule",
            ));
        }
        let mut output = vec![0; self.query_bytes];
        let request = ReadRequest {
            query: query.as_ptr(),
            query_bytes: query.len(),
            mask: mask.as_ptr(),
            mask_bytes: mask.len(),
            output: output.as_mut_ptr(),
            output_bytes: output.len(),
            lose_join: false,
        };
        let mut context = super::super::HostKernelContext::resource_only(
            &self.image.resources,
            &self.kernel.shared.runtime.lib,
        );
        let status = unsafe {
            (self.image.read)(
                self.pair.pair,
                self.kernel.shared.info,
                (&raw mut context).cast(),
                &request,
            )
        };
        match status {
            1 => {
                self.joined = true;
                Ok(output)
            }
            0 => {
                self.pair.committed = None;
                Err(kernel_error(
                    "the preflighted resident read declined after its paired append; discard the diagnostic schedule",
                ))
            }
            status => {
                self.pair.uncertain = true;
                self.pair.committed = None;
                let _ = ManuallyDrop::new((Arc::clone(&self.image.resources), self.kernel.clone()));
                Err(kernel_error(format!(
                    "resident read status {status} cannot prove completion; its pair and Step grant are quarantined"
                )))
            }
        }
    }

    pub fn compare_joined_row(
        &self,
        end: i32,
        row: i32,
        key: &[u8],
        value: &[u8],
    ) -> Result<[bool; 2]> {
        let [heads, _, width] = self.pair.physical;
        let bytes = heads as usize * width as usize * 2;
        if !self.joined
            || self.pair.committed_rows()? != end
            || !(0..end).contains(&row)
            || key.len() != bytes
            || value.len() != bytes
        {
            return Err(kernel_error(
                "compare only one row inside this pair's exact joined prefix with matching packed FP16 reference bytes",
            ));
        }
        let result = unsafe {
            (self.image.compare)(
                self.pair.pair,
                end,
                row,
                key.as_ptr(),
                value.as_ptr(),
                bytes,
            )
        };
        match result {
            0..=3 => Ok([result & 1 == 0, result & 2 == 0]),
            status => Err(kernel_error(format!(
                "resident joined-row comparison status {status} refused row {row} at prefix {end}; verify the live pair and release all reader leases"
            ))),
        }
    }
}
