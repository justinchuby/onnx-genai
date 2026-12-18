use std::{
    ffi::c_void,
    sync::{Arc, OnceLock},
};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::packed_routed::{
    AffineGrouped, fail, group_layout, packed_group_layout, validate,
};
use nxrt_ep_api::{
    CaptureSupport, EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView,
    WorkspacePreparation,
};
use nxrt_ir::{DataType, Node, dequantize_packed::Metadata, packed_routed::Op};

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, cuptr};

const SOURCE: &str = concat!(
    include_str!("packed_kernel_prelude.cuh"),
    include_str!("affine_grouped_dot.cuh"),
    include_str!("grouped_matmul.cu")
);
const PACKED_ENTRY_I32: &str = "packed_grouped_i32";
const PACKED_ENTRY_I64: &str = "packed_grouped_i64";
const PACKED_SOURCE: &str = r#"
template<typename I>
__device__ void packed_grouped(
    const B* x, const B* packed, const B* indices, B* y, unsigned* status,
    U routes, U lanes, U groups, U selections, U k, U n,
    int width, int bytes, int kind)
{
    const U blocks = k / (U)width;
    GRID(i, n == 0 ? routes : lanes) {
        const U route = n == 0 ? i : i / n;
        const I group = read<I>(indices, route);
        if (group < 0 || (U)group >= groups) {
            atomicOr(status, 1u);
            continue;
        }
        if (n == 0) continue;
        const U token = route / selections;
        const U column = i % n;
        const U row = (U)group * n + column;
        float sum = 0.0f;
        for (U j = 0; j < k; ++j) {
            const U block = j / (U)width;
            const B* data = packed + (row * blocks + block) * (U)bytes;
            sum += read<float>(x, token * k + j)
                 * decode_onnx_gguf(data, kind, (int)(j % (U)width));
        }
        write<float>(y, i, sum);
    }
}

#define PACKED_GROUP_ENTRY(I, NAME) \
extern "C" __global__ void NAME( \
    const B* x, const B* packed, const B* indices, B* y, unsigned* status, \
    U routes, U lanes, U groups, U selections, U k, U n, \
    int width, int bytes, int kind) \
{ \
    packed_grouped<I>(x, packed, indices, y, status, routes, lanes, groups, \
                      selections, k, n, width, bytes, kind); \
}
PACKED_GROUP_ENTRY(int, packed_grouped_i32)
PACKED_GROUP_ENTRY(long long, packed_grouped_i64)
"#;

fn packed_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let mut source = super::dequantize_packed::decoder_source().to_owned();
        source.push_str(include_str!("packed_kernel_prelude.cuh"));
        source.push_str(PACKED_SOURCE);
        source
    })
}

pub(super) struct Factory(pub Arc<CudaRuntime>);

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Native {
            op: Op::from_node(node).map_err(EpError::KernelFailed)?,
            runtime: Arc::clone(&self.0),
        }))
    }
}

struct Native {
    op: Op,
    runtime: Arc<CudaRuntime>,
}

pub(super) struct AffineFactory(pub Arc<CudaRuntime>);

impl KernelFactory for AffineFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Affine {
            config: AffineGrouped::from_node(node)?,
            runtime: self.0.clone(),
        }))
    }
}

struct Affine {
    config: AffineGrouped,
    runtime: Arc<CudaRuntime>,
}

impl Kernel for Affine {
    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "grouped projection reads the scale and route validation status on the host",
        )
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Ready(
            super::packed_validation::requirement(super::packed_validation::routing_needed(
                inputs.get(2).map(|input| input.shape),
                Some(inputs.get(3).map_or(&[][..], |input| input.shape)),
            )),
        ))
    }

    fn execute(&self, x: &[TensorView], y: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            x,
            y,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        x: &[TensorView],
        y: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        let l = self.config.layout(x, y)?;
        let op = Op::GroupedMatMul { transposed: true };
        if x.iter().any(|t| !t.is_contiguous()) || !y[0].is_contiguous() {
            return Err(fail(
                op,
                "quantized CUDA projection requires contiguous tensors",
            ));
        }
        // layout() checked the decoded bank element count and its scale shape.
        let scale_count = x[3].numel();
        if !super::packed_validation::routing_needed(Some(x[2].shape), Some(x[3].shape)) {
            return Ok(());
        }
        let status = super::packed_validation::status(workspace, "AffineQuantizedGroupedMatMul")?;
        // SAFETY: the checked caller-owned status region covers four bytes.
        unsafe { self.runtime.htod(&[0; 4], status)? };
        let ptr = |t: &TensorView| cuptr(t.data_ptr::<u8>() as *const c_void);
        let (a, w, idx, scale, zero_points) = (
            ptr(&x[0]),
            ptr(&x[1]),
            ptr(&x[2]),
            ptr(&x[3]),
            x.get(4).map_or(0, ptr),
        );
        let dst = cuptr(y[0].data_ptr_mut::<u8>() as *const c_void);
        let (routes, lanes, groups, selections, k, n, block) = (
            l.routes as u64,
            l.lanes as u64,
            l.groups as u64,
            l.selections as u64,
            l.k as u64,
            l.n as u64,
            self.config.block as u64,
        );
        let zero = i32::from(self.config.zero);
        let entry = if x[2].dtype == DataType::Int32 {
            "affine_grouped_i32"
        } else {
            "affine_grouped_i64"
        };
        let func = self
            .runtime
            .nvrtc_function("grouped_matmul", SOURCE, entry)?;
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&a)
            .arg(&w)
            .arg(&idx)
            .arg(&scale)
            .arg(&zero_points)
            .arg(&dst)
            .arg(&status)
            .arg(&routes)
            .arg(&lanes)
            .arg(&groups)
            .arg(&selections)
            .arg(&k)
            .arg(&n)
            .arg(&block)
            .arg(&zero);
        // SAFETY: validated extents and ABI, with live allocations through synchronization.
        unsafe { launch.launch(launch_config(l.lanes.max(l.routes).max(scale_count))) }
            .map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        let mut bytes = [0; 4];
        // SAFETY: the live flag covers exactly four bytes.
        unsafe { self.runtime.dtoh(&mut bytes, status)? };
        let status = u32::from_ne_bytes(bytes);
        if status & 2 != 0 {
            return Err(fail(
                op,
                "DequantizeLinear scales must be positive and finite",
            ));
        }
        if status & 1 != 0 {
            return Err(fail(
                op,
                format!(
                    "group_indices contains a value outside [0, {}); provide valid expert IDs",
                    l.groups
                ),
            ));
        }
        Ok(())
    }
}

pub(super) struct PackedFactory(pub Arc<CudaRuntime>);

impl KernelFactory for PackedFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        super::packed_arithmetic::validate(node)?;
        if nxrt_ir::quantized_grouped::skips_negative_one(node) {
            return Err(EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul: negative-one skipped routes are not implemented on CUDA; lower through the opset-29 model-local function".into(),
            ));
        }
        let metadata = Metadata::from_node(node).map_err(|detail| {
            EpError::KernelFailed(format!("cuda_ep PackedGroupedMatMul: {detail}"))
        })?;
        if metadata.dtype() != DataType::Float32 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep PackedGroupedMatMul: FLOAT output_dtype required (got {:?}); lower through the opset-29 model-local function",
                metadata.dtype()
            )));
        }
        Ok(Box::new(Packed {
            q8: packed_q8_format(node, &metadata)?,
            metadata,
            runtime: self.0.clone(),
            warmed_signature: std::sync::Mutex::new(None),
        }))
    }
}

/// The integer activation format a packed grouped node declares, if any.
fn packed_q8_format(
    node: &Node,
    metadata: &Metadata,
) -> Result<Option<super::q8_projection::Q8Format>> {
    use nxrt_ir::packed_arithmetic::ActivationArithmetic;
    let arithmetic = ActivationArithmetic::from_node(node).map_err(EpError::KernelFailed)?;
    if arithmetic == ActivationArithmetic::Float32 {
        return Ok(None);
    }
    let name = metadata.format().name();
    super::block_quantized_matmul::BlockFormat::parse_projection(name)
        .ok()
        .and_then(|format| super::q8_projection::Q8Format::new(arithmetic, format))
        .map(Some)
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep PackedGroupedMatMul: activation_arithmetic='{}' is not implemented for format {name}; select 'float32'",
                arithmetic.name()
            ))
        })
}

/// Integer-arithmetic workspace: the route status word, then the quantized
/// activation planes, then (for expert-grouped tiles) the bucketing tables,
/// each region 256-byte aligned.
const Q8_ROUTE_STATUS_BYTES: usize = 256;
/// Decode-sized activation planes stay resident like other captured scratch.
const Q8_PERSISTENT_MAX_ROWS: usize = 64;

/// One plan for both workspace preparation and execution, so they cannot
/// disagree about which regions exist.
struct Q8RoutedWorkspace {
    layout: super::q8_projection::Q8Layout,
    grouping: Option<super::q8_projection::Q8Grouping>,
    /// Byte offset of the activation planes.
    planes: usize,
    /// Byte offset of the grouping tables.
    tables: usize,
    total: usize,
}

impl Q8RoutedWorkspace {
    fn new(
        format: super::q8_projection::Q8Format,
        rows: usize,
        k: usize,
        routes: usize,
        groups: usize,
        tensor_cores: bool,
    ) -> Result<Self> {
        let layout = super::q8_projection::Q8Layout::new(format, rows, k)?;
        let grouping = super::q8_projection::Q8Grouping::plan(tensor_cores, routes, groups);
        let planes = Q8_ROUTE_STATUS_BYTES;
        let tables = planes.checked_add(layout.total);
        let total = tables
            .and_then(|tables| tables.checked_add(grouping.map_or(0, |grouping| grouping.total)));
        let (Some(tables), Some(total)) = (tables, total) else {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep PackedGroupedMatMul integer activation workspace for {rows} rows, K={k}, {routes} routes overflows usize; reduce the batch"
            )));
        };
        Ok(Self {
            layout,
            grouping,
            planes,
            tables,
            total,
        })
    }

    fn requirement(&self, rows: usize) -> Result<nxrt_ep_api::WorkspaceRequirement> {
        let bytes = u64::try_from(self.total).map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul integer activation workspace overflows u64; reduce the batch".into(),
            )
        })?;
        Ok(nxrt_ep_api::WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(bytes),
            alignment: Q8_ROUTE_STATUS_BYTES,
            lifetime: if rows <= Q8_PERSISTENT_MAX_ROWS {
                nxrt_ep_api::WorkspaceLifetime::SessionPersistent
            } else {
                nxrt_ep_api::WorkspaceLifetime::StepScoped
            },
        })
    }
}

/// Latch code for an out-of-range expert id in a captured or sync-deferred
/// routed projection; eager runs report the same violation synchronously.
pub const PACKED_GROUPED_CAPTURE_ERROR_ROUTE: u32 = 32_768;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PackedSignature {
    activation: Vec<usize>,
    indices: Vec<usize>,
    indices_dtype: DataType,
    output: Vec<usize>,
}

struct Packed {
    metadata: Metadata,
    runtime: Arc<CudaRuntime>,
    /// Exact shape signature of the last eager fast-path launch. Capture is
    /// admitted only for that signature, so a graph never records a launch
    /// whose geometry was not first validated eagerly.
    warmed_signature: std::sync::Mutex<Option<PackedSignature>>,
    /// Set when the node declares integer `activation_arithmetic`.
    q8: Option<super::q8_projection::Q8Format>,
}

impl Packed {
    fn q8_workspace(
        &self,
        format: super::q8_projection::Q8Format,
        rows: usize,
        k: usize,
        routes: usize,
    ) -> Result<Q8RoutedWorkspace> {
        let groups = self.metadata.shape().first().copied().unwrap_or(0);
        let tensor_cores = self.runtime.capabilities().arch_tier().has_tensor_cores();
        Q8RoutedWorkspace::new(format, rows, k, routes, groups, tensor_cores)
    }

    fn execute_q8(
        &self,
        format: super::q8_projection::Q8Format,
        x: &[TensorView],
        y: &mut [TensorMut],
        l: &nxrt_ep_api::packed_routed::GroupLayout,
        workspace: Option<nxrt_ep_api::WorkspaceView>,
        capturing: bool,
    ) -> Result<()> {
        let rows = x[0].shape[0];
        let plan = self.q8_workspace(format, rows, l.k, l.routes)?;
        let layout = plan.layout;
        let needed = plan.total;
        let region = std::alloc::Layout::from_size_align(needed, Q8_ROUTE_STATUS_BYTES)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep PackedGroupedMatMul integer activation workspace of {needed} bytes is not representable: {error}; reduce the batch"
                ))
            })?;
        let [ws] = nxrt_ep_api::WorkspaceLayout::new([region])?
            .bind(workspace)
            .map_err(|cause| {
                EpError::KernelFailed(format!(
                    "cuda_ep PackedGroupedMatMul integer activation_arithmetic needs a {needed}-byte, {Q8_ROUTE_STATUS_BYTES}-byte-aligned caller workspace for {rows} activation rows of K={}: {cause}",
                    l.k
                ))
            })?;
        let latch = self.runtime.capture_error_ptr();
        if capturing && latch == 0 {
            return Err(EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul integer activation_arithmetic capture needs the runtime capture-error latch; run this projection eagerly".into(),
            ));
        }
        let base = cuptr(ws.ptr().as_ptr() as *const c_void);
        let planes = base + plan.planes as u64;
        let arithmetic_status = planes + layout.status as u64;
        let deferred = latch != 0 && (capturing || self.runtime.eager_sync_deferred());
        let (route_status, route_bit, status, status_override) = if deferred {
            (
                latch,
                PACKED_GROUPED_CAPTURE_ERROR_ROUTE,
                latch,
                super::q8_projection::Q8_CAPTURE_ERROR_ARITHMETIC,
            )
        } else {
            // SAFETY: the checked workspace covers both four-byte status words.
            unsafe {
                self.runtime.htod(&[0; 4], base)?;
                self.runtime.htod(&[0; 4], arithmetic_status)?;
            }
            (base, 1, arithmetic_status, 0)
        };
        let signature = PackedSignature {
            activation: x[0].shape.to_vec(),
            indices: x[2].shape.to_vec(),
            indices_dtype: x[2].dtype,
            output: y[0].shape.to_vec(),
        };
        let mut warmed = self
            .warmed_signature
            .lock()
            .expect("cuda_ep PackedGroupedMatMul capture signature poisoned");
        if capturing && warmed.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul: shape changed during CUDA graph capture; warm the exact decode signature before capture".into(),
            ));
        }
        let ptr = |tensor: &TensorView| cuptr(tensor.data_ptr::<u8>() as *const c_void);
        super::q8_projection::launch_routed(
            &self.runtime,
            &super::q8_projection::Q8RoutedProjection {
                format,
                activation: ptr(&x[0]),
                packed: ptr(&x[1]),
                indices: ptr(&x[2]),
                indices_i64: x[2].dtype == DataType::Int64,
                output: cuptr(y[0].data_ptr_mut::<u8>() as *const c_void),
                workspace: planes,
                layout,
                status,
                status_override,
                route_status,
                route_bit,
                rows,
                routes: l.routes,
                groups: l.groups,
                selections: l.selections,
                k: l.k,
                n: l.n,
                grouping: plan
                    .grouping
                    .map(|grouping| (base + plan.tables as u64, grouping)),
            },
        )?;
        if !deferred {
            let mut route = [0; 4];
            let mut arithmetic = [0; 4];
            // SAFETY: both live status words cover exactly four bytes.
            unsafe {
                self.runtime.dtoh(&mut route, route_status)?;
                self.runtime.dtoh(&mut arithmetic, status)?;
            }
            if u32::from_ne_bytes(route) != 0 {
                return Err(fail(
                    Op::GroupedMatMul { transposed: true },
                    format!(
                        "group_indices contains a value outside [0, {}); provide valid expert IDs",
                        l.groups
                    ),
                ));
            }
            if let Some(message) = super::q8_projection::status_error(
                format,
                rows,
                l.k,
                u32::from_ne_bytes(arithmetic),
            ) {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep PackedGroupedMatMul: {message}"
                )));
            }
        }
        if !capturing {
            *warmed = Some(signature);
        }
        Ok(())
    }

    fn fast_path(
        &self,
        l: &nxrt_ep_api::packed_routed::GroupLayout,
        x: &[TensorView],
        output_address: usize,
    ) -> bool {
        use super::block_quantized_matmul::{ROUTED_ACTIVATION_ALIGN, ROUTED_PACKED_ALIGN};
        let aligned = |address: usize, align: usize| address.is_multiple_of(align);
        let index_align = if x[2].dtype == DataType::Int64 { 8 } else { 4 };
        l.n > 0
            && super::block_quantized_matmul::routed_projection_supported(
                self.metadata.format().name(),
                l.k,
                l.n,
            )
            && aligned(x[0].data_ptr::<u8>() as usize, ROUTED_ACTIVATION_ALIGN)
            && aligned(x[1].data_ptr::<u8>() as usize, ROUTED_PACKED_ALIGN)
            && aligned(x[2].data_ptr::<u8>() as usize, index_align)
            && aligned(output_address, std::mem::align_of::<f32>())
    }

    fn execute_fast(
        &self,
        x: &[TensorView],
        y: &mut [TensorMut],
        l: &nxrt_ep_api::packed_routed::GroupLayout,
        workspace: Option<nxrt_ep_api::WorkspaceView>,
        capturing: bool,
    ) -> Result<()> {
        let signature = PackedSignature {
            activation: x[0].shape.to_vec(),
            indices: x[2].shape.to_vec(),
            indices_dtype: x[2].dtype,
            output: y[0].shape.to_vec(),
        };
        let mut warmed = self
            .warmed_signature
            .lock()
            .expect("cuda_ep PackedGroupedMatMul capture signature poisoned");
        if capturing && warmed.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul: shape changed during CUDA graph capture; warm the exact decode signature before capture".into(),
            ));
        }
        // The lane-owned status word is part of this kernel's declared
        // workspace contract on every path. Eager runs validate expert ids
        // through it synchronously; captured and sync-deferred runs latch the
        // violation into the runtime's capture-error word instead.
        let lane_status = super::packed_validation::status(workspace, "PackedGroupedMatMul")?;
        let latch = self.runtime.capture_error_ptr();
        if capturing && latch == 0 {
            return Err(EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul: CUDA graph capture needs the runtime capture-error latch to validate expert ids; run this projection eagerly on runtimes without one".into(),
            ));
        }
        let deferred = latch != 0 && (capturing || self.runtime.eager_sync_deferred());
        let (status, status_bit) = if deferred {
            (latch, PACKED_GROUPED_CAPTURE_ERROR_ROUTE)
        } else {
            // SAFETY: the checked caller-owned status region covers four bytes.
            unsafe { self.runtime.htod(&[0; 4], lane_status)? };
            (lane_status, 1)
        };
        let ptr = |tensor: &TensorView| cuptr(tensor.data_ptr::<u8>() as *const c_void);
        super::block_quantized_matmul::launch_routed_projection(
            &self.runtime,
            self.metadata.format().name(),
            &super::block_quantized_matmul::RoutedProjection {
                activation: ptr(&x[0]),
                packed: ptr(&x[1]),
                indices: ptr(&x[2]),
                indices_i64: x[2].dtype == DataType::Int64,
                output: cuptr(y[0].data_ptr_mut::<u8>() as *const c_void),
                status,
                status_bit,
                routes: l.routes,
                groups: l.groups,
                selections: l.selections,
                k: l.k,
                n: l.n,
            },
        )?;
        if !deferred {
            let mut bytes = [0; 4];
            // SAFETY: the live flag covers exactly four bytes.
            unsafe { self.runtime.dtoh(&mut bytes, status)? };
            if u32::from_ne_bytes(bytes) != 0 {
                return Err(fail(
                    Op::GroupedMatMul { transposed: true },
                    format!(
                        "group_indices contains a value outside [0, {}); provide valid expert IDs",
                        l.groups
                    ),
                ));
            }
        }
        if !capturing {
            *warmed = Some(signature);
        }
        Ok(())
    }
}

impl Kernel for Packed {
    fn capture_support(&self) -> CaptureSupport {
        if self.runtime.capture_error_ptr() != 0
            && self
                .warmed_signature
                .lock()
                .expect("cuda_ep PackedGroupedMatMul capture signature poisoned")
                .is_some()
        {
            CaptureSupport::Supported
        } else {
            CaptureSupport::unsupported(
                "packed grouped projection captures only a warmed fast-path signature; other formats read route validation status on the host",
            )
        }
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let routing =
            super::packed_validation::routing_needed(inputs.get(2).map(|input| input.shape), None);
        // A zero-width bank only validates expert ids (see `execute_in_context`).
        let projects = self.metadata.shape().get(1).is_some_and(|&n| n > 0);
        if let Some(format) = self.q8
            && routing
            && projects
            && let Some([rows, k]) = inputs.first().map(|input| input.shape)
        {
            // The checked geometry execution uses; never multiply raw shapes.
            let l = nxrt_ep_api::packed_routed::packed_group_metadata_layout(
                &self.metadata,
                inputs,
                outputs,
            )?;
            return Ok(WorkspacePreparation::Ready(
                self.q8_workspace(format, *rows, *k, l.routes)?
                    .requirement(*rows)?,
            ));
        }
        Ok(WorkspacePreparation::Ready(
            super::packed_validation::requirement(routing),
        ))
    }

    fn execute(&self, x: &[TensorView], y: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            x,
            y,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        x: &[TensorView],
        y: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        let l = packed_group_layout(&self.metadata, x, y)?;
        if self.metadata.dtype() != DataType::Float32
            || x[0].dtype != DataType::Float32
            || y[0].dtype != DataType::Float32
        {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep PackedGroupedMatMul: requires FLOAT activation, decoded weights, and output; got activation {:?}, weights {:?}, output {:?}",
                x[0].dtype,
                self.metadata.dtype(),
                y[0].dtype
            )));
        }
        if x.iter().any(|tensor| !tensor.is_contiguous()) || !y[0].is_contiguous() {
            return Err(EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul: inputs and output must use contiguous storage".into(),
            ));
        }
        if !super::packed_validation::routing_needed(Some(x[2].shape), None) {
            return Ok(());
        }
        let capturing = self.runtime.is_capturing()?;
        // A zero-width projection has nothing to quantize; the generic path
        // still validates every expert id.
        if let Some(format) = self.q8.filter(|_| l.n > 0) {
            return self.execute_q8(format, x, y, &l, workspace, capturing);
        }
        let output_address = y[0].data_ptr_mut::<u8>() as usize;
        if self.fast_path(&l, x, output_address) {
            return self.execute_fast(x, y, &l, workspace, capturing);
        }
        if capturing {
            return Err(EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul: this format or shape has no capture-safe routed kernel; run it eagerly".into(),
            ));
        }
        let status = super::packed_validation::status(workspace, "PackedGroupedMatMul")?;
        // SAFETY: the checked caller-owned status region covers four bytes.
        unsafe { self.runtime.htod(&[0; 4], status)? };
        let ptr = |tensor: &TensorView| cuptr(tensor.data_ptr::<u8>() as *const c_void);
        let activation = ptr(&x[0]);
        let packed = ptr(&x[1]);
        let indices = ptr(&x[2]);
        let output = cuptr(y[0].data_ptr_mut::<u8>() as *const c_void);
        let (routes, lanes, groups, selections, k, n) = (
            l.routes as u64,
            l.lanes as u64,
            l.groups as u64,
            l.selections as u64,
            l.k as u64,
            l.n as u64,
        );
        let (width, bytes) = self.metadata.format().block();
        let width = i32::try_from(width).map_err(|_| {
            EpError::KernelFailed("cuda_ep PackedGroupedMatMul: block width exceeds i32".into())
        })?;
        let bytes = i32::try_from(bytes).map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep PackedGroupedMatMul: block byte count exceeds i32".into(),
            )
        })?;
        let kind = super::dequantize_packed::decoder_kind(self.metadata.format());
        let entry = if x[2].dtype == DataType::Int32 {
            PACKED_ENTRY_I32
        } else {
            PACKED_ENTRY_I64
        };
        let function = self
            .runtime
            .nvrtc_function("packed_grouped", packed_source(), entry)?;
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&function);
        launch
            .arg(&activation)
            .arg(&packed)
            .arg(&indices)
            .arg(&output)
            .arg(&status)
            .arg(&routes)
            .arg(&lanes)
            .arg(&groups)
            .arg(&selections)
            .arg(&k)
            .arg(&n)
            .arg(&width)
            .arg(&bytes)
            .arg(&kind);
        // SAFETY: validated contiguous tensors cover all indexed lanes and ABI matches.
        unsafe { launch.launch(launch_config(l.lanes.max(l.routes))) }
            .map_err(|error| driver_err(&format!("launch {entry}"), error))?;
        let mut bytes = [0; 4];
        // SAFETY: the live flag covers exactly four bytes.
        unsafe { self.runtime.dtoh(&mut bytes, status)? };
        if u32::from_ne_bytes(bytes) != 0 {
            return Err(fail(
                Op::GroupedMatMul { transposed: true },
                format!(
                    "group_indices contains a value outside [0, {}); provide valid expert IDs",
                    l.groups
                ),
            ));
        }
        Ok(())
    }
}

fn launch_config(lanes: usize) -> LaunchConfig {
    const BLOCK: u32 = 256;
    LaunchConfig {
        grid_dim: (lanes.div_ceil(BLOCK as usize).clamp(1, 65_535) as u32, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Kernel for Native {
    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "opset 29 packing and routing currently reads validation status from the GPU; use eager execution",
        )
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Ready(
            super::packed_validation::requirement(super::packed_validation::routing_needed(
                inputs.get(2).map(|input| input.shape),
                None,
            )),
        ))
    }

    fn execute(&self, x: &[TensorView], y: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            x,
            y,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        x: &[TensorView],
        y: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        let op = self.op;
        validate(op, x, y)?;
        if x.iter()
            .any(|t| t.dtype != DataType::Undefined && !t.is_contiguous())
            || !y[0].is_contiguous()
        {
            return Err(fail(
                op,
                "CUDA requires contiguous operands; materialize strided tensors first",
            ));
        }
        let ptr = |t: &TensorView| cuptr(t.data_ptr::<u8>() as *const c_void);
        let input = ptr(&x[0]);
        let output = cuptr(y[0].data_ptr_mut::<u8>() as *const c_void);
        let stream = self.runtime.stream();
        let l = group_layout(op, x, &y[0])?;
        if !super::packed_validation::routing_needed(Some(x[2].shape), None) {
            return Ok(());
        }
        // Keep tensor data on the device; only the four-byte validation result
        // is read back. This kernel is eager-only until it uses the capture latch.
        let status = super::packed_validation::status(workspace, op.name())?;
        // SAFETY: the checked caller-owned status region covers four bytes.
        unsafe { self.runtime.htod(&[0; 4], status)? };

        let ty = match x[0].dtype {
            DataType::Float32 => "f32",
            DataType::Float64 => "f64",
            DataType::Float16 | DataType::BFloat16 => {
                self.runtime.require_nvrtc_half_headers(op.name())?;
                if x[0].dtype == DataType::Float16 {
                    "f16"
                } else {
                    "bf16"
                }
            }
            _ => unreachable!("validated floating input"),
        };
        let index_ty = if x[2].dtype == DataType::Int32 {
            "i32"
        } else {
            "i64"
        };
        let entry = format!("grouped_{ty}_{index_ty}");
        let func = self
            .runtime
            .nvrtc_function("grouped_matmul", SOURCE, &entry)?;
        let (weights, indices) = (ptr(&x[1]), ptr(&x[2]));
        let bias = if l.bias { ptr(&x[3]) } else { 0 };
        let (routes, lanes, groups, selections, k, n) = (
            l.routes as u64,
            l.lanes as u64,
            l.groups as u64,
            l.selections as u64,
            l.k as u64,
            l.n as u64,
        );
        let trans_b = i32::from(l.transposed);
        let mut launch = stream.launch_builder(&func);
        launch
            .arg(&input)
            .arg(&weights)
            .arg(&indices)
            .arg(&bias)
            .arg(&output)
            .arg(&status)
            .arg(&routes)
            .arg(&lanes)
            .arg(&groups)
            .arg(&selections)
            .arg(&k)
            .arg(&n)
            .arg(&trans_b);
        // SAFETY: tensor types and extents were validated, and arguments match GROUP_ENTRY.
        unsafe { launch.launch(launch_config(l.lanes.max(l.routes))) }
            .map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        let mut bytes = [0; 4];
        // SAFETY: the live flag covers four bytes; dtoh drains the compute stream.
        unsafe { self.runtime.dtoh(&mut bytes, status)? };
        let bits = u32::from_ne_bytes(bytes);
        if bits == 0 {
            return Ok(());
        }
        Err(fail(
            op,
            format!(
                "group_indices contains a value outside [0, {}); provide valid expert IDs",
                l.groups
            ),
        ))
    }
}
