//! `QLinearMatMul`: integer matrix multiplication with linear quantization.

mod quant_sources;
mod workspace;
#[cfg(test)]
mod workspace_tests;

use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView, WorkspaceLayout,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::{DataType, Dim, Node, Shape, broadcast_shapes};
#[cfg(not(miri))]
use rayon::prelude::*;

use onnx_runtime_ir::qlinear_matmul::{ScaleSupport, ScaleType};

use super::{check_arity, qgemm_native, write_dense_bytes};
#[cfg(test)]
use crate::kernels::testutil::PreparedTestKernel;

use quant_sources::BatchQuantization;
use smallvec::SmallVec;
use std::mem::MaybeUninit;

#[cfg(test)]
thread_local! {
    /// Test-only counters proving which output route a call took. Without them a
    /// test can only check the bytes, which both routes produce identically -- so a
    /// silent regression to always-staging would pass every correctness test.
    ///
    /// Thread-local rather than global: the test harness gives each test its own
    /// thread, so a count read here is this test's own calls and cannot be
    /// perturbed by whatever else is running in parallel.
    static PRODUCT_INITIALIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DIRECT_OUTPUT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static STAGED_OUTPUT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Counts the calls where `operand_bytes` handed back a borrow of the caller's
    /// buffer rather than a private copy. A test that checks the caller's input
    /// survived a call is only meaningful if the call actually borrowed it, so
    /// this stops that test passing vacuously.
    static BORROWED_INPUT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Multiply-accumulate count below which the integer accumulation runs on the
/// calling thread. A rayon fork costs on the order of microseconds; this is the
/// point where the accumulation itself is comfortably past that, so the guard
/// never trades measurable throughput for it.
#[cfg(not(miri))]
const PARALLEL_MIN_WORK: usize = 1 << 16;

pub struct QLinearMatMulKernel {
    scale_support: ScaleSupport,
}

pub struct QLinearMatMulFactory {
    scale_support: ScaleSupport,
}
impl QLinearMatMulFactory {
    pub fn new() -> Self {
        Self {
            scale_support: ScaleSupport::FloatOnly,
        }
    }

    pub(crate) fn with_scale_support(mut self, scale_support: ScaleSupport) -> Self {
        self.scale_support = scale_support;
        self
    }
}
impl Default for QLinearMatMulFactory {
    fn default() -> Self {
        Self::new()
    }
}
impl Default for QLinearMatMulKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelFactory for QLinearMatMulFactory {
    fn unsupported_reason(
        &self,
        _node: &Node,
        _opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        unsupported_reason(self.scale_support, input_dtypes, shapes)
    }

    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mut kernel = QLinearMatMulKernel::new();
        kernel.scale_support = self.scale_support;
        Ok(Box::new(kernel))
    }
}

impl QLinearMatMulKernel {
    fn accumulator_layout(geometry: &Geometry) -> Result<WorkspaceLayout<1>> {
        WorkspaceLayout::new([workspace::accumulator_region(geometry)?])
    }

    fn new() -> Self {
        Self {
            scale_support: ScaleSupport::FloatOnly,
        }
    }
}

/// Return a claim-time denial for metadata the CPU reference kernel cannot run.
fn unsupported_reason(
    scale_support: ScaleSupport,
    input_dtypes: &[DataType],
    input_shapes: &[Shape],
) -> Option<String> {
    if !input_dtypes.is_empty() {
        if input_dtypes.len() != 8 {
            return Some(format!(
                "QLinearMatMul requires 8 inputs, got {}",
                input_dtypes.len()
            ));
        }
        for &(index, name) in &[(0, "A"), (3, "B"), (7, "y_zero_point")] {
            if !is_quantized(input_dtypes[index]) {
                return Some(format!(
                    "QLinearMatMul: {name} must have Int8 or Uint8 dtype, got {:?}",
                    input_dtypes[index]
                ));
            }
        }
        for &(integer, value, name) in &[(0, 2, "a_zero_point"), (3, 5, "b_zero_point")] {
            if input_dtypes[value] != input_dtypes[integer] {
                return Some(format!(
                    "QLinearMatMul: {name} dtype {:?} must match input dtype {:?}",
                    input_dtypes[value], input_dtypes[integer]
                ));
            }
        }
        if let Err(reason) = ScaleType::resolve(
            scale_support,
            input_dtypes[1],
            input_dtypes[4],
            input_dtypes[6],
        ) {
            return Some(format!("QLinearMatMul: {reason}"));
        }
    }
    if input_shapes.is_empty() {
        return None;
    }
    if input_shapes.len() != 8 {
        return Some(format!(
            "QLinearMatMul requires 8 input shapes, got {}",
            input_shapes.len()
        ));
    }
    if let Err(reason) = validate_claim_shapes(input_shapes) {
        return Some(reason);
    }
    None
}

fn validate_claim_shapes(shapes: &[Shape]) -> std::result::Result<(), String> {
    let a = &shapes[0];
    let b = &shapes[3];
    if a.is_empty() || b.is_empty() {
        return Err("QLinearMatMul: operands must be at least 1-D".into());
    }
    if !dims_compatible(
        a[a.len() - 1],
        b[if b.len() == 1 { 0 } else { b.len() - 2 }],
    ) {
        return Err("QLinearMatMul: inner dimensions are not provably equal".into());
    }
    validate_batch_broadcast(
        &a[..a.len().saturating_sub(2)],
        &b[..b.len().saturating_sub(2)],
    )?;
    validate_claim_quant_pair(&shapes[1], &shapes[2], a, QuantAxis::Row)?;
    validate_claim_quant_pair(&shapes[4], &shapes[5], b, QuantAxis::Column)?;
    if shapes[6] != shapes[7] {
        return Err("QLinearMatMul: y_scale and y_zero_point shapes must match".into());
    }
    if !is_claim_scalar_shape(&shapes[6]) {
        return Err("QLinearMatMul: output scale and zero point must be scalar".into());
    }
    Ok(())
}

fn validate_batch_broadcast(a: &[Dim], b: &[Dim]) -> std::result::Result<(), String> {
    let rank = a.len().max(b.len());
    for trailing in 0..rank {
        let a_dim = a
            .len()
            .checked_sub(trailing + 1)
            .map_or(Dim::Static(1), |index| a[index]);
        let b_dim = b
            .len()
            .checked_sub(trailing + 1)
            .map_or(Dim::Static(1), |index| b[index]);
        if !dims_broadcastable(a_dim, b_dim) {
            return Err("QLinearMatMul: batch dimensions are not provably broadcastable".into());
        }
    }
    Ok(())
}

fn validate_claim_quant_pair(
    scale: &Shape,
    zero_point: &Shape,
    operand: &Shape,
    axis: QuantAxis,
) -> std::result::Result<(), String> {
    let name = axis.input_name();
    if scale != zero_point {
        return Err(format!(
            "QLinearMatMul: {name}_scale and {name}_zero_point shapes must match"
        ));
    }
    if is_claim_scalar_shape(scale) || is_claim_axis_shape(scale, operand, axis) {
        Ok(())
    } else {
        Err(format!(
            "QLinearMatMul: invalid {name} scale/zero-point shape"
        ))
    }
}

fn is_claim_scalar_shape(shape: &[Dim]) -> bool {
    shape.is_empty() || shape == [Dim::Static(1)]
}

fn is_claim_axis_shape(shape: &[Dim], operand: &[Dim], axis: QuantAxis) -> bool {
    match operand.len() {
        0 | 1 => false,
        2 => {
            shape.len() == 1
                && dims_equal(
                    shape[0],
                    operand[match axis {
                        QuantAxis::Row => 0,
                        QuantAxis::Column => 1,
                    }],
                )
        }
        rank => {
            if shape.len() != rank {
                return false;
            }
            let batch = rank - 2;
            if !shape[..batch]
                .iter()
                .zip(&operand[..batch])
                .all(|(&left, &right)| dims_equal(left, right))
            {
                return false;
            }
            match axis {
                QuantAxis::Row => {
                    dims_equal(shape[batch], operand[batch]) && shape[batch + 1] == Dim::Static(1)
                }
                QuantAxis::Column => {
                    shape[batch] == Dim::Static(1)
                        && dims_equal(shape[batch + 1], operand[batch + 1])
                }
            }
        }
    }
}

fn dims_equal(left: Dim, right: Dim) -> bool {
    left == right
}

fn dims_compatible(left: Dim, right: Dim) -> bool {
    dims_equal(left, right)
}

fn dims_broadcastable(left: Dim, right: Dim) -> bool {
    dims_equal(left, right) || left == Dim::Static(1) || right == Dim::Static(1)
}

impl Kernel for QLinearMatMulKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> Result<onnx_runtime_ep_api::WorkspacePreparation> {
        if inputs.len() != 8 || !inputs[0].present || !inputs[3].present {
            return Err(EpError::KernelFailed("QLinearMatMul workspace needs eight input slots with present A (0) and B (3); provide complete quantized-matmul metadata".into()));
        }
        let geometry = Geometry::new(inputs[0].shape, inputs[3].shape)?;
        if geometry.tile_len == 0 {
            return Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        // Validate the known accumulator bound, but output origins/strides
        // decide whether the complete result must be staged. Metadata alone
        // cannot promise a stable upper bound for this execution layout.
        Self::accumulator_layout(&geometry)?;
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _metadata: &[TensorMetadata<'_>],
        _output_metadata: &[onnx_runtime_ep_api::OutputMetadata<'_>],
        _cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        check_arity("QLinearMatMul", inputs, outputs, 8, 8, 1)?;
        let geometry = Geometry::new(inputs[0].shape, inputs[3].shape)?;
        let publication = workspace::Plan::new(&geometry, inputs, &outputs[0], self.scale_support)?;
        Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
            publication.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl QLinearMatMulKernel {
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        check_arity("QLinearMatMul", inputs, outputs, 8, 8, 1)?;
        let geometry = Geometry::new(inputs[0].shape, inputs[3].shape)?;
        let publication = workspace::Plan::new(&geometry, inputs, &outputs[0], self.scale_support)?;
        let scale_type = publication.scale_type;
        // Admit every portable payload region before reading any parameter or
        // operand. All regions have one operation lifetime and one quota loan.
        let [
            region,
            stage,
            a_snapshot,
            b_snapshot,
            a_zero_lane,
            a_scale_lane,
            b_zero_lane,
            b_scale_lane,
            epilogue,
            native_region,
        ] = publication.bind(workspace)?;
        // All outer regions are admitted before any source read. Native bind
        // additionally checks the pool and nested packing geometry without writes.
        // SAFETY: the exclusive outer loan proves this checked nested region
        // is disjoint and live until all batches finish.
        let mut accumulation = unsafe { publication.accumulation.bind(native_region) }?;
        // SAFETY: the executor exclusively lends live Host workspace through
        // this synchronous call; the complete typed layout proves alignment,
        // exact region bounds and pairwise disjointness. No initialized values
        // are assumed until each selected writer fills its prefix.
        let (products_storage, a_snapshot, b_snapshot, a_zeros, a_scales, b_zeros, b_scales) = unsafe {
            (
                workspace_region::<i32>(region),
                workspace_region::<u8>(a_snapshot),
                workspace_region::<u8>(b_snapshot),
                workspace_region::<i32>(a_zero_lane),
                workspace_region::<f32>(a_scale_lane),
                workspace_region::<i32>(b_zero_lane),
                workspace_region::<f32>(b_scale_lane),
            )
        };
        // SAFETY: the plan selected exactly this epilogue scalar layout.
        let mut epilogue = unsafe {
            match scale_type {
                ScaleType::Float32 => EpilogueScratch::F32(workspace_region(epilogue)),
                ScaleType::Float16 => EpilogueScratch::F16(workspace_region(epilogue)),
                ScaleType::BFloat16 => EpilogueScratch::BF16(workspace_region(epilogue)),
            }
        };
        publication.a_quant.validate_values()?;
        publication.b_quant.validate_values()?;
        let (y_scale, y_zero_point) = publication.y_quant.read()?;
        if geometry.result_len == 0 {
            return Ok(());
        }
        let a_signed = inputs[0].dtype == DataType::Int8;
        let b_signed = inputs[3].dtype == DataType::Int8;
        // Native packing consumes raw operand bytes. Borrow aligned contiguous
        // storage; snapshots cover strided or overlapping inputs.
        let a_bytes = operand_bytes(&publication.a, a_snapshot)?;
        let b_bytes = operand_bytes(&publication.b, b_snapshot)?;
        let n = geometry.n;

        let out_dtype = outputs[0].dtype;
        let sink: &mut [MaybeUninit<u8>] = if publication.staged() {
            #[cfg(test)]
            STAGED_OUTPUT_CALLS.with(|calls| calls.set(calls.get() + 1));
            // SAFETY: the checked complete layout lends an exclusive Host
            // stage of result_len bytes; writing through `&mut [MaybeUninit<u8>]`
            // avoids both a wasted zero-fill pass and uninitialized-slice UB.
            unsafe {
                std::slice::from_raw_parts_mut(
                    stage.ptr().as_ptr::<MaybeUninit<u8>>(),
                    geometry.result_len,
                )
            }
        } else {
            #[cfg(test)]
            DIRECT_OUTPUT_CALLS.with(|calls| calls.set(calls.get() + 1));
            // SAFETY: the plan proves matching byte geometry, a contiguous
            // Host output and disjointness from every validated input span.
            // Writing through `&mut [MaybeUninit<u8>]` stays sound on
            // uninitialized `HostAllocator` outputs.
            unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<MaybeUninit<u8>>(),
                    geometry.result_len,
                )
            }
        };
        let mut batch_index = SmallVec::<[usize; 4]>::new();
        batch_index.resize(geometry.batch_shape.len(), 0);
        for batch in 0..geometry.batch_count {
            let a_batch = geometry.a_batch_offset(&batch_index);
            let b_batch = geometry.b_batch_offset(&batch_index);
            let a_offset = a_batch * geometry.a_matrix_len;
            let b_offset = b_batch * geometry.b_matrix_len;
            // `n == 0` produces no output for this batch, and both
            // `par_chunks_mut(0)` and `chunks_exact(0)` panic, so leave early.
            if n == 0 {
                if batch + 1 < geometry.batch_count {
                    next_index(&geometry.batch_shape, &mut batch_index);
                }
                continue;
            }
            let a_quant = publication.a_quant.fill_batch(a_batch, a_scales, a_zeros)?;
            let b_quant = publication.b_quant.fill_batch(b_batch, b_scales, b_zeros)?;
            let a_zero_points = a_quant.zero_points;
            let b_zero_points = b_quant.zero_points;
            let b_scales = b_quant.scales;

            let products = initialize_products(products_storage);
            accumulation.run(
                qgemm_native::Operand {
                    bytes: &a_bytes[a_offset..a_offset + geometry.a_matrix_len],
                    signed: a_signed,
                },
                qgemm_native::Operand {
                    bytes: &b_bytes[b_offset..b_offset + geometry.b_matrix_len],
                    signed: b_signed,
                },
                a_zero_points,
                b_zero_points,
                products,
            )?;

            requantize_typed_rows(
                products,
                &a_quant,
                b_scales,
                n,
                y_scale,
                y_zero_point,
                out_dtype,
                &mut sink[batch * geometry.tile_len..(batch + 1) * geometry.tile_len],
                &mut epilogue,
            )?;
            if batch + 1 < geometry.batch_count {
                next_index(&geometry.batch_shape, &mut batch_index);
            }
        }
        if publication.staged() {
            // Publish only after every batch has consumed all borrowed sources.
            // SAFETY: every element of `sink` (`geometry.batch_count * geometry.tile_len == geometry.result_len`)
            // was initialized by `requantize_typed_rows` in the loop above.
            let sink_init =
                unsafe { std::slice::from_raw_parts(sink.as_ptr().cast::<u8>(), sink.len()) };
            write_dense_bytes(&mut outputs[0], sink_init)?;
        }
        Ok(())
    }
}

enum EpilogueScratch<'a> {
    F32(&'a mut [MaybeUninit<f32>]),
    F16(&'a mut [MaybeUninit<f64>]),
    BF16(&'a mut [MaybeUninit<f64>]),
}

// SAFETY: caller owns an exclusive, aligned, exact T region from the complete
// checked layout for this dispatch. Only MaybeUninit references are exposed.
unsafe fn workspace_region<'a, T>(region: WorkspaceView) -> &'a mut [MaybeUninit<T>] {
    if region.bytes() == 0 {
        return &mut [];
    }
    unsafe {
        std::slice::from_raw_parts_mut(
            region.ptr().0.cast(),
            region.bytes() / std::mem::size_of::<T>(),
        )
    }
}

fn operand_bytes<'a, 'b>(
    source: &'b super::packed_bytes::PackedByteSource<'a>,
    snapshot: &'b mut [MaybeUninit<u8>],
) -> Result<&'b [u8]> {
    if let Some(bytes) = source.borrowed() {
        #[cfg(test)]
        BORROWED_INPUT_CALLS.with(|calls| calls.set(calls.get() + 1));
        return Ok(bytes);
    }
    source.copy_into(snapshot, false)
}

fn initialize_products(storage: &mut [MaybeUninit<i32>]) -> &mut [i32] {
    #[cfg(test)]
    PRODUCT_INITIALIZATIONS.with(|count| count.set(count.get() + 1));
    for element in storage.iter_mut() {
        element.write(0);
    }
    // SAFETY: every element was initialized to a valid i32 above.
    unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast(), storage.len()) }
}

fn is_quantized(dtype: DataType) -> bool {
    matches!(dtype, DataType::Int8 | DataType::Uint8)
}

#[derive(Clone, Copy)]
enum QuantAxis {
    Row,
    Column,
}
impl QuantAxis {
    fn input_name(self) -> &'static str {
        match self {
            Self::Row => "a",
            Self::Column => "b",
        }
    }
    fn parameter_names(self) -> (&'static str, &'static str) {
        match self {
            Self::Row => ("a_scale", "a_zero_point"),
            Self::Column => ("b_scale", "b_zero_point"),
        }
    }
}

fn is_scalar_shape(shape: &[usize]) -> bool {
    shape.is_empty() || shape == [1]
}

fn is_axis_shape(shape: &[usize], operand: &[usize], axis: QuantAxis) -> bool {
    match operand.len() {
        0 | 1 => false,
        2 => {
            shape
                == [operand[match axis {
                    QuantAxis::Row => 0,
                    QuantAxis::Column => 1,
                }]]
        }
        rank => {
            if shape.len() != rank || shape[..rank - 2] != operand[..rank - 2] {
                return false;
            }
            match axis {
                QuantAxis::Row => shape[rank - 2] == operand[rank - 2] && shape[rank - 1] == 1,
                QuantAxis::Column => shape[rank - 2] == 1 && shape[rank - 1] == operand[rank - 1],
            }
        }
    }
}

/// The scalar contract also covers non-finite scales: Rust maps NaN to zero
/// during the saturating float-to-integer cast, before adding the zero point.
#[inline]
fn requantize_byte(accumulated: i32, scale: f32, zero: i32, dtype: DataType) -> u8 {
    saturate_quantized(
        (accumulated as f32 * scale).round_ties_even() as i64,
        zero,
        dtype,
    )
}

#[inline]
fn saturate_quantized(rounded: i64, zero: i32, dtype: DataType) -> u8 {
    let value = rounded.saturating_add(i64::from(zero));
    match dtype {
        DataType::Int8 => value.clamp(i8::MIN as i64, i8::MAX as i64) as i8 as u8,
        _ => value.clamp(0, u8::MAX as i64) as u8,
    }
}

#[allow(clippy::too_many_arguments)]
fn requantize_typed_rows(
    products: &[i32],
    a_quant: &BatchQuantization,
    b_scales: &[f32],
    n: usize,
    y_scale: f32,
    y_zero_point: i32,
    dtype: DataType,
    destination: &mut [MaybeUninit<u8>],
    scratch: &mut EpilogueScratch<'_>,
) -> Result<()> {
    let (buffer, round_to_scale_type) = match scratch {
        EpilogueScratch::F32(buffer) => {
            return requantize_rows(
                products,
                a_quant,
                b_scales,
                n,
                y_scale,
                y_zero_point,
                dtype,
                destination,
                buffer,
            );
        }
        EpilogueScratch::F16(buffer) => (
            buffer,
            (|value| half::f16::from_f64(value).to_f64()) as fn(f64) -> f64,
        ),
        EpilogueScratch::BF16(buffer) => (
            buffer,
            (|value| half::bf16::from_f64(value).to_f64()) as fn(f64) -> f64,
        ),
    };
    // Preserve TS multiply/divide rounding, followed by Float64 accumulator scaling.
    let combine = |a: f32, b: f32| {
        let numerator = round_to_scale_type(f64::from(a) * f64::from(b));
        round_to_scale_type(numerator / f64::from(y_scale))
    };
    let shared_scales = if a_quant.per_axis {
        None
    } else {
        let a = a_quant.at(0).0;
        Some(fill_epilogue(buffer, b_scales, |b| combine(a, b))?)
    };
    apply_requantization_rows(products, destination, n, |row, acc, out| {
        let a = a_quant.at(row).0;
        for (col, (&sum, byte)) in acc.iter().zip(out).enumerate() {
            let scale =
                shared_scales.map_or_else(|| combine(a, b_scales[col]), |scales| scales[col]);
            let rounded = (f64::from(sum) * scale).round_ties_even();
            byte.write(if rounded.is_nan() {
                0
            } else {
                saturate_quantized(rounded as i64, y_zero_point, dtype)
            });
        }
    });
    Ok(())
}

/// Initialize an exact column prefix without reading dirty/fresh scratch or
/// clearing any suffix. Each loan stays immutable through its row consumers.
fn fill_epilogue<'a, T: Copy>(
    storage: &'a mut [MaybeUninit<T>],
    scales: &[f32],
    mut combine: impl FnMut(f32) -> T,
) -> Result<&'a [T]> {
    let capacity = storage.len();
    let target = storage.get_mut(..scales.len()).ok_or_else(|| EpError::KernelFailed(format!(
        "QLinearMatMul epilogue needs {} columns of {} bytes, admitted region holds {capacity}; prepare the complete typed operation workspace", scales.len(), std::mem::size_of::<T>()
    )))?;
    for (target, &scale) in target.iter_mut().zip(scales) {
        target.write(combine(scale));
    }
    // SAFETY: every exact-prefix value was initialized above, with no padding read.
    Ok(unsafe { std::slice::from_raw_parts(target.as_ptr().cast(), target.len()) })
}

#[cfg(all(test, target_arch = "aarch64"))]
static QLINEAR_REQUANT_NEON_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(all(test, target_arch = "aarch64"))]
static QLINEAR_ROW_REQUANT_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Directory-level proof counts one real vector dispatch per batch. The local
/// witnesses below additionally prevent another thread/mode satisfying a test.
#[cfg(all(test, target_arch = "aarch64", not(miri)))]
fn record_requantization_dispatch<const RESCALE: bool>(row: usize, prefix: usize) {
    if row == 0 && prefix > 0 {
        if RESCALE {
            QLINEAR_ROW_REQUANT_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            QLINEAR_REQUANT_NEON_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
thread_local! {
    // Separate calling-thread witnesses for shared and per-row scale routes.
    static QLINEAR_REQUANT_NEON_THREAD_HITS: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// Convert eight lanes at a time, returning the prefix length written. Tail
/// elements use the same scalar contract on every target. No padding is read.
///
/// # Safety
/// NEON must be available, the three slices must have equal lengths, and zero
/// must lie in the output dtype's range. The caller validates those properties.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn requantize_neon_prefix<const RESCALE: bool>(
    accumulators: &[i32],
    scales: &[f32],
    a_scale: f32,
    y_scale: f32,
    zero: i32,
    signed: bool,
    bytes: &mut [MaybeUninit<u8>],
) -> usize {
    use std::arch::aarch64::*;
    let (minimum, maximum) = if signed { (-128, 127) } else { (0, 255) };
    let low = vdupq_n_f32((minimum - zero) as f32);
    let high = vdupq_n_f32((maximum - zero) as f32);
    let zeros = vdupq_n_f32(0.0);
    let offset = vdupq_n_s32(zero);
    let mut index = 0;
    while index + 8 <= accumulators.len() {
        // SAFETY: each load/store covers eight in-bounds elements in slices
        // of equal length; NEON is enabled by this function's contract.
        unsafe {
            let convert = |at: usize| {
                let mut scale = vld1q_f32(scales.as_ptr().add(at));
                if RESCALE {
                    // Preserve the scalar association and both f32 rounding
                    // steps. A reciprocal or reassociation changes output ties.
                    scale = vdivq_f32(vmulq_f32(vdupq_n_f32(a_scale), scale), vdupq_n_f32(y_scale));
                }
                let values = vmulq_f32(
                    vcvtq_f32_s32(vld1q_s32(accumulators.as_ptr().add(at))),
                    scale,
                );
                // Match Rust's NaN -> 0 conversion before clipping; propagating
                // NaN through a platform min/max is not a portable substitute.
                let values = vbslq_f32(vceqq_f32(values, values), values, zeros);
                let clipped = vminq_f32(vmaxq_f32(values, low), high);
                // Integral clipping bounds commute with ties-to-even rounding.
                // Conversion and zero-point addition now cannot overflow i32.
                vaddq_s32(vcvtnq_s32_f32(clipped), offset)
            };
            let lanes = vcombine_s16(vqmovn_s32(convert(index)), vqmovn_s32(convert(index + 4)));
            let packed = if signed {
                vreinterpret_u8_s8(vqmovn_s16(lanes))
            } else {
                vqmovun_s16(lanes)
            };
            vst1_u8(bytes.as_mut_ptr().cast::<u8>().add(index), packed);
        }
        index += 8;
    }
    index
}

#[inline]
fn requantize_portable_row_uninit(
    accumulators: &[i32],
    scales: &[f32],
    zero: i32,
    dtype: DataType,
    bytes: &mut [MaybeUninit<u8>],
) {
    for ((&accumulated, &scale), byte) in accumulators.iter().zip(scales).zip(bytes) {
        byte.write(requantize_byte(accumulated, scale, zero, dtype));
    }
}

#[inline]
fn requantize_per_row_portable_row_uninit(
    accumulators: &[i32],
    b_scales: &[f32],
    a_scale: f32,
    y_scale: f32,
    zero: i32,
    dtype: DataType,
    bytes: &mut [MaybeUninit<u8>],
) {
    for ((&accumulated, &b_scale), byte) in accumulators.iter().zip(b_scales).zip(bytes) {
        byte.write(requantize_byte(
            accumulated,
            a_scale * b_scale / y_scale,
            zero,
            dtype,
        ));
    }
}

#[cfg(test)]
#[inline]
fn requantize_portable_row(
    accumulators: &[i32],
    scales: &[f32],
    zero: i32,
    dtype: DataType,
    bytes: &mut [u8],
) {
    // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8` and every slot is written.
    let len = bytes.len();
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
    };
    requantize_portable_row_uninit(accumulators, scales, zero, dtype, uninit);
}

#[cfg(all(test, any(not(target_arch = "aarch64"), unix)))]
#[inline]
fn requantize_per_row_portable_row(
    accumulators: &[i32],
    b_scales: &[f32],
    a_scale: f32,
    y_scale: f32,
    zero: i32,
    dtype: DataType,
    bytes: &mut [u8],
) {
    // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8` and every slot is written.
    let len = bytes.len();
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
    };
    requantize_per_row_portable_row_uninit(
        accumulators,
        b_scales,
        a_scale,
        y_scale,
        zero,
        dtype,
        uninit,
    );
}

#[cfg(all(test, target_arch = "aarch64"))]
#[inline]
fn requantize_neon_row(
    accumulators: &[i32],
    scales: &[f32],
    zero: i32,
    dtype: DataType,
    bytes: &mut [u8],
) {
    // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8` and every slot is written.
    let len = bytes.len();
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
    };
    let _ = requantize_neon_row_impl::<false>(accumulators, scales, 1.0, 1.0, zero, dtype, uninit);
}

#[cfg(all(test, target_arch = "aarch64"))]
#[inline]
fn requantize_per_row_neon_row(
    accumulators: &[i32],
    b_scales: &[f32],
    a_scale: f32,
    y_scale: f32,
    zero: i32,
    dtype: DataType,
    bytes: &mut [u8],
) {
    // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8` and every slot is written.
    let len = bytes.len();
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
    };
    let _ = requantize_neon_row_impl::<true>(
        accumulators,
        b_scales,
        a_scale,
        y_scale,
        zero,
        dtype,
        uninit,
    );
}

#[cfg(target_arch = "aarch64")]
fn requantize_neon_row_impl<const RESCALE: bool>(
    accumulators: &[i32],
    scales: &[f32],
    a_scale: f32,
    y_scale: f32,
    zero: i32,
    dtype: DataType,
    bytes: &mut [MaybeUninit<u8>],
) -> usize {
    #[allow(unused_mut)]
    let mut start = 0;
    #[cfg(not(miri))]
    if scales.len() == accumulators.len() && bytes.len() == accumulators.len() {
        let valid_zero = match dtype {
            DataType::Int8 => (-128..=127).contains(&zero),
            DataType::Uint8 => (0..=255).contains(&zero),
            _ => false,
        };
        if valid_zero && std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: feature detection and the length/range checks above
            // establish every precondition; ordinary ONNX zero points satisfy
            // the range check by their i8/u8 dtype.
            start = unsafe {
                requantize_neon_prefix::<RESCALE>(
                    accumulators,
                    scales,
                    a_scale,
                    y_scale,
                    zero,
                    dtype == DataType::Int8,
                    bytes,
                )
            };
            #[cfg(test)]
            if start > 0 {
                QLINEAR_REQUANT_NEON_THREAD_HITS.with(|hits| {
                    let mut counts = hits.get();
                    counts[RESCALE as usize] += 1;
                    hits.set(counts);
                });
            }
        }
    }
    if RESCALE {
        requantize_per_row_portable_row_uninit(
            &accumulators[start..],
            &scales[start..],
            a_scale,
            y_scale,
            zero,
            dtype,
            &mut bytes[start..],
        );
    } else {
        requantize_portable_row_uninit(
            &accumulators[start..],
            &scales[start..],
            zero,
            dtype,
            &mut bytes[start..],
        );
    }
    start
}

#[allow(clippy::too_many_arguments)]
/// Requantize the `i32` accumulators into the output dtype.
///
/// Rows are independent, so this appends into a pre-sized region and walks the
/// rows in parallel once there is enough work to pay for the fork. Two
/// properties are load-bearing and must not be traded for speed:
///
/// * the per-element arithmetic is still `a_scale * b_scale / y_scale` in that
///   association, so results stay bit-identical to the serial version -- float
///   multiply and divide do not reassociate;
/// * each row writes only its own `n` bytes, so the output is identical
///   whether the rows run serially or in parallel.
///
/// `b_scales` is the per-column scale gathered once per batch by the caller;
/// looking it up per element was a `QuantParams::at` call inside the innermost
/// loop.
fn requantize_rows(
    products: &[i32],
    a_quant: &BatchQuantization,
    b_scales: &[f32],
    n: usize,
    y_scale: f32,
    y_zero_point: i32,
    dtype: DataType,
    destination: &mut [MaybeUninit<u8>],
    buffer: &mut [MaybeUninit<f32>],
) -> Result<()> {
    // Both supported dtypes are one byte wide, so the output length is known.
    // Reject anything else once here rather than per element.
    if !matches!(dtype, DataType::Int8 | DataType::Uint8) {
        return Err(EpError::KernelFailed(format!(
            "QLinearMatMul: unsupported output dtype {dtype:?}"
        )));
    }
    if destination.len() != products.len() {
        return Err(EpError::KernelFailed(format!(
            "QLinearMatMul: output region of {} bytes cannot hold {} accumulators",
            destination.len(),
            products.len()
        )));
    }

    // `a_scale * b_scale / y_scale` is the same expression for every row when
    // `a_scale` is per tensor, so evaluate it once per column instead of once
    // per element. The association is untouched, so the products are the same
    // `f32` bits -- this removes a division per output element, not a rounding
    // step. A per-row `a_scale` genuinely varies by row and keeps the divide.
    let shared_scales = if a_quant.per_axis {
        None
    } else {
        let a_scale = a_quant.at(0).0;
        Some(fill_epilogue(buffer, b_scales, |b_scale| {
            a_scale * b_scale / y_scale
        })?)
    };

    match shared_scales {
        Some(scales) => {
            // Classify once per batch. Sub-vector rows keep the original
            // portable loop without entering a vector dispatcher per row.
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if n >= 8 {
                apply_requantization_rows(products, destination, n, |row, acc, out| {
                    let prefix = requantize_neon_row_impl::<false>(
                        acc,
                        scales,
                        1.0,
                        1.0,
                        y_zero_point,
                        dtype,
                        out,
                    );
                    #[cfg(test)]
                    record_requantization_dispatch::<false>(row, prefix);
                    #[cfg(not(test))]
                    let _ = (row, prefix);
                });
                return Ok(());
            }
            apply_requantization_rows(products, destination, n, |_, acc, out| {
                requantize_portable_row_uninit(acc, scales, y_zero_point, dtype, out);
            });
        }
        None => {
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if n >= 8 {
                apply_requantization_rows(products, destination, n, |row, acc, out| {
                    let prefix = requantize_neon_row_impl::<true>(
                        acc,
                        b_scales,
                        a_quant.at(row).0,
                        y_scale,
                        y_zero_point,
                        dtype,
                        out,
                    );
                    #[cfg(test)]
                    record_requantization_dispatch::<true>(row, prefix);
                    #[cfg(not(test))]
                    let _ = prefix;
                });
                return Ok(());
            }
            apply_requantization_rows(products, destination, n, |row, acc, out| {
                requantize_per_row_portable_row_uninit(
                    acc,
                    b_scales,
                    a_quant.at(row).0,
                    y_scale,
                    y_zero_point,
                    dtype,
                    out,
                );
            });
        }
    }
    Ok(())
}

#[inline]
fn apply_requantization_rows(
    products: &[i32],
    destination: &mut [MaybeUninit<u8>],
    n: usize,
    row: impl Fn(usize, &[i32], &mut [MaybeUninit<u8>]) + Sync,
) {
    #[cfg(not(miri))]
    if products.len() >= PARALLEL_MIN_WORK {
        destination
            .par_chunks_mut(n)
            .zip(products.par_chunks_exact(n))
            .enumerate()
            .for_each(|(index, (bytes, accumulators))| row(index, accumulators, bytes));
        return;
    }
    for (index, (bytes, accumulators)) in destination
        .chunks_mut(n)
        .zip(products.chunks_exact(n))
        .enumerate()
    {
        row(index, accumulators, bytes);
    }
}

struct Geometry {
    m: usize,
    k: usize,
    n: usize,
    a_matrix_len: usize,
    b_matrix_len: usize,
    tile_len: usize,
    a_batch: SmallVec<[usize; 4]>,
    b_batch: SmallVec<[usize; 4]>,
    batch_shape: Vec<usize>,
    batch_count: usize,
    result_len: usize,
    output_shape: SmallVec<[usize; 4]>,
}

fn checked_elements(shape: &[usize], name: &str) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |count, &dimension| count.checked_mul(dimension))
        .filter(|&count| count <= isize::MAX as usize)
        .ok_or_else(|| EpError::KernelFailed(format!("QLinearMatMul {name} shape {shape:?} exceeds addressable element storage; reduce its dimensions")))
}

impl Geometry {
    fn new(a: &[usize], b: &[usize]) -> Result<Self> {
        if a.is_empty() || b.is_empty() {
            return Err(EpError::KernelFailed(
                "QLinearMatMul: operands must be at least 1-D".into(),
            ));
        }
        checked_elements(a, "A")?;
        checked_elements(b, "B")?;
        let a_1d = a.len() == 1;
        let b_1d = b.len() == 1;
        let m = if a_1d { 1 } else { a[a.len() - 2] };
        let k = a[a.len() - 1];
        let b_k = if b_1d { b[0] } else { b[b.len() - 2] };
        let n = if b_1d { 1 } else { b[b.len() - 1] };
        if k != b_k {
            return Err(EpError::KernelFailed(format!(
                "QLinearMatMul: inner dims disagree ({k} vs {b_k})"
            )));
        }
        let a_batch: SmallVec<[usize; 4]> =
            a[..a.len().saturating_sub(2)].iter().copied().collect();
        let b_batch: SmallVec<[usize; 4]> =
            b[..b.len().saturating_sub(2)].iter().copied().collect();
        let batch_shape = broadcast_shapes(&a_batch, &b_batch)?;
        let batch_count = if m == 0 || n == 0 {
            0
        } else {
            checked_elements(&batch_shape, "broadcast batch")?
        };
        let tile_len = if batch_count == 0 {
            0
        } else {
            checked_elements(&[m, n], "accumulator")?
        };
        let result_len = checked_elements(&[batch_count, tile_len], "output")?;
        let a_matrix_len = if batch_count == 0 {
            0
        } else {
            checked_elements(&[m, k], "A matrix")?
        };
        let b_matrix_len = if batch_count == 0 {
            0
        } else {
            checked_elements(&[k, n], "B matrix")?
        };
        let mut output_shape: SmallVec<[usize; 4]> = batch_shape.iter().copied().collect();
        if !a_1d {
            output_shape.push(m);
        }
        if !b_1d {
            output_shape.push(n);
        }
        Ok(Self {
            m,
            k,
            n,
            a_matrix_len,
            b_matrix_len,
            tile_len,
            a_batch,
            b_batch,
            batch_shape,
            batch_count,
            result_len,
            output_shape,
        })
    }
    fn a_batch_offset(&self, batch_index: &[usize]) -> usize {
        broadcast_offset(batch_index, &self.a_batch)
    }
    fn b_batch_offset(&self, batch_index: &[usize]) -> usize {
        broadcast_offset(batch_index, &self.b_batch)
    }
}

fn broadcast_offset(batch_index: &[usize], shape: &[usize]) -> usize {
    let leading = batch_index.len() - shape.len();
    shape
        .iter()
        .enumerate()
        .fold(0, |offset, (index, &dimension)| {
            offset * dimension
                + if dimension == 1 {
                    0
                } else {
                    batch_index[leading + index]
                }
        })
}

fn next_index(shape: &[usize], index: &mut [usize]) {
    for (dimension, coordinate) in shape.iter().zip(index).rev() {
        *coordinate += 1;
        if *coordinate < *dimension {
            return;
        }
        *coordinate = 0;
    }
}

#[cfg(test)]
mod tests {

    fn requantize_shared_row(
        acc: &[i32],
        scales: &[f32],
        zero: i32,
        dtype: DataType,
        out: &mut [u8],
    ) {
        #[cfg(target_arch = "aarch64")]
        if acc.len() >= 8 {
            requantize_neon_row(acc, scales, zero, dtype, out);
            return;
        }
        requantize_portable_row(acc, scales, zero, dtype, out);
    }

    fn requantization_oracle(acc: i32, scale: f32, zero: i32, dtype: DataType) -> u8 {
        let rounded = (acc as f32 * scale).round_ties_even() as i64;
        let shifted = rounded.saturating_add(i64::from(zero));
        let (low, high) = if dtype == DataType::Int8 {
            (-128, 127)
        } else {
            (0, 255)
        };
        shifted.clamp(low, high) as u8
    }

    #[test]
    fn shared_requantization_is_byte_exact_for_tails_and_extreme_values() {
        let values = [
            i32::MIN,
            i32::MAX,
            -16_777_217,
            16_777_217,
            -511,
            511,
            -5,
            -3,
            -1,
            0,
            1,
            3,
            5,
            127,
            128,
            255,
        ];
        let scales = [
            0.0,
            -0.0,
            0.5,
            1.5,
            -0.5,
            1.0 / 255.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fa0_0001),
        ];
        for n in (0..=33).chain([65, 257]) {
            // Offset every slice so SIMD cannot accidentally require alignment.
            let acc: Vec<i32> = (0..n + 2).map(|i| values[i % values.len()]).collect();
            for shift in 0..scales.len() {
                let factors: Vec<f32> = (0..n + 2)
                    .map(|i| scales[(i + shift) % scales.len()])
                    .collect();
                for (dtype, zeros) in [
                    (DataType::Int8, [-128, -1, 0, 127]),
                    (DataType::Uint8, [0, 1, 128, 255]),
                ] {
                    // Also defend the scalar fallback for out-of-dtype zero points.
                    for zero in zeros.into_iter().chain([i32::MIN, i32::MAX]) {
                        let mut bytes = vec![0xa5; n + 2];
                        requantize_shared_row(
                            &acc[1..n + 1],
                            &factors[1..n + 1],
                            zero,
                            dtype,
                            &mut bytes[1..n + 1],
                        );
                        assert_eq!((bytes[0], bytes[n + 1]), (0xa5, 0xa5));
                        for index in 0..n {
                            assert_eq!(
                                bytes[index + 1],
                                requantization_oracle(
                                    acc[index + 1],
                                    factors[index + 1],
                                    zero,
                                    dtype
                                ),
                                "n={n} shift={shift} index={index} zero={zero} dtype={dtype:?}"
                            );
                        }
                    }
                }
            }
        }
        let acc = [1, 3, 5, -1, -3, -5, 255, -255];
        let mut out = [0; 8];
        requantize_shared_row(&acc, &[0.5; 8], 0, DataType::Int8, &mut out);
        assert_eq!(
            out,
            [0, 2, 2, 0, 254, 254, 127, 128],
            "ties round to even before clipping"
        );
    }

    #[test]
    fn requantization_rows_preserve_batch_scales_and_parallel_results() {
        for (m, n) in [(3, 17), (257, 257)] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(3)
                .build()
                .unwrap();
            let products: Vec<i32> = (0..m * n)
                .map(|i| ((i * 7919) as i32).wrapping_sub(40_000))
                .collect();
            let b_scales: Vec<f32> = (0..n).map(|i| (i % 13 + 1) as f32 * 0.003125).collect();
            for per_axis in [false, true] {
                let a_quant = QuantizationFixture {
                    scales: if per_axis {
                        (0..2 * m).map(|i| (i % 7 + 1) as f32 * 0.125).collect()
                    } else {
                        vec![0.375]
                    },
                    zero_points: vec![0; if per_axis { 2 * m } else { 1 }],
                    axis_len: m,
                    per_axis,
                };
                for dtype in [DataType::Int8, DataType::Uint8] {
                    let zero = if dtype == DataType::Int8 { -7 } else { 137 };
                    let expected: Vec<u8> = products
                        .iter()
                        .enumerate()
                        .map(|(i, &acc)| {
                            let scale = a_quant.at(1, i / n).0 * b_scales[i % n] / 0.0625;
                            requantization_oracle(acc, scale, zero, dtype)
                        })
                        .collect();
                    let mut actual = vec![0u8; products.len()];
                    let actual_uninit = unsafe {
                        std::slice::from_raw_parts_mut(
                            actual.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                            actual.len(),
                        )
                    };
                    pool.install(|| {
                        requantize_rows(
                            &products,
                            &(a_quant).batch(1),
                            &b_scales,
                            n,
                            0.0625,
                            zero,
                            dtype,
                            actual_uninit,
                            &mut vec![MaybeUninit::uninit(); n],
                        )
                    })
                    .unwrap();
                    assert_eq!(
                        actual, expected,
                        "m={m} n={n} per_axis={per_axis} dtype={dtype:?}"
                    );
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn shared_requantization_reaches_neon_for_native_rows() {
        use std::sync::atomic::Ordering;
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let before = QLINEAR_REQUANT_NEON_THREAD_HITS.with(|hits| hits.get()[0]);
        let dispatch_before = QLINEAR_REQUANT_NEON_TEST_HITS.load(Ordering::Relaxed);
        let a_quant = QuantizationFixture {
            scales: vec![0.5],
            zero_points: vec![0],
            axis_len: 1,
            per_axis: false,
        };
        let mut actual = [0u8; 17];
        let actual_uninit = unsafe {
            std::slice::from_raw_parts_mut(
                actual.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                actual.len(),
            )
        };
        requantize_rows(
            &[3; 17],
            &(a_quant).batch(0),
            &[1.0; 17],
            17,
            1.0,
            0,
            DataType::Uint8,
            actual_uninit,
            &mut [MaybeUninit::uninit(); 17],
        )
        .unwrap();
        assert_eq!(actual, [2; 17]);
        assert!(QLINEAR_REQUANT_NEON_THREAD_HITS.with(|hits| hits.get()[0]) > before);
        assert!(QLINEAR_REQUANT_NEON_TEST_HITS.load(Ordering::Relaxed) > dispatch_before);
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn per_row_requantization_reaches_neon_with_exact_tail_outputs() {
        use std::sync::atomic::Ordering;
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let before = QLINEAR_REQUANT_NEON_THREAD_HITS.with(|hits| hits.get()[1]);
        let dispatch_before = QLINEAR_ROW_REQUANT_TEST_HITS.load(Ordering::Relaxed);
        let a_quant = QuantizationFixture {
            scales: vec![0.5, 2., 0.25],
            zero_points: vec![0; 3],
            axis_len: 3,
            per_axis: true,
        };
        let mut backing = [0xa5u8; 53];
        let backing_uninit = unsafe {
            std::slice::from_raw_parts_mut(
                backing[1..52].as_mut_ptr().cast::<MaybeUninit<u8>>(),
                51,
            )
        };
        requantize_rows(
            &[3; 51],
            &(a_quant).batch(0),
            &[1.; 17],
            17,
            1.,
            127,
            DataType::Uint8,
            backing_uninit,
            &mut [MaybeUninit::uninit(); 17],
        )
        .unwrap();
        assert_eq!((backing[0], backing[52]), (0xa5, 0xa5));
        for (row, value) in [129u8, 133, 128].into_iter().enumerate() {
            assert!(
                backing[1 + row * 17..1 + (row + 1) * 17]
                    .iter()
                    .all(|&byte| byte == value)
            );
        }
        assert!(
            QLINEAR_REQUANT_NEON_THREAD_HITS.with(|hits| hits.get()[1]) > before,
            "native per-row scales must execute a vector block, not just the scalar loop"
        );
        assert!(QLINEAR_ROW_REQUANT_TEST_HITS.load(Ordering::Relaxed) > dispatch_before);
    }

    #[test]
    fn per_row_requantization_matches_scalar_for_tails_and_nonfinite_scales() {
        let values = [
            i32::MIN,
            i32::MAX,
            -16_777_217,
            16_777_217,
            -511,
            511,
            -5,
            -3,
            -1,
            0,
            1,
            3,
            5,
            127,
            255,
        ];
        let factors = [
            0.,
            -0.,
            0.5,
            -0.5,
            1.5,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fa0_0001),
        ];
        for n in (0..=33).chain([65, 257]) {
            let acc: Vec<_> = (0..n + 2).map(|i| values[i % values.len()]).collect();
            for shift in 0..factors.len() {
                let columns: Vec<_> = (0..n + 2)
                    .map(|i| factors[(i + shift) % factors.len()])
                    .collect();
                for a_scale in [
                    0.,
                    -0.,
                    0.003125,
                    1.5,
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    f32::INFINITY,
                    f32::NAN,
                ] {
                    for y_scale in [
                        1.,
                        0.0625,
                        0.,
                        -0.,
                        f32::MIN_POSITIVE,
                        f32::from_bits(1),
                        f32::MAX,
                        f32::INFINITY,
                        f32::NAN,
                    ] {
                        for (dtype, zeros) in [
                            (DataType::Int8, [-128, -1, 0, 127]),
                            (DataType::Uint8, [0, 1, 128, 255]),
                        ] {
                            for zero in zeros.into_iter().chain([i32::MIN, i32::MAX]) {
                                let mut out = vec![0xa5; n + 2];
                                #[cfg(target_arch = "aarch64")]
                                requantize_per_row_neon_row(
                                    &acc[1..n + 1],
                                    &columns[1..n + 1],
                                    a_scale,
                                    y_scale,
                                    zero,
                                    dtype,
                                    &mut out[1..n + 1],
                                );
                                #[cfg(not(target_arch = "aarch64"))]
                                requantize_per_row_portable_row(
                                    &acc[1..n + 1],
                                    &columns[1..n + 1],
                                    a_scale,
                                    y_scale,
                                    zero,
                                    dtype,
                                    &mut out[1..n + 1],
                                );
                                assert_eq!((out[0], out[n + 1]), (0xa5, 0xa5));
                                for i in 0..n {
                                    let expected = requantization_oracle(
                                        acc[i + 1],
                                        a_scale * columns[i + 1] / y_scale,
                                        zero,
                                        dtype,
                                    );
                                    assert_eq!(
                                        out[i + 1],
                                        expected,
                                        "n={n} i={i} a={a_scale:?} y={y_scale:?} zero={zero} dtype={dtype:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn per_row_requantization_preserves_scale_association_at_rounding_boundaries() {
        for (a_bits, b_bits, y_bits, acc) in [
            (1080352412, 1168457022, 1329431408, 10677323),
            (1153449446, 982523135, 1221068150, 15383253),
        ] {
            let a = f32::from_bits(a_bits);
            let b = f32::from_bits(b_bits);
            let y = f32::from_bits(y_bits);
            let expected = requantization_oracle(acc, a * b / y, 0, DataType::Uint8);
            assert_eq!(expected, 63);
            if acc == 10677323 {
                assert_eq!(
                    requantization_oracle(acc, (a * b) * (1. / y), 0, DataType::Uint8),
                    64,
                    "reciprocal control must distinguish the output"
                );
                assert_eq!(
                    (((acc as f32 * a) * b / y).round_ties_even() as i64).clamp(0, 255),
                    64,
                    "accumulator-first control must distinguish the output"
                );
            } else {
                assert_eq!(
                    requantization_oracle(acc, a * (b / y), 0, DataType::Uint8),
                    64,
                    "reassociation control must distinguish the output"
                );
            }
            let mut out = [0; 17];
            #[cfg(target_arch = "aarch64")]
            requantize_per_row_neon_row(&[acc; 17], &[b; 17], a, y, 0, DataType::Uint8, &mut out);
            #[cfg(not(target_arch = "aarch64"))]
            requantize_per_row_portable_row(
                &[acc; 17],
                &[b; 17],
                a,
                y,
                0,
                DataType::Uint8,
                &mut out,
            );
            assert_eq!(out, [expected; 17]);
        }
    }

    /// Direct synchronous row epilogue comparison; no GEMM/model/pool claim.
    /// Retain every rotating portable/native-A/native-B sample and its output
    /// checksum. Test-only TLS witness bookkeeping is included in native arms.
    #[cfg(all(target_arch = "aarch64", unix))]
    #[test]
    #[ignore = "manual per-row epilogue diagnostic; run under the host lock"]
    fn bench_per_row_requantization_neon_ab() {
        fn cpu_seconds() -> f64 {
            let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
            // SAFETY: getrusage initializes the writable object on success.
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
                0
            );
            // SAFETY: successful getrusage initialized usage.
            let usage = unsafe { usage.assume_init() };
            (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) as f64
                + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 * 1e-6
        }
        use std::hint::black_box;
        use std::time::Instant;
        assert!(std::arch::is_aarch64_feature_detected!("neon"));
        for n in [7, 8, 9, 17, 65, 257, 2048] {
            for dtype in [DataType::Int8, DataType::Uint8] {
                let acc: Vec<_> = (0..n)
                    .map(|i| (i as i32 * 7919) % 65_537 - 32_768)
                    .collect();
                let scales: Vec<_> = (0..n).map(|i| (i % 7 + 1) as f32 / 4096.).collect();
                let zero = if dtype == DataType::Int8 { -7 } else { 137 };
                let (a, y) = (0.375, 0.625);
                let expected: Vec<_> = acc
                    .iter()
                    .zip(&scales)
                    .map(|(&v, &b)| requantization_oracle(v, a * b / y, zero, dtype))
                    .collect();
                assert!(
                    expected.windows(2).any(|pair| pair[0] != pair[1]),
                    "the fixture must not collapse to one clamped byte"
                );
                let checksum = expected.iter().fold(0xcbf29ce484222325u64, |hash, &value| {
                    (hash ^ u64::from(value)).wrapping_mul(0x100000001b3)
                });
                let mut buffers = [vec![0; n], vec![0; n], vec![0; n]];
                let iterations = (2_000_000 / n).max(1);
                let before = QLINEAR_REQUANT_NEON_THREAD_HITS.with(|hits| hits.get()[1]);
                for repetition in 0..21 {
                    for offset in 0..3 {
                        let arm = (repetition + offset) % 3;
                        let kernel = if arm == 0 || n < 8 {
                            requantize_per_row_portable_row
                        } else {
                            requantize_per_row_neon_row
                        };
                        let run = |out: &mut [u8]| {
                            kernel(
                                black_box(&acc),
                                black_box(&scales),
                                black_box(a),
                                black_box(y),
                                zero,
                                dtype,
                                out,
                            )
                        };
                        run(&mut buffers[arm]);
                        assert_eq!(buffers[arm], expected);
                        let cpu = cpu_seconds();
                        let wall = Instant::now();
                        for _ in 0..iterations {
                            run(black_box(&mut buffers[arm]));
                        }
                        let wall_ns = wall.elapsed().as_nanos();
                        let cpu_ns = (cpu_seconds() - cpu) * 1e9;
                        assert!(wall_ns > 0 && cpu_ns > 0.);
                        assert_eq!(buffers[arm], expected);
                        println!(
                            "QRE_SAMPLE,1,{n},{dtype:?},{repetition},{arm},{iterations},{cpu_ns:.0},{wall_ns},{checksum}"
                        );
                    }
                }
                let hits = QLINEAR_REQUANT_NEON_THREAD_HITS.with(|counts| counts.get()[1]) - before;
                assert_eq!(
                    hits > 0,
                    n >= 8,
                    "the selected native arm must actually execute vectors"
                );
                println!("QRE_WITNESS,1,{n},{dtype:?},{hits}");
            }
        }
    }

    /// Same-process row epilogue diagnostic, not a GEMM or end-to-end claim.
    /// Run under the host lock in release mode; records rotating portable/native/
    /// repeated-native arms with exact output checks before timing.
    #[cfg(all(target_arch = "aarch64", unix))]
    #[test]
    #[ignore = "manual row epilogue measurement; run explicitly under the host lock"]
    fn bench_requantization_neon_ab() {
        fn cpu_seconds() -> f64 {
            let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
            // SAFETY: the OS initializes the writable rusage on success.
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
                0
            );
            // SAFETY: successful getrusage initialized usage.
            let usage = unsafe { usage.assume_init() };
            (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) as f64
                + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 * 1e-6
        }
        use std::hint::black_box;
        use std::time::Instant;
        assert!(std::arch::is_aarch64_feature_detected!("neon"));
        println!("n,dtype,arm,cpu_ns_per_element,wall_ns_per_element,cpu_min,cpu_max");
        for n in [7, 8, 17, 128, 257, 2048, 5120] {
            for dtype in [DataType::Int8, DataType::Uint8] {
                let acc: Vec<i32> = (0..n)
                    .map(|i| (i as i32 * 7919) % 65_537 - 32_768)
                    .collect();
                let scales: Vec<f32> = (0..n).map(|i| (i % 7 + 1) as f32 / 1024.0).collect();
                let zero = if dtype == DataType::Int8 { -7 } else { 137 };
                let expected: Vec<u8> = acc
                    .iter()
                    .zip(&scales)
                    .map(|(&a, &s)| requantization_oracle(a, s, zero, dtype))
                    .collect();
                let mut buffers = [vec![0; n], vec![0; n], vec![0; n]];
                let mut cpus: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
                let mut walls = cpus.clone();
                let iterations = (1_000_000 / n).max(1);
                for repetition in 0..21 {
                    for offset in 0..3 {
                        let arm = (repetition + offset) % 3;
                        // Like production, select once outside the row loop.
                        // Widths below a vector block use the identical kernel
                        // in all arms; no per-row dispatcher is being timed.
                        let kernel = if arm == 0 || n < 8 {
                            requantize_portable_row
                        } else {
                            requantize_neon_row
                        };
                        let run = |out: &mut [u8]| {
                            kernel(black_box(&acc), black_box(&scales), zero, dtype, out);
                        };
                        run(&mut buffers[arm]);
                        assert_eq!(buffers[arm], expected);
                        let cpu = cpu_seconds();
                        let wall = Instant::now();
                        for _ in 0..iterations {
                            run(black_box(&mut buffers[arm]));
                        }
                        let elapsed = wall.elapsed().as_secs_f64();
                        let cpu_elapsed = cpu_seconds() - cpu;
                        assert_eq!(buffers[arm], expected);
                        let elements = (iterations * n) as f64;
                        cpus[arm].push(cpu_elapsed * 1e9 / elements);
                        walls[arm].push(elapsed * 1e9 / elements);
                    }
                }
                for arm in 0..3 {
                    cpus[arm].sort_by(f64::total_cmp);
                    walls[arm].sort_by(f64::total_cmp);
                    let label = ["portable", "native", "native_control"][arm];
                    println!(
                        "{n},{dtype:?},{label},{:.4},{:.4},{:.4},{:.4}",
                        cpus[arm][10], walls[arm][10], cpus[arm][0], cpus[arm][20]
                    );
                }
            }
        }
    }
    use super::*;

    // Exact direct bound for this module's M=N=2, scalar F32 fixture.
    fn basic_workspace_bytes() -> u64 {
        {}
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            return 68;
        }
        52
    }

    /// Owned test data for arithmetic oracles; production consumes only the
    /// borrowed current-batch projection below, never this fixture's Vecs.
    struct QuantizationFixture {
        scales: Vec<f32>,
        zero_points: Vec<i32>,
        axis_len: usize,
        per_axis: bool,
    }
    impl QuantizationFixture {
        fn at(&self, batch: usize, axis: usize) -> (f32, i32) {
            let index = if self.per_axis {
                batch * self.axis_len + axis
            } else {
                0
            };
            (self.scales[index], self.zero_points[index])
        }
        fn batch(&self, batch: usize) -> BatchQuantization<'_> {
            let (start, count) = if self.per_axis {
                (batch * self.axis_len, self.axis_len)
            } else {
                (0, 1)
            };
            BatchQuantization {
                scales: &self.scales[start..start + count],
                zero_points: &self.zero_points[start..start + count],
                per_axis: self.per_axis,
            }
        }
    }

    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtrMut};
    use onnx_runtime_ir::compute_contiguous_strides;

    fn i8(shape: &[usize], values: &[i8]) -> Owned {
        Owned {
            bytes: values.iter().map(|&value| value as u8).collect(),
            shape: shape.to_vec(),
            strides: compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides"),
            dtype: DataType::Int8,
        }
    }

    #[test]
    fn scale_types_match_expected_integer_bytes() {
        let a = Owned::u8(&[2, 1], &[4, 6]);
        let a_zero = Owned::u8(&[2], &[3, 3]);
        let b = i8(&[1, 2], &[2, -2]);
        let b_zero = i8(&[2], &[1, -1]);
        let y_zero = Owned::u8(&[], &[10]);
        let registry = crate::kernels::build_cpu_registry().unwrap();
        let node = Node::new(onnx_runtime_ir::NodeId(0), "QLinearMatMul", vec![], vec![]);
        for (opset, scale) in [
            (10, Owned::f32 as fn(&[usize], &[f32]) -> Owned),
            (10, Owned::f16),
            (10, Owned::bf16),
            (21, Owned::f16),
            (21, Owned::bf16),
        ] {
            let a_scale = scale(&[2], &[0.5, 1.5]);
            let b_scale = scale(&[2], &[1.0, 0.5]);
            let y_scale = scale(&[], &[1.0]);
            let inputs = [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ]
            .map(|input| input.view());
            let mut output = Owned::u8(&[2, 2], &[0; 4]);
            let kernel = registry
                .lookup("QLinearMatMul", "", opset)
                .unwrap()
                .create(&node, &[])
                .unwrap();
            kernel
                .execute_prepared(&inputs, &mut [output.view_mut()])
                .unwrap();
            assert_eq!(output.bytes, [10, 10, 14, 8], "{:?}", a_scale.dtype);
        }
    }

    #[test]
    fn half_scale_arithmetic_rounds_each_operation_in_the_scale_type() {
        let b = i8(&[1, 1], &[1]);
        let b_zero = i8(&[], &[0]);
        let zero = Owned::u8(&[], &[0]);
        let kernel = QLinearMatMulKernel {
            scale_support: ScaleSupport::FloatAndHalf,
        };
        for (make_scale, scales, accumulator, output_zero, expected) in [
            (
                Owned::f16 as fn(&[usize], &[f32]) -> Owned,
                [0.2, 0.75, 0.2],
                2,
                0,
                1,
            ),
            (Owned::bf16, [0.5, 1024.0, 76.0], 2, 0, 14),
            (Owned::f16, [256.0; 3], 1, 0, 255),
            (Owned::bf16, [f32::from_bits(0x5f80_0000); 3], 1, 0, 255),
            (Owned::f16, [256.0; 3], 0, 17, 0),
            (Owned::bf16, [f32::from_bits(0x5f80_0000); 3], 0, 17, 0),
        ] {
            let a = Owned::u8(&[1, 1], &[accumulator]);
            let [a_scale, b_scale, y_scale] = scales.map(|scale| make_scale(&[], &[scale]));
            let y_zero = Owned::u8(&[], &[output_zero]);
            let inputs = [
                &a, &a_scale, &zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ]
            .map(|input| input.view());
            let mut output = Owned::u8(&[1, 1], &[0]);
            kernel
                .execute_prepared(&inputs, &mut [output.view_mut()])
                .unwrap();
            assert_eq!(output.bytes, [expected], "{:?} {scales:?}", a_scale.dtype);
        }
    }

    struct Reference<'a> {
        a: &'a [i32],
        a_shape: &'a [usize],
        a_scales: &'a [f32],
        a_zeros: &'a [i32],
        b: &'a [i32],
        b_shape: &'a [usize],
        b_scales: &'a [f32],
        b_zeros: &'a [i32],
        y_scale: f32,
        y_zero: i32,
        output_dtype: DataType,
    }

    fn reference(input: Reference<'_>) -> Vec<i64> {
        let geometry = Geometry::new(input.a_shape, input.b_shape).unwrap();
        let a_per_row = input.a_scales.len() > 1 || input.a_zeros.len() > 1;
        let b_per_column = input.b_scales.len() > 1 || input.b_zeros.len() > 1;
        let mut batch_index = vec![0; geometry.batch_shape.len()];
        let mut output = Vec::with_capacity(geometry.result_len);
        for batch in 0..geometry.batch_count {
            let a_batch = geometry.a_batch_offset(&batch_index);
            let b_batch = geometry.b_batch_offset(&batch_index);
            for row in 0..geometry.m {
                for column in 0..geometry.n {
                    let a_quant_index = if a_per_row {
                        a_batch * geometry.m + row
                    } else {
                        0
                    };
                    let b_quant_index = if b_per_column {
                        b_batch * geometry.n + column
                    } else {
                        0
                    };
                    let mut product = 0.0f64;
                    for inner in 0..geometry.k {
                        let a_index = a_batch * geometry.m * geometry.k + row * geometry.k + inner;
                        let b_index =
                            b_batch * geometry.k * geometry.n + inner * geometry.n + column;
                        let a = f64::from(input.a[a_index] - input.a_zeros[a_quant_index])
                            * f64::from(input.a_scales[a_quant_index]);
                        let b = f64::from(input.b[b_index] - input.b_zeros[b_quant_index])
                            * f64::from(input.b_scales[b_quant_index]);
                        product += a * b;
                    }
                    let quantized = ((product / f64::from(input.y_scale)).round_ties_even() as i64)
                        .saturating_add(i64::from(input.y_zero));
                    output.push(match input.output_dtype {
                        DataType::Int8 => quantized.clamp(i8::MIN as i64, i8::MAX as i64),
                        DataType::Uint8 => quantized.clamp(0, u8::MAX as i64),
                        _ => unreachable!(),
                    });
                }
            }
            if batch + 1 < geometry.batch_count {
                next_index(&geometry.batch_shape, &mut batch_index);
            }
        }
        output
    }

    fn execute(inputs: [&Owned; 8], output_dtype: DataType, output_shape: &[usize]) -> Owned {
        let mut output = Owned::zeros(output_dtype, output_shape);
        QLinearMatMulKernel::default()
            .execute_prepared(&inputs.map(|input| input.view()), &mut [output.view_mut()])
            .unwrap();
        output
    }

    fn workspace_inputs(batches: usize) -> [Owned; 8] {
        let values: Vec<u8> = (0..batches * 6)
            .map(|i| (1 + i % 6 + i / 6) as u8)
            .collect();
        [
            Owned::u8(&[batches, 2, 3], &values),
            Owned::f32(&[], &[1.]),
            Owned::u8(&[], &[0]),
            Owned::u8(&[3, 2], &[1, 0, 0, 1, 1, 1]),
            Owned::f32(&[], &[1.]),
            Owned::u8(&[], &[0]),
            Owned::f32(&[], &[1.]),
            Owned::u8(&[], &[0]),
        ]
    }

    #[test]
    fn workspace_bounds_are_checked_and_do_not_multiply_by_batch_count() {
        let kernel = QLinearMatMulKernel::default();
        let requirement = |a: &[usize], b: &[usize]| {
            let mut metadata = [TensorMetadata::new(DataType::Uint8, &[], true); 8];
            metadata[0].shape = a;
            metadata[3].shape = b;
            kernel.workspace_requirement(&metadata, &[])
        };
        for batches in [1, 2, 64] {
            assert!(matches!(
                requirement(&[batches, 2, 3], &[3, 4]).unwrap(),
                onnx_runtime_ep_api::WorkspacePreparation::Deferred
            ));
            let geometry = Geometry::new(&[batches, 2, 3], &[3, 4]).unwrap();
            assert_eq!(
                QLinearMatMulKernel::accumulator_layout(&geometry)
                    .unwrap()
                    .bytes(),
                32
            );
        }
        for (a, b) in [
            (vec![0, 2, 3], vec![3, 4]),
            (vec![0, 3], vec![3, 4]),
            (vec![2, 3], vec![3, 0]),
            (
                vec![0, usize::MAX, usize::MAX],
                vec![0, usize::MAX, usize::MAX],
            ),
        ] {
            assert_eq!(
                requirement(&a, &b).unwrap(),
                onnx_runtime_ep_api::WorkspacePreparation::Ready(WorkspaceRequirement::NONE)
            );
        }
        for (a, b, accumulator) in [(&[2, 0][..], &[0, 3][..], 24), (&[3][..], &[3][..], 4)] {
            assert!(matches!(
                requirement(a, b).unwrap(),
                onnx_runtime_ep_api::WorkspacePreparation::Deferred
            ));
            assert_eq!(
                QLinearMatMulKernel::accumulator_layout(&Geometry::new(a, b).unwrap())
                    .unwrap()
                    .bytes(),
                accumulator
            );
        }
        for (a, b) in [
            (vec![usize::MAX, 2], vec![2, 3]),
            (vec![isize::MAX as usize, 2, 0], vec![0, 2]),
            (vec![isize::MAX as usize / 4 + 1, 0], vec![0, 1]),
        ] {
            let error = requirement(&a, &b).unwrap_err().to_string();
            assert!(
                error.contains("QLinearMatMul") && error.contains("reduce"),
                "{error}"
            );
        }
    }

    #[test]
    fn missing_workspace_preserves_output_and_batches_refill_one_accumulator() {
        let data = workspace_inputs(2);
        let inputs = data.each_ref().map(|value| value.view());
        let kernel = QLinearMatMulKernel::default();
        let mut output = Owned::u8(&[2, 2, 2], &[73; 8]);
        let error = kernel
            .execute(&inputs, &mut [output.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("{} bytes", basic_workspace_bytes()))
                && error.contains("prepare and pass"),
            "{error}"
        );
        assert_eq!(output.bytes, [73; 8]);
        kernel
            .execute_prepared(&inputs, &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.bytes, [4, 5, 10, 11, 6, 7, 12, 13]);
    }

    #[test]
    fn governed_accumulator_reuses_real_backing_without_warm_issuer_calls() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::Arc;
        let books = Arc::new(RecordingGovernor::new_host(1 << 20));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let mut kernel = provider
            .get_kernel(
                &Node::new(onnx_runtime_ir::NodeId(0), "QLinearMatMul", vec![], vec![]),
                &[],
                10,
            )
            .unwrap();
        kernel.set_constant_inputs(&[false, false, false, true, false, false, false, false]);
        let data = workspace_inputs(2);
        let inputs = data.each_ref().map(|value| value.view());
        let metadata = inputs.map(|input| TensorMetadata::new(input.dtype, input.shape, true));
        let mut output = Owned::zeros(DataType::Uint8, &[2, 2, 2]);
        let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
        assert!(matches!(
            cached,
            onnx_runtime_ep_api::WorkspacePreparation::Deferred
        ));
        let request = kernel
            .workspace_requirement_for_execution(
                &inputs,
                &[output.view_mut()],
                &metadata,
                &[],
                Some(cached),
            )
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(request.capacity.minimum(), basic_workspace_bytes());
        let mut allocation = provider
            .allocate_workspace(request.capacity, request.alignment, request.role())
            .unwrap();
        let identity = allocation.managed_owner().unwrap().identity();
        let workspace = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(allocation.as_mut_ptr()),
            allocation.len(),
        );
        kernel
            .execute_in_context(
                &inputs,
                &mut [output.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
            )
            .unwrap();
        provider.deallocate_workspace(allocation).unwrap();
        let packed_bytes = books.used(Tier::Host) - manager.process_used(Tier::Host);

        let calls = (books.claims(), books.releases());
        for _ in 0..4096 {
            let mut allocation = provider
                .allocate_workspace(request.capacity, request.alignment, request.role())
                .unwrap();
            assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
            let workspace = WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(allocation.as_mut_ptr()),
                allocation.len(),
            );
            kernel
                .execute_in_context(
                    &inputs,
                    &mut [output.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(workspace),
                        None,
                    ),
                )
                .unwrap();
            provider.deallocate_workspace(allocation).unwrap();
        }
        assert_eq!(output.bytes, [4, 5, 10, 11, 6, 7, 12, 13]);
        assert_eq!((books.claims(), books.releases()), calls);
        assert_eq!(
            books.used(Tier::Host),
            basic_workspace_bytes() + packed_bytes
        );
        assert_eq!(manager.process_used(Tier::Host), basic_workspace_bytes());
        drop(kernel);
        assert_eq!(books.used(Tier::Host), basic_workspace_bytes());
        pool.trim_idle(basic_workspace_bytes()).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn empty_output_needs_no_workspace_and_zero_k_requantizes_zero() {
        let kernel = QLinearMatMulKernel::default();
        for (a_shape, b_shape, output_shape, bytes) in [
            (vec![0, 2, 3], vec![3, 2], vec![0, 2, 2], 0),
            (vec![0, 3], vec![3, 2], vec![0, 2], 0),
            (vec![2, 3], vec![3, 0], vec![2, 0], 0),
            (vec![2, 0], vec![0, 3], vec![2, 3], 6),
        ] {
            let mut data = workspace_inputs(1);
            data[0] = Owned::u8(&a_shape, &vec![1; a_shape.iter().product()]);
            data[3] = Owned::u8(&b_shape, &vec![1; b_shape.iter().product()]);
            data[7] = Owned::u8(&[], &[100]);
            let mut output = Owned::zeros(DataType::Uint8, &output_shape);
            let inputs = data.each_ref().map(|value| value.view());
            if bytes == 0 {
                kernel.execute(&inputs, &mut [output.view_mut()]).unwrap();
            } else {
                kernel
                    .execute_prepared(&inputs, &mut [output.view_mut()])
                    .unwrap();
            }
            assert_eq!(output.bytes, vec![100; bytes]);
        }
    }

    #[test]
    fn concurrent_accumulators_are_funded_and_exclusive_until_completion() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
        };
        let books = Arc::new(RecordingGovernor::new_host(3 * basic_workspace_bytes()));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let kernel = QLinearMatMulKernel::default();
        let data = workspace_inputs(2);
        let ready = Barrier::new(5);
        let release = Barrier::new(5);
        let refused = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let (provider, kernel, data, ready, release, refused) =
                    (&provider, &kernel, &data, &ready, &release, &refused);
                scope.spawn(move || {
                    let mut output = Owned::zeros(DataType::Uint8, &[2, 2, 2]);
                    let inputs = data.each_ref().map(Owned::view);
                    let request = kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[output.view_mut()],
                            &[],
                            &[],
                            None,
                        )
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    let allocation = provider.allocate_workspace(
                        request.capacity,
                        request.alignment,
                        request.role(),
                    );
                    if allocation.is_err() {
                        refused.fetch_add(1, Ordering::Relaxed);
                    }
                    ready.wait();
                    release.wait();
                    assert_eq!(request.capacity.minimum(), basic_workspace_bytes());
                    if let Ok(mut allocation) = allocation {
                        let workspace = WorkspaceView::new(
                            onnx_runtime_ep_api::DevicePtrMut(allocation.as_mut_ptr()),
                            allocation.len(),
                        );
                        kernel
                            .execute_in_context(
                                &inputs,
                                &mut [output.view_mut()],
                                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                    Some(workspace),
                                    None,
                                ),
                            )
                            .unwrap();
                        assert_eq!(output.bytes, [4, 5, 10, 11, 6, 7, 12, 13]);
                        provider.deallocate_workspace(allocation).unwrap();
                    }
                });
            }
            ready.wait();
            let refused_now = refused.load(Ordering::Relaxed);
            let used_now = (books.used(Tier::Host), manager.process_used(Tier::Host));
            let snapshot = manager.snapshot();
            release.wait();
            assert_eq!(
                refused_now, 1,
                "only three complete portable-payload lanes fit real Host quota"
            );
            assert_eq!(
                used_now,
                (3 * basic_workspace_bytes(), 3 * basic_workspace_bytes())
            );
            let allocations = snapshot.unwrap().allocations;
            assert_eq!(allocations.len(), 3);
            let identities = allocations
                .iter()
                .map(|allocation| allocation.identity)
                .collect::<std::collections::HashSet<_>>();
            assert_eq!(
                identities.len(),
                3,
                "concurrent calls never alias one mutable lane"
            );
        });
        pool.trim_idle(3 * basic_workspace_bytes()).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
    }

    /// A contiguous output must be requantized straight into the caller's
    /// tensor, and a strided one must still be staged and scattered -- with
    /// byte-identical results either way.
    ///
    /// The bytes alone cannot prove this: both routes produce the same answer,
    /// which is the point. So the route counters are asserted too, otherwise a
    /// regression that quietly always staged (re-introducing a `result_len`
    /// allocation, its zero-fill and a copy on every call) would pass.
    #[test]
    fn a_contiguous_output_is_written_in_place_and_a_strided_one_is_staged() {
        let a_values = [10, 14, 7, 20, 3, 11];
        let a = Owned::u8(&[3, 2], &a_values.map(|value| value as u8));
        let a_scale = Owned::f32(&[], &[0.5]);
        let a_zero = Owned::u8(&[], &[8]);
        let b_values = [3, 9, 5, 1];
        let b = Owned::u8(&[2, 2], &b_values.map(|value| value as u8));
        let b_scale = Owned::f32(&[2], &[0.25, 0.5]);
        let b_zero = Owned::u8(&[2], &[2, 4]);
        let y_scale = Owned::f32(&[], &[0.125]);
        let y_zero = Owned::u8(&[], &[100]);
        let inputs = [
            &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
        ];

        let before_direct = DIRECT_OUTPUT_CALLS.with(std::cell::Cell::get);
        let contiguous = execute(inputs, DataType::Uint8, &[3, 2]);
        assert_eq!(
            DIRECT_OUTPUT_CALLS.with(std::cell::Cell::get),
            before_direct + 1,
            "a contiguous host output must be written in place, not staged"
        );

        // A column-major output view describes the same 3x2 logical tensor but
        // cannot be handed to MLAS, so it must take the staging route.
        let mut strided_bytes = vec![0u8; 6];
        let shape = [3usize, 2];
        let strides = [1i64, 3];
        let before_staged = STAGED_OUTPUT_CALLS.with(std::cell::Cell::get);
        {
            let out = TensorMut::new(
                DevicePtrMut(strided_bytes.as_mut_ptr().cast()),
                DataType::Uint8,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            QLinearMatMulKernel::default()
                .execute_prepared(&inputs.map(|input| input.view()), &mut [out])
                .unwrap();
        }
        assert_eq!(
            STAGED_OUTPUT_CALLS.with(std::cell::Cell::get),
            before_staged + 1,
            "a strided output must use the complete publication stage"
        );

        // Same logical values, transposed layout: element (row, col) of the
        // strided buffer lives at `row + col * 3`.
        for row in 0..3 {
            for col in 0..2 {
                assert_eq!(
                    strided_bytes[row + col * 3],
                    contiguous.bytes[row * 2 + col],
                    "strided output disagrees with the in-place one at ({row}, {col})"
                );
            }
        }
    }

    /// A batched call writes each batch at its own offset. In place there is no
    /// running `Vec::len` to lean on, so an off-by-one in the offset arithmetic
    /// would scribble batches over each other -- which a single-batch test
    /// cannot see.
    #[test]
    fn a_batched_call_lands_every_batch_at_its_own_offset_in_place() {
        let a_values: Vec<u8> = (0..3 * 2 * 4).map(|i| ((i * 7 + 1) % 251) as u8).collect();
        let a = Owned::u8(&[3, 2, 4], &a_values);
        let a_scale = Owned::f32(&[], &[0.5]);
        let a_zero = Owned::u8(&[], &[8]);
        let b_values: Vec<u8> = (0..3 * 4 * 5).map(|i| ((i * 13 + 5) % 251) as u8).collect();
        let b = Owned::u8(&[3, 4, 5], &b_values);
        let b_scale = Owned::f32(&[], &[0.25]);
        let b_zero = Owned::u8(&[], &[7]);
        let y_scale = Owned::f32(&[], &[0.125]);
        let y_zero = Owned::u8(&[], &[100]);
        let batched = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Uint8,
            &[3, 2, 5],
        );

        // Each batch computed on its own must equal that batch's slice.
        for batch in 0..3 {
            let a_slice = Owned::u8(&[2, 4], &a_values[batch * 8..batch * 8 + 8]);
            let b_slice = Owned::u8(&[4, 5], &b_values[batch * 20..batch * 20 + 20]);
            let single = execute(
                [
                    &a_slice, &a_scale, &a_zero, &b_slice, &b_scale, &b_zero, &y_scale, &y_zero,
                ],
                DataType::Uint8,
                &[2, 5],
            );
            assert_eq!(
                &batched.bytes[batch * 10..batch * 10 + 10],
                &single.bytes[..],
                "batch {batch} landed at the wrong offset"
            );
        }
    }

    fn output_values(output: &Owned) -> Vec<i64> {
        match output.dtype {
            DataType::Int8 => output
                .bytes
                .iter()
                .map(|&value| i64::from(value as i8))
                .collect(),
            DataType::Uint8 => output.bytes.iter().map(|&value| i64::from(value)).collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn qlinear_matmul_uint8_per_tensor_matches_dequant_matmul_requant_reference() {
        let a = Owned::u8(&[2, 3], &[130, 125, 140, 120, 135, 128]);
        let a_scale = Owned::f32(&[], &[0.25]);
        let a_zero = Owned::u8(&[], &[128]);
        let b = Owned::u8(&[3, 2], &[131, 126, 120, 140, 128, 130]);
        let b_scale = Owned::f32(&[], &[0.5]);
        let b_zero = Owned::u8(&[], &[128]);
        let y_scale = Owned::f32(&[], &[0.125]);
        let y_zero = Owned::u8(&[], &[127]);
        let out = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Uint8,
            &[2, 2],
        );
        let expected = reference(Reference {
            a: &[130, 125, 140, 120, 135, 128],
            a_shape: &[2, 3],
            a_scales: &[0.25],
            a_zeros: &[128],
            b: &[131, 126, 120, 140, 128, 130],
            b_shape: &[3, 2],
            b_scales: &[0.5],
            b_zeros: &[128],
            y_scale: 0.125,
            y_zero: 127,
            output_dtype: DataType::Uint8,
        });
        assert_eq!(output_values(&out), expected);
    }

    #[test]
    fn qlinear_matmul_int8_per_column_scales_matches_reference() {
        let a = i8(&[1, 2], &[-2, 5]);
        let a_scale = Owned::f32(&[], &[0.25]);
        let a_zero = i8(&[], &[-1]);
        let b = i8(&[2, 3], &[3, -4, 7, 2, 5, -6]);
        let b_scale = Owned::f32(&[3], &[0.5, 0.25, 0.125]);
        let b_zero = i8(&[3], &[1, -2, 3]);
        let y_scale = Owned::f32(&[], &[0.25]);
        let y_zero = i8(&[], &[2]);
        let out = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Int8,
            &[1, 3],
        );
        let expected = reference(Reference {
            a: &[-2, 5],
            a_shape: &[1, 2],
            a_scales: &[0.25],
            a_zeros: &[-1],
            b: &[3, -4, 7, 2, 5, -6],
            b_shape: &[2, 3],
            b_scales: &[0.5, 0.25, 0.125],
            b_zeros: &[1, -2, 3],
            y_scale: 0.25,
            y_zero: 2,
            output_dtype: DataType::Int8,
        });
        assert_eq!(output_values(&out), expected);
    }

    #[test]
    fn qlinear_matmul_uint8_per_row_a_scales_matches_reference() {
        let a_values = [10, 14, 7, 20];
        let a = Owned::u8(&[2, 2], &a_values.map(|value| value as u8));
        let a_scale = Owned::f32(&[2], &[0.5, 0.125]);
        let a_zero = Owned::u8(&[2], &[8, 6]);
        let b_values = [3, 9, 5, 1];
        let b = Owned::u8(&[2, 2], &b_values.map(|value| value as u8));
        let b_scale = Owned::f32(&[2], &[0.25, 0.5]);
        let b_zero = Owned::u8(&[2], &[2, 4]);
        let y_scale = Owned::f32(&[], &[0.125]);
        let y_zero = Owned::u8(&[], &[100]);
        let out = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Uint8,
            &[2, 2],
        );
        let expected = reference(Reference {
            a: &a_values,
            a_shape: &[2, 2],
            a_scales: &[0.5, 0.125],
            a_zeros: &[8, 6],
            b: &b_values,
            b_shape: &[2, 2],
            b_scales: &[0.25, 0.5],
            b_zeros: &[2, 4],
            y_scale: 0.125,
            y_zero: 100,
            output_dtype: DataType::Uint8,
        });
        assert_eq!(output_values(&out), expected);
    }

    #[test]
    fn qlinear_matmul_batched_per_row_and_per_column_broadcasts_match_reference() {
        let a_values = [12, 8, 7, 15, 5, 20, 9, 4];
        let a = Owned::u8(&[2, 2, 2], &a_values.map(|value| value as u8));
        let a_scale = Owned::f32(&[2, 2, 1], &[0.5, 0.25, 0.125, 0.75]);
        let a_zero = Owned::u8(&[2, 2, 1], &[10, 8, 6, 5]);
        let b_values = [3, -4, 6, 2];
        let b = i8(&[1, 2, 2], &b_values);
        let b_scale = Owned::f32(&[1, 1, 2], &[0.5, 0.25]);
        let b_zero = i8(&[1, 1, 2], &[1, -2]);
        let y_scale = Owned::f32(&[1], &[0.125]);
        let y_zero = Owned::u8(&[1], &[120]);
        let out = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Uint8,
            &[2, 2, 2],
        );
        let a_scales = [0.5, 0.25, 0.125, 0.75];
        let a_zeros = [10, 8, 6, 5];
        let b_scales = [0.5, 0.25];
        let b_zeros = [1, -2];
        let mut expected = Vec::with_capacity(8);
        for batch in 0..2 {
            for row in 0..2 {
                for column in 0..2 {
                    let mut product = 0.0f64;
                    for inner in 0..2 {
                        let a_index = batch * 4 + row * 2 + inner;
                        let b_index = inner * 2 + column;
                        let a = f64::from(a_values[a_index] - a_zeros[batch * 2 + row])
                            * a_scales[batch * 2 + row];
                        let b = f64::from(b_values[b_index] - b_zeros[column]) * b_scales[column];
                        product += a * b;
                    }
                    expected.push(((product / 0.125).round_ties_even() as i64 + 120).clamp(0, 255));
                }
            }
        }
        assert_eq!(expected, vec![108, 108, 153, 135, 154, 134, 129, 102]);
        assert_eq!(output_values(&out), expected);
    }

    /// A *finite* combined scale can still push the product past `i64::MAX`.
    /// MLAS clamps in `f32`, where there is no such cliff; the scalar loop has
    /// to saturate to stay bit-identical instead of wrapping to the opposite
    /// end of the range (and panicking in a debug build on the way).  The
    /// per-row `a_scale` keeps this on the scalar loop, which is the path with
    /// the cliff.
    #[test]
    fn a_finite_scale_past_the_i64_range_saturates_on_the_scalar_loop() {
        let a_values = [10, 200, 7, 20];
        let b_values = [3, 9, 5, 1];
        let a = Owned::u8(&[2, 2], &a_values.map(|v| v as u8));
        let b = Owned::u8(&[2, 2], &b_values.map(|v| v as u8));
        let a_scale = Owned::f32(&[2], &[2.0e8, 2.0e8]);
        let a_zero = Owned::u8(&[2], &[8, 8]);
        let b_scale = Owned::f32(&[], &[1.0e8]);
        let b_zero = Owned::u8(&[], &[2]);
        let y_scale = Owned::f32(&[], &[1.0]);
        let y_zero = Owned::u8(&[], &[100]);
        let combined = 2.0e8f32 * 1.0e8 / 1.0;
        assert!(
            combined.is_finite() && (578.0f32 * combined) > 9.3e18,
            "the fixture must stay finite and still exceed the i64 range"
        );

        let out = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Uint8,
            &[2, 2],
        );
        let expected = reference(Reference {
            a: &a_values,
            a_shape: &[2, 2],
            a_scales: &[2.0e8, 2.0e8],
            a_zeros: &[8, 8],
            b: &b_values,
            b_shape: &[2, 2],
            b_scales: &[1.0e8],
            b_zeros: &[2],
            y_scale: 1.0,
            y_zero: 100,
            output_dtype: DataType::Uint8,
        });
        assert_eq!(expected, [255, 0, 255, 0]);
        assert_eq!(output_values(&out), expected);
    }

    #[test]
    fn qlinear_matmul_rounds_ties_to_even_and_saturates_int8() {
        let a_values = [1, 1, 1, 1];
        let a = i8(&[1, 4], &a_values);
        let a_scale = Owned::f32(&[], &[1.0]);
        let a_zero = i8(&[], &[0]);
        let b_values = [
            1, 3, 127, -128, 0, 0, 127, -128, 0, 0, 127, -128, 0, 0, 127, -128,
        ];
        let b = i8(&[4, 4], &b_values);
        let b_scale = Owned::f32(&[], &[1.0]);
        let b_zero = i8(&[], &[0]);
        let y_scale = Owned::f32(&[], &[2.0]);
        let y_zero = i8(&[], &[0]);
        let out = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Int8,
            &[1, 4],
        );
        let expected = reference(Reference {
            a: &a_values.map(i32::from),
            a_shape: &[1, 4],
            a_scales: &[1.0],
            a_zeros: &[0],
            b: &b_values.map(i32::from),
            b_shape: &[4, 4],
            b_scales: &[1.0],
            b_zeros: &[0],
            y_scale: 2.0,
            y_zero: 0,
            output_dtype: DataType::Int8,
        });
        assert_eq!(output_values(&out), expected);
        assert_eq!(expected, vec![0, 2, 127, -128]);
    }

    #[test]
    fn qlinear_matmul_rejects_mismatched_scale_and_zero_point_shapes() {
        let a = Owned::u8(&[2, 2], &[1, 2, 3, 4]);
        let a_scale = Owned::f32(&[2], &[0.5, 0.25]);
        let a_zero = Owned::u8(&[], &[0]);
        let b = Owned::u8(&[2, 1], &[1, 1]);
        let b_scale = Owned::f32(&[], &[1.0]);
        let b_zero = Owned::u8(&[], &[0]);
        let y_scale = Owned::f32(&[], &[1.0]);
        let y_zero = Owned::u8(&[], &[0]);
        let mut out = Owned::zeros(DataType::Uint8, &[2, 1]);
        let error = QLinearMatMulKernel::default()
            .execute_prepared(
                &[
                    a.view(),
                    a_scale.view(),
                    a_zero.view(),
                    b.view(),
                    b_scale.view(),
                    b_zero.view(),
                    y_scale.view(),
                    y_zero.view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap_err();
        assert!(error.to_string().contains("shapes must match"), "{error}");
    }

    /// Transcription of the accumulation loop this change replaced, kept as the
    /// oracle for bit-identity. The shared `reference` helper sums in `f64` and
    /// so cannot answer "did we reproduce the *previous kernel* exactly", which
    /// is the property that matters once the `i32` accumulator can wrap.
    ///
    /// Mirrors the removed code: per-`(row, column)` accumulation over `k`,
    /// both zero points subtracted inside the loop, `wrapping_add`, then the
    /// unchanged scale / `round_ties_even` / clamp epilogue.
    #[allow(clippy::too_many_arguments)]
    fn previous_loop_oracle(
        a: &[i32],
        b: &[i32],
        m: usize,
        k: usize,
        n: usize,
        a_scales: &[f32],
        a_zeros: &[i32],
        b_scales: &[f32],
        b_zeros: &[i32],
        y_scale: f32,
        y_zero: i32,
        output_dtype: DataType,
    ) -> Vec<i64> {
        let pick = |values: &[f32], index: usize| values[if values.len() > 1 { index } else { 0 }];
        let pick_zero =
            |values: &[i32], index: usize| values[if values.len() > 1 { index } else { 0 }];
        let mut out = Vec::with_capacity(m * n);
        for row in 0..m {
            for column in 0..n {
                let a_scale = pick(a_scales, row);
                let a_zero_point = pick_zero(a_zeros, row);
                let b_scale = pick(b_scales, column);
                let b_zero_point = pick_zero(b_zeros, column);
                let mut accumulated = 0i32;
                for inner in 0..k {
                    let av = a[row * k + inner] - a_zero_point;
                    let bv = b[inner * n + column] - b_zero_point;
                    accumulated = accumulated.wrapping_add(av * bv);
                }
                let scale = a_scale * b_scale / y_scale;
                let value =
                    (accumulated as f32 * scale).round_ties_even() as i64 + i64::from(y_zero);
                out.push(match output_dtype {
                    DataType::Int8 => value.clamp(i8::MIN as i64, i8::MAX as i64),
                    DataType::Uint8 => value.clamp(0, u8::MAX as i64),
                    _ => unreachable!(),
                });
            }
        }
        out
    }

    /// The reordered accumulation must be **bit**-identical to the loop it
    /// replaces, not merely close: `QLinearMatMul` output is integer, so a
    /// one-LSB difference is a wrong answer.
    ///
    /// The rewrite lifts the zero points out of the inner loop using
    ///   sum_k (a_k - az) * (b_kn - bz_n)
    ///     = sum_k (a_k - az) * b_kn  -  bz_n * sum_k (a_k - az)
    /// which is an identity over the integers, so under wrapping arithmetic
    /// (arithmetic mod 2^32) both sides reduce to the same `i32`.
    ///
    /// Compared against a transcription of the previous loop over shapes that
    /// miss every tile boundary, both dtypes, and per-tensor as well as
    /// per-axis (per-row `A`, per-column `B`) quantization. Overflow of the
    /// accumulator is covered separately by
    /// `qlinear_matmul_overflowing_accumulator_matches_the_previous_loop`,
    /// which needs a much larger `K` than is practical to sweep here.
    /// The MLAS route `continue`s out of the batch loop before the fallback's
    /// index bookkeeping, so a multi-batch model exercises an advancement path
    /// no per-tensor test reached: every other batched case uses per-row `a`
    /// quantization and therefore stays on the fallback.
    #[test]
    fn qlinear_matmul_batched_per_tensor_uint8_matches_reference() {
        let (batches, m, k, n) = (3usize, 2usize, 4usize, 3usize);
        let a_values: Vec<i32> = (0..batches * m * k)
            .map(|index| ((index * 37 + 11) % 200 + 8) as i32)
            .collect();
        let b_values: Vec<i32> = (0..batches * k * n)
            .map(|index| ((index * 53 + 5) % 200 + 12) as i32)
            .collect();
        let a = Owned::u8(
            &[batches, m, k],
            &a_values.iter().map(|&v| v as u8).collect::<Vec<_>>(),
        );
        let b = Owned::u8(
            &[batches, k, n],
            &b_values.iter().map(|&v| v as u8).collect::<Vec<_>>(),
        );
        let a_scale = Owned::f32(&[], &[0.03]);
        let a_zero = Owned::u8(&[], &[100]);
        let b_scale = Owned::f32(&[], &[0.02]);
        let b_zero = Owned::u8(&[], &[110]);
        let y_scale = Owned::f32(&[], &[0.25]);
        let y_zero = Owned::u8(&[], &[128]);
        let out = execute(
            [
                &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
            ],
            DataType::Uint8,
            &[batches, m, n],
        );

        let mut expected = Vec::with_capacity(batches * m * n);
        for batch in 0..batches {
            for row in 0..m {
                for column in 0..n {
                    let mut product = 0.0f64;
                    for inner in 0..k {
                        let a = f64::from(a_values[batch * m * k + row * k + inner] - 100) * 0.03;
                        let b =
                            f64::from(b_values[batch * k * n + inner * n + column] - 110) * 0.02;
                        product += a * b;
                    }
                    expected.push(((product / 0.25).round_ties_even() as i64 + 128).clamp(0, 255));
                }
            }
        }
        assert_eq!(output_values(&out), expected);
        assert_eq!(expected.len(), batches * m * n);
    }

    #[test]
    fn qlinear_matmul_reordered_accumulation_is_bit_identical() {
        for &(m, k, n) in &[
            (1usize, 1usize, 1usize),
            (1, 37, 65),
            (3, 64, 16),
            (5, 129, 33),
            // Above `PARALLEL_MIN_WORK`, so `requantize_rows` forks. The
            // parallel and serial row walks must agree bit for bit.
            (96, 40, 900),
            // `m <= 4` *and* above `PARALLEL_MIN_WORK`, so the pack-free
            // kernel's column split runs and its products then flow through
            // the forked `requantize_rows`. Without this the fused-parallel
            // path was only ever checked at the kernel level, never end to
            // end through requantization.
            (4, 1029, 1100),
        ] {
            for per_axis in [false, true] {
                // --- Uint8 ---
                let a_u8: Vec<u8> = (0..m * k).map(|i| ((i * 37 + 11) % 256) as u8).collect();
                let b_u8: Vec<u8> = (0..k * n).map(|i| ((i * 91 + 7) % 256) as u8).collect();
                let (a_scales, a_zeros): (Vec<f32>, Vec<i32>) = if per_axis {
                    (
                        (0..m).map(|i| 0.02 + i as f32 * 0.003).collect(),
                        (0..m).map(|i| ((i * 13) % 256) as i32).collect(),
                    )
                } else {
                    (vec![0.02], vec![128])
                };
                let (b_scales, b_zeros): (Vec<f32>, Vec<i32>) = if per_axis {
                    (
                        (0..n).map(|i| 0.01 + i as f32 * 0.002).collect(),
                        (0..n).map(|i| ((i * 29 + 3) % 256) as i32).collect(),
                    )
                } else {
                    (vec![0.01], vec![127])
                };
                let axis_shape = |len: usize| if len > 1 { vec![len] } else { Vec::new() };
                let output = execute(
                    [
                        &Owned::u8(&[m, k], &a_u8),
                        &Owned::f32(&axis_shape(a_scales.len()), &a_scales),
                        &Owned::u8(
                            &axis_shape(a_zeros.len()),
                            &a_zeros.iter().map(|&z| z as u8).collect::<Vec<_>>(),
                        ),
                        &Owned::u8(&[k, n], &b_u8),
                        &Owned::f32(&axis_shape(b_scales.len()), &b_scales),
                        &Owned::u8(
                            &axis_shape(b_zeros.len()),
                            &b_zeros.iter().map(|&z| z as u8).collect::<Vec<_>>(),
                        ),
                        &Owned::f32(&[], &[0.05]),
                        &Owned::u8(&[], &[120]),
                    ],
                    DataType::Uint8,
                    &[m, n],
                );
                let a_i32: Vec<i32> = a_u8.iter().map(|&v| i32::from(v)).collect();
                let b_i32: Vec<i32> = b_u8.iter().map(|&v| i32::from(v)).collect();
                assert_eq!(
                    output_values(&output),
                    previous_loop_oracle(
                        &a_i32,
                        &b_i32,
                        m,
                        k,
                        n,
                        &a_scales,
                        &a_zeros,
                        &b_scales,
                        &b_zeros,
                        0.05,
                        120,
                        DataType::Uint8
                    ),
                    "u8 m={m} k={k} n={n} per_axis={per_axis}"
                );

                // --- Int8 ---
                let a_i8: Vec<i8> = (0..m * k)
                    .map(|i| (((i * 37 + 11) % 256) as i32 - 128) as i8)
                    .collect();
                let b_i8: Vec<i8> = (0..k * n)
                    .map(|i| (((i * 91 + 7) % 256) as i32 - 128) as i8)
                    .collect();
                let (a_scales_i, a_zeros_i): (Vec<f32>, Vec<i32>) = if per_axis {
                    (
                        (0..m).map(|i| 0.02 + i as f32 * 0.003).collect(),
                        (0..m).map(|i| ((i * 13) % 256) as i32 - 128).collect(),
                    )
                } else {
                    (vec![0.02], vec![-5])
                };
                let (b_scales_i, b_zeros_i): (Vec<f32>, Vec<i32>) = if per_axis {
                    (
                        (0..n).map(|i| 0.01 + i as f32 * 0.002).collect(),
                        (0..n).map(|i| ((i * 29 + 3) % 256) as i32 - 128).collect(),
                    )
                } else {
                    (vec![0.01], vec![7])
                };
                let output = execute(
                    [
                        &i8(&[m, k], &a_i8),
                        &Owned::f32(&axis_shape(a_scales_i.len()), &a_scales_i),
                        &i8(
                            &axis_shape(a_zeros_i.len()),
                            &a_zeros_i.iter().map(|&z| z as i8).collect::<Vec<_>>(),
                        ),
                        &i8(&[k, n], &b_i8),
                        &Owned::f32(&axis_shape(b_scales_i.len()), &b_scales_i),
                        &i8(
                            &axis_shape(b_zeros_i.len()),
                            &b_zeros_i.iter().map(|&z| z as i8).collect::<Vec<_>>(),
                        ),
                        &Owned::f32(&[], &[0.05]),
                        &i8(&[], &[-3]),
                    ],
                    DataType::Int8,
                    &[m, n],
                );
                let a_i32: Vec<i32> = a_i8.iter().map(|&v| i32::from(v)).collect();
                let b_i32: Vec<i32> = b_i8.iter().map(|&v| i32::from(v)).collect();
                assert_eq!(
                    output_values(&output),
                    previous_loop_oracle(
                        &a_i32,
                        &b_i32,
                        m,
                        k,
                        n,
                        &a_scales_i,
                        &a_zeros_i,
                        &b_scales_i,
                        &b_zeros_i,
                        0.05,
                        -3,
                        DataType::Int8
                    ),
                    "i8 m={m} k={k} n={n} per_axis={per_axis}"
                );
            }
        }
    }

    /// `N == 0` produces an empty output. `par_chunks_mut(0)` and
    /// `chunks_exact(0)` both panic, so the kernel has to skip the batch
    /// outright -- the previous `for column in 0..0` loop degenerated
    /// harmlessly and this must keep doing so.
    #[test]
    fn qlinear_matmul_zero_width_output_is_empty_not_a_panic() {
        let out = execute(
            [
                &Owned::u8(&[2, 3], &[1, 2, 3, 4, 5, 6]),
                &Owned::f32(&[], &[0.5]),
                &Owned::u8(&[], &[3]),
                &Owned::u8(&[3, 0], &[]),
                &Owned::f32(&[], &[0.25]),
                &Owned::u8(&[], &[2]),
                &Owned::f32(&[], &[0.125]),
                &Owned::u8(&[], &[10]),
            ],
            DataType::Uint8,
            &[2, 0],
        );
        assert!(output_values(&out).is_empty());
    }

    /// `K` large enough that the `i32` accumulator wraps.
    ///
    /// The removed loop accumulated with `wrapping_add`, so on overflow its
    /// answer is defined but not the mathematical dot product -- the shared
    /// `reference` helper here sums in `f64` and legitimately disagrees. What
    /// must hold is that the rewrite reproduces the *old kernel* exactly,
    /// because the zero-point identity it relies on is only valid modulo 2^32.
    /// So this compares against a transcription of the old inner loop.
    #[test]
    fn qlinear_matmul_overflowing_accumulator_matches_the_previous_loop() {
        let (m, k, n) = (2usize, 40_000usize, 3usize);
        let a_values: Vec<u8> = (0..m * k)
            .map(|i| if i % 3 == 0 { 255 } else { 254 })
            .collect();
        let b_values: Vec<u8> = (0..k * n)
            .map(|i| if i % 5 == 0 { 255 } else { 253 })
            .collect();
        let (a_zero, b_zero) = (17i32, 250i32);
        let (a_scale, b_scale, y_scale, y_zero) = (1.0f32, 1.0f32, 1.0e6f32, 40i32);

        let output = execute(
            [
                &Owned::u8(&[m, k], &a_values),
                &Owned::f32(&[], &[a_scale]),
                &Owned::u8(&[], &[a_zero as u8]),
                &Owned::u8(&[k, n], &b_values),
                &Owned::f32(&[], &[b_scale]),
                &Owned::u8(&[], &[b_zero as u8]),
                &Owned::f32(&[], &[y_scale]),
                &Owned::u8(&[], &[y_zero as u8]),
            ],
            DataType::Uint8,
            &[m, n],
        );

        // The zero-point correction term this rewrite introduces is
        // `a_sum * b_zero_point`, and the test is only meaningful if that term
        // actually leaves `i32`.
        let a_sum: i64 = (0..k)
            .map(|inner| i64::from(a_values[inner]) - i64::from(a_zero))
            .sum();
        assert!(
            a_sum * i64::from(b_zero) > i64::from(i32::MAX),
            "test data no longer overflows the correction term ({})",
            a_sum * i64::from(b_zero)
        );

        // Transcription of the loop this change replaced.
        let mut expected = Vec::with_capacity(m * n);
        for row in 0..m {
            for column in 0..n {
                let mut accumulated = 0i32;
                for inner in 0..k {
                    let av = i32::from(a_values[row * k + inner]) - a_zero;
                    let bv = i32::from(b_values[inner * n + column]) - b_zero;
                    accumulated = accumulated.wrapping_add(av * bv);
                }
                let scale = a_scale * b_scale / y_scale;
                let value =
                    (accumulated as f32 * scale).round_ties_even() as i64 + i64::from(y_zero);
                expected.push(value.clamp(0, i64::from(u8::MAX)));
            }
        }
        assert_eq!(
            output_values(&output),
            expected,
            "the zero-point identity did not survive i32 overflow"
        );
    }

    /// Row parallelism must not make the result depend on the thread count:
    /// each output row is accumulated by exactly one worker, so repeated runs
    /// -- and runs under a narrower pool -- have to agree exactly.
    #[test]
    fn qlinear_matmul_is_deterministic_across_repeated_runs() {
        let (m, k, n) = (9usize, 71usize, 23usize);
        let a_values: Vec<u8> = (0..m * k).map(|i| ((i * 53 + 3) % 256) as u8).collect();
        let b_values: Vec<u8> = (0..k * n).map(|i| ((i * 17 + 29) % 256) as u8).collect();
        let a = Owned::u8(&[m, k], &a_values);
        let b = Owned::u8(&[k, n], &b_values);
        let a_scale = Owned::f32(&[], &[0.03]);
        let a_zero = Owned::u8(&[], &[130]);
        let b_scale = Owned::f32(&[], &[0.007]);
        let b_zero = Owned::u8(&[], &[110]);
        let y_scale = Owned::f32(&[], &[0.04]);
        let y_zero = Owned::u8(&[], &[100]);
        let inputs = [
            &a, &a_scale, &a_zero, &b, &b_scale, &b_zero, &y_scale, &y_zero,
        ];

        let first = output_values(&execute(inputs, DataType::Uint8, &[m, n]));
        for round in 1..4 {
            let again = output_values(&execute(inputs, DataType::Uint8, &[m, n]));
            assert_eq!(first, again, "round {round} disagreed with the first run");
        }

        // Vary the pool width so the row partition genuinely changes. Row
        // accumulation is sequential and integer, so the answer must not depend
        // on how many workers split the rows -- including the serial path the
        // single-thread pool takes.
        for threads in [1usize, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let under_pool =
                pool.install(|| output_values(&execute(inputs, DataType::Uint8, &[m, n])));
            assert_eq!(
                first, under_pool,
                "a {threads}-thread pool produced a different result"
            );
        }
    }

    #[test]
    fn qlinear_matmul_accepts_uninitialized_direct_and_strided_output_buffers() {
        use onnx_runtime_ep_api::DevicePtr;
        use std::mem::MaybeUninit;

        let a_vals = [10u8, 14, 7, 20, 3, 11];
        let b_vals = [3u8, 9, 5, 1];
        let a_scale = [0.5f32];
        let a_zero = [8u8];
        let b_scale = [0.25f32, 0.5];
        let b_zero = [2u8, 4];
        let y_scale = [0.125f32];
        let y_zero = [100u8];

        let a_shape = [3usize, 2];
        let a_strides = [2i64, 1];
        let b_shape = [2usize, 2];
        let b_strides = [2i64, 1];
        let s_shape: [usize; 0] = [];
        let s_strides: [i64; 0] = [];
        let c_shape = [2usize];
        let c_strides = [1i64];

        let inputs = [
            TensorView::new(
                DevicePtr(a_vals.as_ptr().cast()),
                DataType::Uint8,
                &a_shape,
                &a_strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(a_scale.as_ptr().cast()),
                DataType::Float32,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(a_zero.as_ptr().cast()),
                DataType::Uint8,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(b_vals.as_ptr().cast()),
                DataType::Uint8,
                &b_shape,
                &b_strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(b_scale.as_ptr().cast()),
                DataType::Float32,
                &c_shape,
                &c_strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(b_zero.as_ptr().cast()),
                DataType::Uint8,
                &c_shape,
                &c_strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(y_scale.as_ptr().cast()),
                DataType::Float32,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(y_zero.as_ptr().cast()),
                DataType::Uint8,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            ),
        ];

        // 1. Direct contiguous write into genuinely uninitialized `MaybeUninit<u8>`.
        let mut direct_uninit = vec![MaybeUninit::<u8>::uninit(); 6];
        let out_shape = [3usize, 2];
        let out_strides = [2i64, 1];
        let out_direct = TensorMut::new(
            DevicePtrMut(direct_uninit.as_mut_ptr().cast()),
            DataType::Uint8,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        QLinearMatMulKernel::default()
            .execute_prepared(&inputs, &mut [out_direct])
            .unwrap();
        let got_direct: Vec<u8> = direct_uninit
            .into_iter()
            .map(|b| unsafe { b.assume_init() })
            .collect();

        // 2. Staged strided write into genuinely uninitialized `MaybeUninit<u8>`.
        let mut strided_uninit = vec![MaybeUninit::<u8>::uninit(); 6];
        let col_strides = [1i64, 3];
        let out_strided = TensorMut::new(
            DevicePtrMut(strided_uninit.as_mut_ptr().cast()),
            DataType::Uint8,
            &out_shape,
            &col_strides,
            DeviceId::cpu(),
        );
        QLinearMatMulKernel::default()
            .execute_prepared(&inputs, &mut [out_strided])
            .unwrap();
        let got_strided: Vec<u8> = strided_uninit
            .into_iter()
            .map(|b| unsafe { b.assume_init() })
            .collect();

        for row in 0..3 {
            for col in 0..2 {
                assert_eq!(got_strided[row + col * 3], got_direct[row * 2 + col]);
            }
        }
    }
}
