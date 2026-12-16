//! `LayerNormalization`: normalize f32 `X` over the axes from `axis` onward,
//! then scale and shift (`docs/architecture/ORT2.md` §4.4).
//!
//! `Y = (X - mean) / sqrt(var + epsilon) * Scale + B`, where `mean`/`var` are
//! the population statistics over the normalized axes. The optional `Mean` and
//! `InvStdDev` outputs are filled when the caller provides those output slots.

use crate::dtype::{
    output_direct_write_eligible, slice_byte_range, to_dense_f32_widen, validate_f32_widen_input,
    write_dense_f32_narrow,
};
use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspacePreparation, WorkspaceView,
};
use onnx_runtime_ir::{DataType, Node};
use std::mem::MaybeUninit;

use super::check_arity;
use super::typed_workspace::TypedWorkspace;

/// Element threshold above which multi-group LayerNorm fans out across
/// `task_runtime`, matching `RmsNormKernel` and `SoftmaxKernel`.
const MIN_PARALLEL_LAYERNORM_ELEMENTS: usize = 16 * 1024;

#[derive(Clone, Copy)]
enum LayerNormKind {
    Standard,
    Skip,
}

impl LayerNormKind {
    fn op(self) -> &'static str {
        match self {
            Self::Standard => "LayerNormalization",
            Self::Skip => "SkipLayerNormalization",
        }
    }
    fn is_skip(self) -> bool {
        matches!(self, Self::Skip)
    }
}

pub struct LayerNormKernel {
    axis: i64,
    epsilon: f32,
    kind: LayerNormKind,
}

pub struct LayerNormFactory;
impl KernelFactory for LayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        if let Some(attribute) = node.attr("stash_type")
            && attribute.as_int() != Some(1)
        {
            return Err(EpError::KernelFailed(format!(
                "LayerNormalization: stash_type {attribute:?} is unsupported by this kernel; use FLOAT stash_type=1 or select an EP that implements the requested accumulation precision"
            )));
        }
        Ok(Box::new(LayerNormKernel {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1),
            epsilon: node
                .attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5),
            kind: LayerNormKind::Standard,
        }))
    }
}

/// The dense coefficient walk follows from broadcast geometry, never values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AffineLayout {
    Normalized,
    Scalar,
    Broadcast,
}

impl AffineLayout {
    fn prepare(
        op: &str,
        slot: usize,
        parameter: &[usize],
        signal: &[usize],
        axis: usize,
    ) -> Result<Self> {
        if !onnx_runtime_ir::gemm::bias_broadcasts(parameter, signal, |&dim| Some(dim)) {
            return Err(EpError::KernelFailed(format!(
                "{op}: affine input {slot} shape {parameter:?} cannot broadcast into X {signal:?}; use a right-aligned shape with equal or singleton dimensions"
            )));
        }
        // Leading unit dimensions do not change a contiguous row's coefficients.
        // Shape equality is required: equal element counts can vary by group.
        if parameter
            .iter()
            .skip_while(|&&d| d == 1)
            .eq(signal[axis..].iter().skip_while(|&&d| d == 1))
        {
            Ok(Self::Normalized)
        } else if parameter.iter().all(|&d| d == 1) {
            Ok(Self::Scalar)
        } else {
            Ok(Self::Broadcast)
        }
    }

    #[inline]
    fn value(
        self,
        values: &[f32],
        parameter: &[usize],
        signal: &[usize],
        local: usize,
        flat: usize,
    ) -> f32 {
        match self {
            Self::Normalized => values[local],
            Self::Scalar => values[0],
            Self::Broadcast => {
                // Only called for a nonempty X: every divisor is positive.
                // Geometry already checked both dense suffix-stride products.
                let mut remaining = flat;
                let mut stride = 1usize;
                let mut index = 0usize;
                let offset = signal.len() - parameter.len();
                for d in (0..parameter.len()).rev() {
                    let coordinate = remaining % signal[offset + d];
                    remaining /= signal[offset + d];
                    if parameter[d] != 1 {
                        index += coordinate * stride;
                    }
                    stride *= parameter[d];
                }
                values[index]
            }
        }
    }
}

struct LayerNormGeometry {
    norm_size: usize,
    groups: usize,
    count: usize,
    scale_slot: usize,
    bias_slot: usize,
    writes: [bool; 4],
    affine: [AffineLayout; 2],
    workspace: TypedWorkspace<f32, 4>,
}

impl LayerNormKernel {
    pub(super) fn skip(epsilon: f32) -> Self {
        Self {
            axis: -1,
            epsilon,
            kind: LayerNormKind::Skip,
        }
    }

    fn geometry(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<LayerNormGeometry> {
        let op = self.kind.op();
        let skip = self.kind.is_skip();
        let (min_inputs, max_inputs) = if skip { (3, 5) } else { (2, 3) };
        if !(min_inputs..=max_inputs).contains(&inputs.len())
            || inputs[..min_inputs.min(inputs.len())]
                .iter()
                .any(|input| !input.present)
        {
            return Err(EpError::KernelFailed(format!(
                "{op}: expected {min_inputs} to {max_inputs} input slots with required inputs present, got {}; bind X, scale and required skip inputs",
                inputs.len()
            )));
        }
        let shape = inputs[0].shape;
        let rank = shape.len();
        let axis = if self.axis < 0 {
            self.axis.checked_add(rank as i64)
        } else {
            Some(self.axis)
        };
        let axis = axis
            .filter(|&axis| axis >= 0 && (axis as usize) < rank)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{op}: axis {} is out of range for rank {rank}; use an axis in [-rank, rank-1]",
                    self.axis
                ))
            })? as usize;
        let product = |dims: &[usize], name: &str| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "{op}: {name} dimensions {dims:?} overflow; reduce the tensor shape"
                    ))
                })
        };
        let norm_size = product(&shape[axis..], "normalization")?;
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "{op}: empty normalization axis; use a nonzero normalized width"
            )));
        }
        let groups = product(&shape[..axis], "group")?;
        let count = groups.checked_mul(norm_size).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: X shape {shape:?} overflows element count; reduce the tensor shape"
            ))
        })?;
        let scale_slot = if skip { 2 } else { 1 };
        let bias_slot = scale_slot + 1;
        let mut affine = [AffineLayout::Normalized; 2];
        for (i, input) in inputs.iter().enumerate().filter(|(_, input)| input.present) {
            if !super::FLOAT_DTYPES.contains(&input.dtype)
                || (skip
                    && (!matches!(
                        input.dtype,
                        DataType::Float16 | DataType::BFloat16 | DataType::Float32
                    ) || input.dtype != inputs[0].dtype))
            {
                return Err(EpError::KernelFailed(format!(
                    "{op}: input {i} dtype {:?} is invalid; use floating inputs, and match all Skip inputs to activation dtype {:?} (Float16/BFloat16/Float32)",
                    input.dtype, inputs[0].dtype
                )));
            }
            // Validate all suffix stride products even when an outer zero hides total size.
            let mut stride = 1usize;
            for &dim in input.shape.iter().rev() {
                stride = stride.checked_mul(dim).ok_or_else(|| EpError::KernelFailed(format!("{op}: input {i} shape {:?} overflows contiguous strides; reduce the tensor shape", input.shape)))?;
            }
            if skip && i == 1 {
                if input.shape != shape {
                    return Err(EpError::KernelFailed(format!(
                        "{op}: skip shape {:?} must have the same shape as X {shape:?}",
                        input.shape
                    )));
                }
            } else if i >= scale_slot {
                let n = product(input.shape, "parameter")?;
                if skip && n != norm_size {
                    return Err(EpError::KernelFailed(format!(
                        "{op}: input {i} parameter has {n} elements, expected {norm_size} for normalized axes {axis}..{rank}; provide a complete normalized parameter"
                    )));
                }
                if !skip {
                    affine[i - scale_slot] =
                        AffineLayout::prepare(op, i, input.shape, shape, axis)?;
                }
            }
        }
        let max_outputs = if skip { 4 } else { 3 };
        if outputs.len() > max_outputs {
            return Err(EpError::KernelFailed(format!(
                "{op}: expected at most {max_outputs} output slots, got {}",
                outputs.len()
            )));
        }
        let mut writes = [false; 4];
        for (i, output) in outputs.iter().enumerate() {
            let (dtype, output_shape) = match output {
                OutputMetadata::Absent if i > 0 => continue,
                OutputMetadata::Absent => {
                    return Err(EpError::KernelFailed(format!(
                        "{op}: required output 0 is absent; bind the normalized output"
                    )));
                }
                OutputMetadata::Unresolved { dtype } => (*dtype, None),
                OutputMetadata::Tensor { dtype, shape } => (*dtype, Some(shape.as_ref())),
            };
            let stats = i == 1 || i == 2;
            let valid_dtype = if skip {
                dtype == inputs[0].dtype || (stats && dtype == DataType::Float32)
            } else {
                super::FLOAT_DTYPES.contains(&dtype)
            };
            if !valid_dtype {
                let expected = if skip && stats {
                    format!("Float32 or {:?}", inputs[0].dtype)
                } else if skip {
                    format!("{:?}", inputs[0].dtype)
                } else {
                    "a floating dtype".into()
                };
                return Err(EpError::KernelFailed(format!(
                    "{op}: output {i} must have dtype {expected}, got {dtype:?}"
                )));
            }
            if let Some(out) = output_shape
                && (out.len() != rank
                    || out.iter().enumerate().any(|(d, &extent)| {
                        extent != if stats && d >= axis { 1 } else { shape[d] }
                    }))
            {
                return Err(EpError::KernelFailed(format!(
                    "{op}: output {i} shape {out:?} must match {} of X {shape:?} for axis {axis}",
                    if stats {
                        "the reduced shape"
                    } else {
                        "the shape"
                    }
                )));
            }

            writes[i] = true;
        }
        let workspace = TypedWorkspace::<f32, _>::new(
            op,
            [
                ("Y staging", count),
                ("mean", if writes[1] { groups } else { 0 }),
                (
                    "inverse standard deviation",
                    if writes[2] { groups } else { 0 },
                ),
                ("residual sum", if skip { count } else { 0 }),
            ],
        )?;
        Ok(LayerNormGeometry {
            norm_size,
            groups,
            count,
            scale_slot,
            bias_slot,
            writes,
            affine,
            workspace,
        })
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let op = self.kind.op();
        let skip_mode = self.kind.is_skip();
        check_arity(
            op,
            inputs,
            outputs,
            if skip_mode { 3 } else { 2 },
            if skip_mode { 5 } else { 3 },
            1,
        )?;
        if outputs.len() > 4 {
            return Err(EpError::KernelFailed(format!(
                "{op}: at most four output slots are supported; got {}",
                outputs.len()
            )));
        }
        let metadata = std::array::from_fn::<_, 5, _>(|i| {
            inputs.get(i).map_or(
                TensorMetadata::new(DataType::Undefined, &[], false),
                |input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()),
            )
        });
        let output_metadata = std::array::from_fn::<_, 4, _>(|i| {
            outputs
                .get(i)
                .map_or(OutputMetadata::Absent, OutputMetadata::from_view)
        });
        let geometry =
            self.geometry(&metadata[..inputs.len()], &output_metadata[..outputs.len()])?;
        for (index, input) in inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| !input.is_absent())
        {
            validate_f32_widen_input(op,input).map_err(|error| EpError::KernelFailed(format!("{op}: input {index} view is invalid: {error}; bind a valid floating Host-accessible input")))?;
        }
        for (index, output) in outputs
            .iter()
            .enumerate()
            .filter(|(_, output)| !output.is_absent())
        {
            output.validate().map_err(|error| EpError::KernelFailed(format!("{op}: output {index} view is invalid: {error}; bind a valid floating Host-accessible output")))?;
            if !output.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "{op}: output {index} on {:?} is not Host-accessible; explicitly transfer it before CPU execution",
                    output.device
                )));
            }
        }
        if !skip_mode {
            crate::trace::record_kernel_metrics(inputs, outputs, || {
                (geometry.count as u64)
                    .saturating_mul(7)
                    .saturating_add((geometry.groups as u64).saturating_mul(5))
                    .saturating_add(
                        if metadata
                            .get(geometry.bias_slot)
                            .is_some_and(|input| input.present)
                        {
                            geometry.count as u64
                        } else {
                            0
                        },
                    )
            });
        }
        // Validate workspace geometry up front before reading inputs or touching outputs.
        geometry.workspace.validate_binding(workspace)?;
        if geometry.count == 0 {
            return Ok(());
        }

        let x = to_dense_f32_widen(op, &inputs[0])?;
        let scale = to_dense_f32_widen(op, &inputs[geometry.scale_slot])?;
        let beta = inputs
            .get(geometry.bias_slot)
            .filter(|input| !input.is_absent())
            .map(|input| to_dense_f32_widen(op, input))
            .transpose()?;

        // Zero-copy direct-write fast path for standard LayerNormalization when
        // no statistics outputs are requested and `outputs[0]` is a contiguous,
        // aligned Float32 buffer disjoint from all read inputs. Writes through
        // `MaybeUninit<f32>` so uninitialized `HostAllocator` buffers are sound.
        if !skip_mode && !geometry.writes[1] && !geometry.writes[2] {
            let mut read_ranges = [0..0, 0..0, 0..0];
            read_ranges[0] = slice_byte_range(&x);
            read_ranges[1] = slice_byte_range(&scale);
            let range_count = if let Some(b) = beta.as_deref() {
                read_ranges[2] = slice_byte_range(b);
                3
            } else {
                2
            };
            if output_direct_write_eligible(
                &outputs[0],
                geometry.count,
                &read_ranges[..range_count],
            ) {
                // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                // contiguous, aligned, host-accessible Float32 buffer of
                // `geometry.count` elements disjoint from `x`, `scale`, and `beta`.
                // Treating it as `&mut [MaybeUninit<f32>]` avoids forming `&mut [f32]`
                // over potentially uninitialized `HostAllocator` memory.
                let y_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        outputs[0].data_ptr_mut::<MaybeUninit<f32>>(),
                        geometry.count,
                    )
                };
                run_layer_norm_uninit(
                    &geometry,
                    self.epsilon,
                    &x,
                    &scale,
                    beta.as_deref(),
                    inputs[0].shape,
                    inputs[geometry.scale_slot].shape,
                    inputs
                        .get(geometry.bias_slot)
                        .map_or(&[][..], |input| input.shape),
                    y_out,
                );
                return Ok(());
            }
        }

        let skip = if skip_mode {
            Some(to_dense_f32_widen(op, &inputs[1])?)
        } else {
            None
        };
        let bias = if skip_mode {
            inputs
                .get(4)
                .filter(|input| !input.is_absent())
                .map(|input| to_dense_f32_widen(op, input))
                .transpose()?
        } else {
            None
        };

        // SAFETY: synchronous CPU execution owns exclusive live Host backing;
        // the shared descriptor validates and initializes disjoint regions.
        unsafe {
            geometry
                .workspace
                .with_buffers(workspace, |[y, means, invs, sum]| {
                    let parallel_no_stats = !geometry.writes[1]
                        && !geometry.writes[2]
                        && geometry.groups > 1
                        && geometry.count >= MIN_PARALLEL_LAYERNORM_ELEMENTS;
                    if let Some(skip) = skip.as_deref() {
                        if parallel_no_stats {
                            let norm_size = geometry.norm_size;
                            let min_groups = MIN_PARALLEL_LAYERNORM_ELEMENTS
                                .div_ceil(norm_size.max(1))
                                .max(1);
                            let bias_ref = bias.as_deref();
                            crate::task_runtime::chunks_mut(
                                sum,
                                norm_size,
                                min_groups,
                                |g, sum_row| {
                                    let base = g * norm_size;
                                    simd_row::assemble_skip_row(
                                        &x[base..base + norm_size],
                                        &skip[base..base + norm_size],
                                        bias_ref,
                                        sum_row,
                                    );
                                },
                            );
                            run_layer_norm_f32(
                                &geometry,
                                self.epsilon,
                                sum,
                                &scale,
                                beta.as_deref(),
                                inputs[0].shape,
                                inputs[geometry.scale_slot].shape,
                                inputs
                                    .get(geometry.bias_slot)
                                    .map_or(&[][..], |input| input.shape),
                                [y, means, invs],
                            );
                        } else {
                            // L1-resident row-by-row SkipLayerNormalization: assemble each
                            // residual row into L1 and immediately run the exact same
                            // `row_sum` / `row_centered_sum_sq` / `normalize_affine_row_ptr`
                            // pipeline used by the parallel no-stats path so requesting
                            // optional stats never changes `Y`.
                            skip_layer_norm_normalized_serial(
                                &x,
                                skip,
                                bias.as_deref(),
                                &scale,
                                beta.as_deref(),
                                geometry.norm_size,
                                self.epsilon,
                                [y, means, invs, sum],
                            );
                        }
                    } else {
                        run_layer_norm_f32(
                            &geometry,
                            self.epsilon,
                            &x,
                            &scale,
                            beta.as_deref(),
                            inputs[0].shape,
                            inputs[geometry.scale_slot].shape,
                            inputs
                                .get(geometry.bias_slot)
                                .map_or(&[][..], |input| input.shape),
                            [y, means, invs],
                        );
                    }
                    // Finish every input read and all computations before publishing outputs.
                    write_dense_f32_narrow(op, &mut outputs[0], y)?;
                    if geometry.writes[1] {
                        write_dense_f32_narrow(op, &mut outputs[1], means)?;
                    }
                    if geometry.writes[2] {
                        write_dense_f32_narrow(op, &mut outputs[2], invs)?;
                    }
                    if geometry.writes[3] {
                        write_dense_f32_narrow(op, &mut outputs[3], sum)?;
                    }
                    Ok(())
                })
        }
    }
}

impl Kernel for LayerNormKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Ready(
            self.geometry(inputs, outputs)?.workspace.requirement(),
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

fn run_layer_norm_uninit(
    geometry: &LayerNormGeometry,
    epsilon: f32,
    x: &[f32],
    scale: &[f32],
    beta: Option<&[f32]>,
    x_shape: &[usize],
    scale_shape: &[usize],
    beta_shape: &[usize],
    y: &mut [MaybeUninit<f32>],
) {
    let norm_size = geometry.norm_size;
    let norm_f32 = norm_size as f32;
    let normalized_affine = geometry.affine == [AffineLayout::Normalized; 2];
    let parallel = geometry.groups > 1 && geometry.count >= MIN_PARALLEL_LAYERNORM_ELEMENTS;

    let process_group = |g: usize, y_group: &mut [MaybeUninit<f32>]| {
        let base = g * norm_size;
        let slice = &x[base..base + norm_size];
        let mean = simd_row::row_mean(slice, norm_f32);
        let var = simd_row::row_variance(slice, mean, norm_f32);
        let inv_std = 1.0 / (var + epsilon).sqrt();
        if normalized_affine {
            // SAFETY: `y_group` has `norm_size` writable `f32` slots and
            // `scale`/`beta` match `norm_size`.
            unsafe {
                simd_row::normalize_affine_row_ptr(
                    slice,
                    mean,
                    inv_std,
                    scale,
                    beta,
                    y_group.as_mut_ptr().cast::<f32>(),
                );
            }
        } else {
            for (e, slot) in y_group.iter_mut().enumerate() {
                let flat = base + e;
                let norm = (slice[e] - mean) * inv_std;
                let coefficient = geometry.affine[0].value(scale, scale_shape, x_shape, e, flat);
                let mut out = norm * coefficient;
                if let Some(b) = beta {
                    out += geometry.affine[1].value(b, beta_shape, x_shape, e, flat);
                }
                slot.write(out);
            }
        }
    };

    if parallel {
        let min_groups = MIN_PARALLEL_LAYERNORM_ELEMENTS
            .div_ceil(norm_size.max(1))
            .max(1);
        crate::task_runtime::chunks_mut(y, norm_size, min_groups, process_group);
    } else {
        for (g, y_group) in y.chunks_exact_mut(norm_size).enumerate() {
            process_group(g, y_group);
        }
    }
}

fn run_layer_norm_f32(
    geometry: &LayerNormGeometry,
    epsilon: f32,
    x: &[f32],
    scale: &[f32],
    beta: Option<&[f32]>,
    x_shape: &[usize],
    scale_shape: &[usize],
    beta_shape: &[usize],
    [y, means, inv_stds]: [&mut [f32]; 3],
) {
    if means.is_empty() && inv_stds.is_empty() {
        // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`, and
        // `run_layer_norm_uninit` only writes initialized `f32` values into every slot.
        let y_uninit = unsafe {
            std::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<MaybeUninit<f32>>(), y.len())
        };
        run_layer_norm_uninit(
            geometry,
            epsilon,
            x,
            scale,
            beta,
            x_shape,
            scale_shape,
            beta_shape,
            y_uninit,
        );
        return;
    }

    let norm_size = geometry.norm_size;
    let norm_f32 = norm_size as f32;
    let normalized_affine = geometry.affine == [AffineLayout::Normalized; 2];
    let mut means = means.iter_mut();
    let mut inv_stds = inv_stds.iter_mut();
    for (g, (slice, y_group)) in x
        .chunks_exact(norm_size)
        .zip(y.chunks_exact_mut(norm_size))
        .enumerate()
    {
        let mean = simd_row::row_mean(slice, norm_f32);
        let var = simd_row::row_variance(slice, mean, norm_f32);
        let inv_std = 1.0 / (var + epsilon).sqrt();
        if let Some(value) = means.next() {
            *value = mean;
        }
        if let Some(value) = inv_stds.next() {
            *value = inv_std;
        }
        if normalized_affine {
            // SAFETY: `y_group` has `norm_size` writable `f32` slots.
            unsafe {
                simd_row::normalize_affine_row_ptr(
                    slice,
                    mean,
                    inv_std,
                    scale,
                    beta,
                    y_group.as_mut_ptr(),
                );
            }
        } else {
            let base = g * norm_size;
            for (e, slot) in y_group.iter_mut().enumerate() {
                let flat = base + e;
                let norm = (slice[e] - mean) * inv_std;
                let coefficient = geometry.affine[0].value(scale, scale_shape, x_shape, e, flat);
                let mut out = norm * coefficient;
                if let Some(b) = beta {
                    out += geometry.affine[1].value(b, beta_shape, x_shape, e, flat);
                }
                *slot = out;
            }
        }
    }
}

fn skip_layer_norm_normalized_serial(
    x: &[f32],
    skip: &[f32],
    bias: Option<&[f32]>,
    scale: &[f32],
    beta: Option<&[f32]>,
    norm_size: usize,
    epsilon: f32,
    [y, means, inv_stds, sum]: [&mut [f32]; 4],
) {
    let norm_f32 = norm_size as f32;
    let mut means = means.iter_mut();
    let mut inv_stds = inv_stds.iter_mut();
    for (((x_row, skip_row), sum_row), y_row) in x
        .chunks_exact(norm_size)
        .zip(skip.chunks_exact(norm_size))
        .zip(sum.chunks_exact_mut(norm_size))
        .zip(y.chunks_exact_mut(norm_size))
    {
        simd_row::assemble_skip_row(x_row, skip_row, bias, sum_row);
        let mean = simd_row::row_mean(sum_row, norm_f32);
        let var = simd_row::row_variance(sum_row, mean, norm_f32);
        let inv_std = 1.0 / (var + epsilon).sqrt();
        if let Some(value) = means.next() {
            *value = mean;
        }
        if let Some(value) = inv_stds.next() {
            *value = inv_std;
        }
        // SAFETY: `y_row` has `norm_size` writable `f32` slots.
        unsafe {
            simd_row::normalize_affine_row_ptr(
                sum_row,
                mean,
                inv_std,
                scale,
                beta,
                y_row.as_mut_ptr(),
            );
        }
    }
}

/// Vectorized row reductions and affine normalization for `LayerNormalization`,
/// `SkipLayerNormalization`, `GroupNormalization`, and `InstanceNormalization`.
pub(super) mod simd_row {
    /// Compute the row mean `Σ values[i] / norm_f32`.
    ///
    /// Fast path accumulates in `f32` using `-0.0` (the exact IEEE-754 additive
    /// identity) so all-`-0.0` rows preserve `-0.0`. If intermediate lane
    /// accumulation overflows to non-finite before opposing large values cancel,
    /// falls back to `f64` summation so finite means never spuriously turn into
    /// `NaN`.
    #[inline]
    pub(in crate::kernels) fn row_mean(values: &[f32], norm_f32: f32) -> f32 {
        let total = row_sum(values);
        if total.is_finite() {
            total / norm_f32
        } else {
            // Preserve `-0.0` identity and exact finite cancellation in `f64`.
            let total_f64 = values.iter().fold(-0.0f64, |acc, &v| acc + f64::from(v));
            (total_f64 / f64::from(norm_f32)) as f32
        }
    }

    #[inline]
    pub(in crate::kernels) fn row_sum(values: &[f32]) -> f32 {
        if values.is_empty() {
            return 0.0;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: guarded by runtime `avx512f` detection above.
                return unsafe { row_sum_avx512(values) };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: guarded by runtime `avx2` detection above.
                return unsafe { row_sum_avx2(values) };
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: NEON is baseline on AArch64 and all loads stay within `values`.
            unsafe { row_sum_neon(values) }
        }
        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        row_sum_scalar(values)
    }

    /// Compute the row variance `Σ (values[i] - mean)^2 / norm_f32`.
    ///
    /// Fast path accumulates squared deviations in `f32`. If the intermediate
    /// sum overflows to non-finite while the true variance is representable,
    /// falls back to `f64` summation before dividing so valid rows never
    /// collapse `inv_std` to `0.0`.
    #[inline]
    pub(in crate::kernels) fn row_variance(values: &[f32], mean: f32, norm_f32: f32) -> f32 {
        let sum_sq = row_centered_sum_sq(values, mean);
        if sum_sq.is_finite() {
            sum_sq / norm_f32
        } else {
            let mean_f64 = f64::from(mean);
            let total_f64 = values.iter().fold(0.0f64, |acc, &v| {
                let d = f64::from(v) - mean_f64;
                acc + d * d
            });
            (total_f64 / f64::from(norm_f32)) as f32
        }
    }

    #[inline]
    fn row_centered_sum_sq(values: &[f32], mean: f32) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: guarded by runtime `avx512f` detection above.
                return unsafe { row_centered_sum_sq_avx512(values, mean) };
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: guarded by runtime `avx2` + `fma` detection above.
                return unsafe { row_centered_sum_sq_avx2(values, mean) };
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: NEON is baseline on AArch64 and all loads stay within `values`.
            unsafe { row_centered_sum_sq_neon(values, mean) }
        }
        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        row_centered_sum_sq_scalar(values, mean)
    }

    /// Writes `sum_out[i] = x[i] + skip[i] + bias.map_or(0.0, |b| b[i])`
    /// (preserving the unconditional `+ 0.0` signed-zero semantics when `bias`
    /// is absent).
    #[inline]
    pub(super) fn assemble_skip_row(
        x: &[f32],
        skip: &[f32],
        bias: Option<&[f32]>,
        sum_out: &mut [f32],
    ) {
        assert_eq!(x.len(), skip.len());
        assert_eq!(x.len(), sum_out.len());
        if let Some(bias) = bias {
            assert_eq!(bias.len(), x.len());
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: guarded by runtime `avx512f` detection and equal slice lengths.
                unsafe { assemble_skip_row_avx512(x, skip, bias, sum_out) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: guarded by runtime `avx2` detection and equal slice lengths.
                unsafe { assemble_skip_row_avx2(x, skip, bias, sum_out) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: NEON is baseline on AArch64 and equal slice lengths are asserted above.
            unsafe { assemble_skip_row_neon(x, skip, bias, sum_out) };
        }
        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        assemble_skip_row_scalar(x, skip, bias, sum_out);
    }

    /// Writes `((x[i] - mean) * inv_std) * scale[i] (+ beta[i])` through raw
    /// pointer `dst`, keeping separate sub/mul/add operations so vector lanes
    /// remain bit-identical to the scalar formula.
    ///
    /// # Safety
    /// `dst` must point to `x.len()` aligned, writable `f32` slots disjoint
    /// from `x`, `scale`, and `beta`.
    #[inline]
    pub(super) unsafe fn normalize_affine_row_ptr(
        x: &[f32],
        mean: f32,
        inv_std: f32,
        scale: &[f32],
        beta: Option<&[f32]>,
        dst: *mut f32,
    ) {
        assert_eq!(x.len(), scale.len());
        if let Some(beta) = beta {
            assert_eq!(beta.len(), x.len());
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: guarded by runtime `avx512f` detection and caller pointer contract.
                unsafe { normalize_affine_row_avx512(x, mean, inv_std, scale, beta, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: guarded by runtime `avx2` detection and caller pointer contract.
                unsafe { normalize_affine_row_avx2(x, mean, inv_std, scale, beta, dst) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: NEON is baseline on AArch64 and caller guarantees pointer bounds.
            unsafe { normalize_affine_row_neon(x, mean, inv_std, scale, beta, dst) };
        }
        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        // SAFETY: caller guarantees `dst` has `x.len()` writable slots.
        unsafe {
            normalize_affine_row_scalar(x, mean, inv_std, scale, beta, dst);
        }
    }

    #[cfg_attr(all(target_arch = "aarch64", not(miri)), allow(dead_code))]
    fn row_sum_scalar(values: &[f32]) -> f32 {
        const LANES: usize = 8;
        let mut lane_sums = [-0.0f32; LANES];
        let bulk = values.len() / LANES * LANES;
        let mut base = 0;
        while base < bulk {
            for (lane, lane_sum) in lane_sums.iter_mut().enumerate() {
                *lane_sum += values[base + lane];
            }
            base += LANES;
        }
        let mut total = lane_sums.into_iter().fold(-0.0f32, |a, b| a + b);
        for &value in &values[bulk..] {
            total += value;
        }
        total
    }

    #[cfg_attr(all(target_arch = "aarch64", not(miri)), allow(dead_code))]
    fn row_centered_sum_sq_scalar(values: &[f32], mean: f32) -> f32 {
        const LANES: usize = 8;
        let mut lane_sums = [0.0f32; LANES];
        let bulk = values.len() / LANES * LANES;
        let mut base = 0;
        while base < bulk {
            for (lane, lane_sum) in lane_sums.iter_mut().enumerate() {
                let d = values[base + lane] - mean;
                *lane_sum += d * d;
            }
            base += LANES;
        }
        let mut total = lane_sums.into_iter().sum::<f32>();
        for &value in &values[bulk..] {
            let d = value - mean;
            total += d * d;
        }
        total
    }

    #[cfg_attr(all(target_arch = "aarch64", not(miri)), allow(dead_code))]
    fn assemble_skip_row_scalar(
        x: &[f32],
        skip: &[f32],
        bias: Option<&[f32]>,
        sum_out: &mut [f32],
    ) {
        for index in 0..x.len() {
            sum_out[index] = x[index] + skip[index] + bias.map_or(0.0, |b| b[index]);
        }
    }

    #[cfg_attr(all(target_arch = "aarch64", not(miri)), allow(dead_code))]
    unsafe fn normalize_affine_row_scalar(
        x: &[f32],
        mean: f32,
        inv_std: f32,
        scale: &[f32],
        beta: Option<&[f32]>,
        dst: *mut f32,
    ) {
        if let Some(beta) = beta {
            for i in 0..x.len() {
                let out = ((x[i] - mean) * inv_std) * scale[i] + beta[i];
                // SAFETY: caller guarantees `dst` has `x.len()` writable slots.
                unsafe { dst.add(i).write(out) };
            }
        } else {
            for i in 0..x.len() {
                let out = ((x[i] - mean) * inv_std) * scale[i];
                // SAFETY: caller guarantees `dst` has `x.len()` writable slots.
                unsafe { dst.add(i).write(out) };
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;

        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn row_sum_avx512(values: &[f32]) -> f32 {
        use std::arch::x86_64::*;

        unsafe {
            let n = values.len();
            let ptr = values.as_ptr();
            let neg_zero = _mm512_set1_ps(-0.0);
            let mut acc0 = neg_zero;
            let mut acc1 = neg_zero;
            let mut acc2 = neg_zero;
            let mut acc3 = neg_zero;
            let mut i = 0;
            while i + 64 <= n {
                acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(ptr.add(i)));
                acc1 = _mm512_add_ps(acc1, _mm512_loadu_ps(ptr.add(i + 16)));
                acc2 = _mm512_add_ps(acc2, _mm512_loadu_ps(ptr.add(i + 32)));
                acc3 = _mm512_add_ps(acc3, _mm512_loadu_ps(ptr.add(i + 48)));
                i += 64;
            }
            while i + 16 <= n {
                acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(ptr.add(i)));
                i += 16;
            }
            let combined = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
            // Use AVX-512F `_mm512_extractf64x4_pd` rather than AVX-512DQ
            // `_mm512_extractf32x8_ps` so the reduction only requires `avx512f`.
            let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(combined)));
            let lo = _mm512_castps512_ps256(combined);
            let mut total = hsum_avx2(_mm256_add_ps(lo, hi));
            while i < n {
                total += *ptr.add(i);
                i += 1;
            }
            total
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn row_sum_avx2(values: &[f32]) -> f32 {
        use std::arch::x86_64::*;

        unsafe {
            let n = values.len();
            let ptr = values.as_ptr();
            let neg_zero = _mm256_set1_ps(-0.0);
            let mut acc0 = neg_zero;
            let mut acc1 = neg_zero;
            let mut acc2 = neg_zero;
            let mut acc3 = neg_zero;
            let mut i = 0;
            while i + 32 <= n {
                acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(ptr.add(i)));
                acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(ptr.add(i + 8)));
                acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(ptr.add(i + 16)));
                acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(ptr.add(i + 24)));
                i += 32;
            }
            while i + 8 <= n {
                acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(ptr.add(i)));
                i += 8;
            }
            let mut total = hsum_avx2(_mm256_add_ps(
                _mm256_add_ps(acc0, acc1),
                _mm256_add_ps(acc2, acc3),
            ));
            while i < n {
                total += *ptr.add(i);
                i += 1;
            }
            total
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe fn row_sum_neon(values: &[f32]) -> f32 {
        use std::arch::aarch64::*;

        unsafe {
            let n = values.len();
            let ptr = values.as_ptr();
            let neg_zero = vdupq_n_f32(-0.0);
            let mut acc0 = neg_zero;
            let mut acc1 = neg_zero;
            let mut acc2 = neg_zero;
            let mut acc3 = neg_zero;
            let mut i = 0;
            while i + 16 <= n {
                acc0 = vaddq_f32(acc0, vld1q_f32(ptr.add(i)));
                acc1 = vaddq_f32(acc1, vld1q_f32(ptr.add(i + 4)));
                acc2 = vaddq_f32(acc2, vld1q_f32(ptr.add(i + 8)));
                acc3 = vaddq_f32(acc3, vld1q_f32(ptr.add(i + 12)));
                i += 16;
            }
            while i + 4 <= n {
                acc0 = vaddq_f32(acc0, vld1q_f32(ptr.add(i)));
                i += 4;
            }
            let pair = vpaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            let pair = vpaddq_f32(pair, pair);
            let mut total = vgetq_lane_f32(pair, 0) + vgetq_lane_f32(pair, 1);
            while i < n {
                total += *ptr.add(i);
                i += 1;
            }
            total
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn row_centered_sum_sq_avx512(values: &[f32], mean: f32) -> f32 {
        use std::arch::x86_64::*;

        unsafe {
            let n = values.len();
            let ptr = values.as_ptr();
            let mean_v = _mm512_set1_ps(mean);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut i = 0;
            while i + 64 <= n {
                let d0 = _mm512_sub_ps(_mm512_loadu_ps(ptr.add(i)), mean_v);
                let d1 = _mm512_sub_ps(_mm512_loadu_ps(ptr.add(i + 16)), mean_v);
                let d2 = _mm512_sub_ps(_mm512_loadu_ps(ptr.add(i + 32)), mean_v);
                let d3 = _mm512_sub_ps(_mm512_loadu_ps(ptr.add(i + 48)), mean_v);
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);
                acc2 = _mm512_fmadd_ps(d2, d2, acc2);
                acc3 = _mm512_fmadd_ps(d3, d3, acc3);
                i += 64;
            }
            while i + 16 <= n {
                let d = _mm512_sub_ps(_mm512_loadu_ps(ptr.add(i)), mean_v);
                acc0 = _mm512_fmadd_ps(d, d, acc0);
                i += 16;
            }
            let mut total = _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(acc0, acc1),
                _mm512_add_ps(acc2, acc3),
            ));
            while i < n {
                let d = *ptr.add(i) - mean;
                total += d * d;
                i += 1;
            }
            total
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn row_centered_sum_sq_avx2(values: &[f32], mean: f32) -> f32 {
        use std::arch::x86_64::*;

        unsafe {
            let n = values.len();
            let ptr = values.as_ptr();
            let mean_v = _mm256_set1_ps(mean);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 32 <= n {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), mean_v);
                let d1 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 8)), mean_v);
                let d2 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 16)), mean_v);
                let d3 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 24)), mean_v);
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);
                acc2 = _mm256_fmadd_ps(d2, d2, acc2);
                acc3 = _mm256_fmadd_ps(d3, d3, acc3);
                i += 32;
            }
            while i + 8 <= n {
                let d = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), mean_v);
                acc0 = _mm256_fmadd_ps(d, d, acc0);
                i += 8;
            }
            let mut total = hsum_avx2(_mm256_add_ps(
                _mm256_add_ps(acc0, acc1),
                _mm256_add_ps(acc2, acc3),
            ));
            while i < n {
                let d = *ptr.add(i) - mean;
                total += d * d;
                i += 1;
            }
            total
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe fn row_centered_sum_sq_neon(values: &[f32], mean: f32) -> f32 {
        use std::arch::aarch64::*;

        unsafe {
            let n = values.len();
            let ptr = values.as_ptr();
            let mean_v = vdupq_n_f32(mean);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 16 <= n {
                let d0 = vsubq_f32(vld1q_f32(ptr.add(i)), mean_v);
                let d1 = vsubq_f32(vld1q_f32(ptr.add(i + 4)), mean_v);
                let d2 = vsubq_f32(vld1q_f32(ptr.add(i + 8)), mean_v);
                let d3 = vsubq_f32(vld1q_f32(ptr.add(i + 12)), mean_v);
                acc0 = vfmaq_f32(acc0, d0, d0);
                acc1 = vfmaq_f32(acc1, d1, d1);
                acc2 = vfmaq_f32(acc2, d2, d2);
                acc3 = vfmaq_f32(acc3, d3, d3);
                i += 16;
            }
            while i + 4 <= n {
                let d = vsubq_f32(vld1q_f32(ptr.add(i)), mean_v);
                acc0 = vfmaq_f32(acc0, d, d);
                i += 4;
            }
            let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
            while i < n {
                let d = *ptr.add(i) - mean;
                total += d * d;
                i += 1;
            }
            total
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn assemble_skip_row_avx512(
        x: &[f32],
        skip: &[f32],
        bias: Option<&[f32]>,
        sum_out: &mut [f32],
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let n = x.len();
            let xp = x.as_ptr();
            let sp = skip.as_ptr();
            let op = sum_out.as_mut_ptr();
            let bp = bias.map(|b| b.as_ptr());
            let zero = _mm512_setzero_ps();
            let mut i = 0;
            while i + 32 <= n {
                let mut v0 = _mm512_add_ps(_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(sp.add(i)));
                let mut v1 = _mm512_add_ps(
                    _mm512_loadu_ps(xp.add(i + 16)),
                    _mm512_loadu_ps(sp.add(i + 16)),
                );
                if let Some(bp) = bp {
                    v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bp.add(i)));
                    v1 = _mm512_add_ps(v1, _mm512_loadu_ps(bp.add(i + 16)));
                } else {
                    v0 = _mm512_add_ps(v0, zero);
                    v1 = _mm512_add_ps(v1, zero);
                }
                _mm512_storeu_ps(op.add(i), v0);
                _mm512_storeu_ps(op.add(i + 16), v1);
                i += 32;
            }
            while i + 16 <= n {
                let mut v = _mm512_add_ps(_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(sp.add(i)));
                v = if let Some(bp) = bp {
                    _mm512_add_ps(v, _mm512_loadu_ps(bp.add(i)))
                } else {
                    _mm512_add_ps(v, zero)
                };
                _mm512_storeu_ps(op.add(i), v);
                i += 16;
            }
            while i < n {
                *op.add(i) = *xp.add(i) + *sp.add(i) + bp.map_or(0.0, |b| *b.add(i));
                i += 1;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn assemble_skip_row_avx2(
        x: &[f32],
        skip: &[f32],
        bias: Option<&[f32]>,
        sum_out: &mut [f32],
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let n = x.len();
            let xp = x.as_ptr();
            let sp = skip.as_ptr();
            let op = sum_out.as_mut_ptr();
            let bp = bias.map(|b| b.as_ptr());
            let zero = _mm256_setzero_ps();
            let mut i = 0;
            while i + 16 <= n {
                let mut v0 = _mm256_add_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(sp.add(i)));
                let mut v1 = _mm256_add_ps(
                    _mm256_loadu_ps(xp.add(i + 8)),
                    _mm256_loadu_ps(sp.add(i + 8)),
                );
                if let Some(bp) = bp {
                    v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bp.add(i)));
                    v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bp.add(i + 8)));
                } else {
                    v0 = _mm256_add_ps(v0, zero);
                    v1 = _mm256_add_ps(v1, zero);
                }
                _mm256_storeu_ps(op.add(i), v0);
                _mm256_storeu_ps(op.add(i + 8), v1);
                i += 16;
            }
            while i + 8 <= n {
                let mut v = _mm256_add_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(sp.add(i)));
                v = if let Some(bp) = bp {
                    _mm256_add_ps(v, _mm256_loadu_ps(bp.add(i)))
                } else {
                    _mm256_add_ps(v, zero)
                };
                _mm256_storeu_ps(op.add(i), v);
                i += 8;
            }
            while i < n {
                *op.add(i) = *xp.add(i) + *sp.add(i) + bp.map_or(0.0, |b| *b.add(i));
                i += 1;
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe fn assemble_skip_row_neon(
        x: &[f32],
        skip: &[f32],
        bias: Option<&[f32]>,
        sum_out: &mut [f32],
    ) {
        use std::arch::aarch64::*;

        unsafe {
            let n = x.len();
            let xp = x.as_ptr();
            let sp = skip.as_ptr();
            let op = sum_out.as_mut_ptr();
            let bp = bias.map(|b| b.as_ptr());
            let zero = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 16 <= n {
                let mut v0 = vaddq_f32(vld1q_f32(xp.add(i)), vld1q_f32(sp.add(i)));
                let mut v1 = vaddq_f32(vld1q_f32(xp.add(i + 4)), vld1q_f32(sp.add(i + 4)));
                let mut v2 = vaddq_f32(vld1q_f32(xp.add(i + 8)), vld1q_f32(sp.add(i + 8)));
                let mut v3 = vaddq_f32(vld1q_f32(xp.add(i + 12)), vld1q_f32(sp.add(i + 12)));
                if let Some(bp) = bp {
                    v0 = vaddq_f32(v0, vld1q_f32(bp.add(i)));
                    v1 = vaddq_f32(v1, vld1q_f32(bp.add(i + 4)));
                    v2 = vaddq_f32(v2, vld1q_f32(bp.add(i + 8)));
                    v3 = vaddq_f32(v3, vld1q_f32(bp.add(i + 12)));
                } else {
                    v0 = vaddq_f32(v0, zero);
                    v1 = vaddq_f32(v1, zero);
                    v2 = vaddq_f32(v2, zero);
                    v3 = vaddq_f32(v3, zero);
                }
                vst1q_f32(op.add(i), v0);
                vst1q_f32(op.add(i + 4), v1);
                vst1q_f32(op.add(i + 8), v2);
                vst1q_f32(op.add(i + 12), v3);
                i += 16;
            }
            while i + 4 <= n {
                let mut v = vaddq_f32(vld1q_f32(xp.add(i)), vld1q_f32(sp.add(i)));
                v = if let Some(bp) = bp {
                    vaddq_f32(v, vld1q_f32(bp.add(i)))
                } else {
                    vaddq_f32(v, zero)
                };
                vst1q_f32(op.add(i), v);
                i += 4;
            }
            while i < n {
                *op.add(i) = *xp.add(i) + *sp.add(i) + bp.map_or(0.0, |b| *b.add(i));
                i += 1;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn normalize_affine_row_avx512(
        x: &[f32],
        mean: f32,
        inv_std: f32,
        scale: &[f32],
        beta: Option<&[f32]>,
        dst: *mut f32,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let n = x.len();
            let xp = x.as_ptr();
            let sp = scale.as_ptr();
            let bp = beta.map(|b| b.as_ptr());
            let mean_v = _mm512_set1_ps(mean);
            let inv_v = _mm512_set1_ps(inv_std);
            let mut i = 0;
            while i + 16 <= n {
                let norm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i)), mean_v), inv_v);
                let mut out = _mm512_mul_ps(norm, _mm512_loadu_ps(sp.add(i)));
                if let Some(bp) = bp {
                    out = _mm512_add_ps(out, _mm512_loadu_ps(bp.add(i)));
                }
                _mm512_storeu_ps(dst.add(i), out);
                i += 16;
            }
            normalize_affine_row_scalar(
                &x[i..],
                mean,
                inv_std,
                &scale[i..],
                beta.map(|b| &b[i..]),
                dst.add(i),
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn normalize_affine_row_avx2(
        x: &[f32],
        mean: f32,
        inv_std: f32,
        scale: &[f32],
        beta: Option<&[f32]>,
        dst: *mut f32,
    ) {
        use std::arch::x86_64::*;

        unsafe {
            let n = x.len();
            let xp = x.as_ptr();
            let sp = scale.as_ptr();
            let bp = beta.map(|b| b.as_ptr());
            let mean_v = _mm256_set1_ps(mean);
            let inv_v = _mm256_set1_ps(inv_std);
            let mut i = 0;
            while i + 8 <= n {
                let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mean_v), inv_v);
                let mut out = _mm256_mul_ps(norm, _mm256_loadu_ps(sp.add(i)));
                if let Some(bp) = bp {
                    out = _mm256_add_ps(out, _mm256_loadu_ps(bp.add(i)));
                }
                _mm256_storeu_ps(dst.add(i), out);
                i += 8;
            }
            normalize_affine_row_scalar(
                &x[i..],
                mean,
                inv_std,
                &scale[i..],
                beta.map(|b| &b[i..]),
                dst.add(i),
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe fn normalize_affine_row_neon(
        x: &[f32],
        mean: f32,
        inv_std: f32,
        scale: &[f32],
        beta: Option<&[f32]>,
        dst: *mut f32,
    ) {
        use std::arch::aarch64::*;

        unsafe {
            let n = x.len();
            let xp = x.as_ptr();
            let sp = scale.as_ptr();
            let bp = beta.map(|b| b.as_ptr());
            let mean_v = vdupq_n_f32(mean);
            let inv_v = vdupq_n_f32(inv_std);
            let mut i = 0;
            while i + 16 <= n {
                let n0 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), mean_v), inv_v);
                let n1 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 4)), mean_v), inv_v);
                let n2 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 8)), mean_v), inv_v);
                let n3 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 12)), mean_v), inv_v);
                let mut o0 = vmulq_f32(n0, vld1q_f32(sp.add(i)));
                let mut o1 = vmulq_f32(n1, vld1q_f32(sp.add(i + 4)));
                let mut o2 = vmulq_f32(n2, vld1q_f32(sp.add(i + 8)));
                let mut o3 = vmulq_f32(n3, vld1q_f32(sp.add(i + 12)));
                if let Some(bp) = bp {
                    o0 = vaddq_f32(o0, vld1q_f32(bp.add(i)));
                    o1 = vaddq_f32(o1, vld1q_f32(bp.add(i + 4)));
                    o2 = vaddq_f32(o2, vld1q_f32(bp.add(i + 8)));
                    o3 = vaddq_f32(o3, vld1q_f32(bp.add(i + 12)));
                }
                vst1q_f32(dst.add(i), o0);
                vst1q_f32(dst.add(i + 4), o1);
                vst1q_f32(dst.add(i + 8), o2);
                vst1q_f32(dst.add(i + 12), o3);
                i += 16;
            }
            while i + 4 <= n {
                let norm = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), mean_v), inv_v);
                let mut out = vmulq_f32(norm, vld1q_f32(sp.add(i)));
                if let Some(bp) = bp {
                    out = vaddq_f32(out, vld1q_f32(bp.add(i)));
                }
                vst1q_f32(dst.add(i), out);
                i += 4;
            }
            while i < n {
                let mut out = ((*xp.add(i) - mean) * inv_std) * *sp.add(i);
                if let Some(bp) = bp {
                    out += *bp.add(i);
                }
                dst.add(i).write(out);
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};

    #[test]
    fn layernorm_factory_rejects_unsupported_stash_even_when_stats_are_omitted() {
        for outputs in [1, 3] {
            let mut node = Node::new(
                onnx_runtime_ir::NodeId(0),
                "LayerNormalization",
                vec![],
                vec![],
            );
            node.set_outputs(vec![None; outputs]);
            for attribute in [
                onnx_runtime_ir::Attribute::Int(16),
                onnx_runtime_ir::Attribute::Int(11),
                onnx_runtime_ir::Attribute::Float(1.0),
            ] {
                node.attributes.insert("stash_type".into(), attribute);
                let error = LayerNormFactory
                    .create(&node, &[])
                    .err()
                    .expect("unsupported accumulation precision must not compile")
                    .to_string();
                assert!(
                    error.contains("stash_type") && error.contains("FLOAT stash_type=1"),
                    "{error}"
                );
            }
            node.attributes
                .insert("stash_type".into(), onnx_runtime_ir::Attribute::Int(1));
            assert!(LayerNormFactory.create(&node, &[]).is_ok());
        }
    }

    #[test]
    fn layernorm_last_axis_matches_reference() {
        // X [2,3], normalize last axis. Scale=1, Bias=0, eps=1e-5.
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 2., 4., 6.]);
        let scale = Owned::f32(&[3], &[1., 1., 1.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        let k = LayerNormKernel {
            kind: LayerNormKind::Standard,
            axis: -1,
            epsilon: 1e-5,
        };
        k.execute_prepared(&[x.view(), scale.view()], &mut [out.view_mut()])
            .unwrap();

        // Hand-computed: row0 mean=2, var=2/3, inv=1/sqrt(0.66667+1e-5)
        let expect = |row: &[f32]| -> Vec<f32> {
            let mean = row.iter().sum::<f32>() / 3.0;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 3.0;
            let inv = 1.0 / (var + 1e-5f32).sqrt();
            row.iter().map(|v| (v - mean) * inv).collect()
        };
        let mut want = expect(&[1., 2., 3.]);
        want.extend(expect(&[2., 4., 6.]));
        let got = out.to_f32();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-5, "got {g}, want {w}");
        }
    }

    #[test]
    fn layernorm_applies_scale_and_bias() {
        let x = Owned::f32(&[1, 4], &[1., 2., 3., 4.]);
        let scale = Owned::f32(&[4], &[2., 2., 2., 2.]);
        let bias = Owned::f32(&[4], &[1., 1., 1., 1.]);
        let mut out = Owned::zeros_f32(&[1, 4]);
        let k = LayerNormKernel {
            kind: LayerNormKind::Standard,
            axis: -1,
            epsilon: 1e-5,
        };
        k.execute_prepared(
            &[x.view(), scale.view(), bias.view()],
            &mut [out.view_mut()],
        )
        .unwrap();

        let row = [1., 2., 3., 4.];
        let mean = 2.5;
        let var = row.iter().map(|v: &f32| (v - mean).powi(2)).sum::<f32>() / 4.0;
        let inv = 1.0 / (var + 1e-5f32).sqrt();
        let want: Vec<f32> = row.iter().map(|v| (v - mean) * inv * 2.0 + 1.0).collect();
        for (g, w) in out.to_f32().iter().zip(&want) {
            assert!((g - w).abs() < 1e-5, "got {g}, want {w}");
        }
    }

    #[test]
    fn layernorm_writes_optional_mean_and_invstd() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 2., 4., 6.]);
        let scale = Owned::f32(&[3], &[1., 1., 1.]);
        let mut y = Owned::zeros_f32(&[2, 3]);
        let mut mean = Owned::zeros_f32(&[2, 1]);
        let mut invstd = Owned::zeros_f32(&[2, 1]);
        let k = LayerNormKernel {
            kind: LayerNormKind::Standard,
            axis: -1,
            epsilon: 1e-5,
        };
        k.execute_prepared(
            &[x.view(), scale.view()],
            &mut [y.view_mut(), mean.view_mut(), invstd.view_mut()],
        )
        .unwrap();
        assert!((mean.to_f32()[0] - 2.0).abs() < 1e-6);
        assert!((mean.to_f32()[1] - 4.0).abs() < 1e-6);
    }
    #[test]
    fn layernorm_bf16_matches_widened_f32_reference() {
        let x = Owned::bf16(&[2, 3], &[-80., 0., 1., 80., -1., 2.]);
        let scale = Owned::bf16(&[3], &[1., 0.5, 2.]);
        let bias = Owned::bf16(&[3], &[0., -1., 1.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 3]);
        LayerNormKernel {
            kind: LayerNormKind::Standard,
            axis: -1,
            epsilon: 1e-5,
        }
        .execute_prepared(
            &[x.view(), scale.view(), bias.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        let reference_x = Owned::f32(&[2, 3], &x.to_bf16_as_f32());
        let reference_scale = Owned::f32(&[3], &scale.to_bf16_as_f32());
        let reference_bias = Owned::f32(&[3], &bias.to_bf16_as_f32());
        let mut reference_output = Owned::zeros_f32(&[2, 3]);
        LayerNormKernel {
            axis: -1,
            epsilon: 1e-5,
            kind: LayerNormKind::Standard,
        }
        .execute_prepared(
            &[
                reference_x.view(),
                reference_scale.view(),
                reference_bias.view(),
            ],
            &mut [reference_output.view_mut()],
        )
        .unwrap();
        let reference = reference_output.to_f32();
        let expected: Vec<_> = reference
            .into_iter()
            .map(half::bf16::from_f32)
            .map(half::bf16::to_f32)
            .collect();
        assert_eq!(out.to_bf16_as_f32(), expected);
    }
    fn standard() -> LayerNormKernel {
        LayerNormKernel {
            axis: -1,
            epsilon: 1e-5,
            kind: LayerNormKind::Standard,
        }
    }
    fn metadata<'a>(inputs: &'a [TensorView<'a>]) -> Vec<TensorMetadata<'a>> {
        inputs
            .iter()
            .map(|x| TensorMetadata::new(x.dtype, x.shape, !x.is_absent()))
            .collect()
    }

    #[test]
    fn layernorm_metadata_reserves_only_requested_statistics_and_one_residual_sum() {
        let x = TensorMetadata::new(DataType::Float32, &[2, 4], true);
        let scale = TensorMetadata::new(DataType::Float32, &[1, 4], true);
        let y = OutputMetadata::tensor(DataType::Float32, &[2, 4]);
        let stat = OutputMetadata::tensor(DataType::Float32, &[2, 1]);
        let request =
            |kernel: &LayerNormKernel, inputs: &[TensorMetadata], outputs: &[OutputMetadata]| {
                kernel
                    .workspace_requirement(inputs, outputs)
                    .unwrap()
                    .require_ready()
                    .unwrap()
                    .capacity
                    .minimum()
            };
        assert_eq!(
            request(&standard(), &[x, scale], std::slice::from_ref(&y)),
            32
        );
        assert_eq!(
            request(&standard(), &[x, scale], &[y.clone(), stat.clone()]),
            40
        );
        assert_eq!(
            request(
                &standard(),
                &[x, scale],
                &[y.clone(), OutputMetadata::Absent, stat.clone()]
            ),
            40
        );
        assert_eq!(
            request(
                &standard(),
                &[x, scale],
                &[y.clone(), stat.clone(), stat.clone()]
            ),
            48
        );
        let kernel = LayerNormKernel::skip(1e-5);
        assert_eq!(
            request(&kernel, &[x, x, scale], std::slice::from_ref(&y)),
            64
        );
        assert_eq!(
            request(
                &kernel,
                &[x, x, scale],
                &[
                    y.clone(),
                    OutputMetadata::Absent,
                    OutputMetadata::Absent,
                    y.clone()
                ]
            ),
            64
        );
        assert_eq!(
            request(&kernel, &[x, x, scale], &[y.clone(), stat.clone(), stat, y]),
            80
        );
        for axis in [2, -3] {
            assert!(
                LayerNormKernel {
                    axis,
                    epsilon: 1e-5,
                    kind: LayerNormKind::Standard
                }
                .workspace_requirement(&[x, scale], &[])
                .unwrap_err()
                .to_string()
                .contains("out of range")
            );
        }
        for shape in [
            &[0usize, usize::MAX, 2][..],
            &[1, isize::MAX as usize / 4 + 1][..],
        ] {
            let huge = TensorMetadata::new(DataType::Float32, shape, true);
            assert!(
                standard()
                    .workspace_requirement(&[huge, scale], &[])
                    .is_err()
            );
        }
        assert!(
            standard()
                .workspace_requirement(
                    &[x, scale],
                    &[OutputMetadata::tensor(DataType::Float32, &[4, 2])]
                )
                .is_err()
        );
    }

    #[test]
    fn layernorm_workspace_refuses_before_publication_and_reuses_poisoned_or_fresh_regions() {
        use onnx_runtime_ep_api::DevicePtrMut;
        use std::mem::MaybeUninit;
        let kernel = LayerNormKernel::skip(1e-5);
        let x = Owned::f32(&[2, 4], &[1., 2., 3., 4., 2., 3., 4., 5.]);
        let skip = Owned::f32(&[2, 4], &[0.5, -1., 1., 0., 1., 0., -1., 2.]);
        let scale = Owned::f32(&[4], &[1., 2., 0.5, 1.5]);
        let inputs = [x.view(), skip.view(), scale.view()];
        let mut y = Owned::f32(&[2, 4], &[-123.; 8]);
        let mut mean = Owned::f32(&[2, 1], &[-234.; 2]);
        let mut inv = Owned::f32(&[2, 1], &[-345.; 2]);
        let mut sum = Owned::f32(&[2, 4], &[-456.; 8]);
        let poison = 0x7fc0_1234u32;
        let mut backing = [poison; 24];
        let ptr = unsafe { backing.as_mut_ptr().add(1).cast::<u8>() };
        let valid = WorkspaceView::new(DevicePtrMut(ptr.cast()), 80);
        for bad in [
            None,
            Some(WorkspaceView::new(DevicePtrMut(ptr.cast()), 79)),
            Some(WorkspaceView::new(
                DevicePtrMut(unsafe { ptr.add(1).cast() }),
                80,
            )),
        ] {
            let error = kernel
                .execute_in_context(
                    &inputs,
                    &mut [
                        y.view_mut(),
                        mean.view_mut(),
                        inv.view_mut(),
                        sum.view_mut(),
                    ],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(bad, None),
                )
                .unwrap_err();
            assert!(
                error.to_string().contains("workspace needs 80 bytes"),
                "{error}"
            );
            assert_eq!(y.to_f32(), [-123.; 8]);
            assert_eq!(mean.to_f32(), [-234.; 2]);
            assert_eq!(inv.to_f32(), [-345.; 2]);
            assert_eq!(sum.to_f32(), [-456.; 8]);
            assert!(backing.iter().all(|&v| v == poison));
        }
        kernel
            .execute_in_context(
                &inputs,
                &mut [
                    y.view_mut(),
                    mean.view_mut(),
                    inv.view_mut(),
                    sum.view_mut(),
                ],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(valid), None),
            )
            .unwrap();
        let expected = [y.to_f32(), mean.to_f32(), inv.to_f32(), sum.to_f32()];
        assert_eq!(backing[0], poison);
        assert!(backing[21..].iter().all(|&v| v == poison));
        let mut fresh = [MaybeUninit::<f32>::uninit(); 20];
        kernel
            .execute_in_context(
                &inputs,
                &mut [
                    y.view_mut(),
                    mean.view_mut(),
                    inv.view_mut(),
                    sum.view_mut(),
                ],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                    Some(WorkspaceView::new(
                        DevicePtrMut(fresh.as_mut_ptr().cast()),
                        80,
                    )),
                    None,
                ),
            )
            .unwrap();
        assert_eq!(
            [y.to_f32(), mean.to_f32(), inv.to_f32(), sum.to_f32()],
            expected
        );
        backing[9..].fill(poison);
        standard()
            .execute_in_context(
                &[
                    x.view(),
                    scale.view(),
                    TensorView::absent(DataType::Float32),
                ],
                &mut [
                    y.view_mut(),
                    mean.view_mut().mark_absent(),
                    inv.view_mut().mark_absent(),
                ],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(valid), None),
            )
            .unwrap();
        assert!(
            backing[9..].iter().all(|&v| v == poison),
            "omitted stats and standard residual region stay untouched"
        );
    }

    #[test]
    fn skip_layernorm_finishes_all_aliased_operand_reads_before_any_output() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        let kernel = LayerNormKernel::skip(1e-5);
        let values = [1., 2., 3., 4., 2., 3., 4., 5.];
        let skips = [0.5, -1., 1., 0., 1., 0., -1., 2.];
        let scales = [1., 2., 0.5, 1.5];
        let betas = [0., 1., -1., 0.5];
        let biases = [0.25, 0., -0.5, 1.];
        let x = Owned::f32(&[2, 4], &values);
        let skip = Owned::f32(&[2, 4], &skips);
        let scale = Owned::f32(&[4], &scales);
        let beta = Owned::f32(&[4], &betas);
        let bias = Owned::f32(&[4], &biases);
        let mut y = Owned::zeros_f32(&[2, 4]);
        let mut mean = Owned::zeros_f32(&[2, 1]);
        let mut inv = Owned::zeros_f32(&[2, 1]);
        let mut sum = Owned::zeros_f32(&[2, 4]);
        kernel
            .execute_prepared(
                &[
                    x.view(),
                    skip.view(),
                    scale.view(),
                    beta.view(),
                    bias.view(),
                ],
                &mut [
                    y.view_mut(),
                    mean.view_mut(),
                    inv.view_mut(),
                    sum.view_mut(),
                ],
            )
            .unwrap();
        let expected = [y.to_f32(), mean.to_f32(), inv.to_f32(), sum.to_f32()];
        for slot in 0..6 {
            let mut shared = values;
            let source = [
                &values[..],
                &skips[..],
                &scales[..],
                &betas[..],
                &biases[..],
            ][slot.min(4)];
            if slot < 5 {
                shared[..source.len()].copy_from_slice(source);
            }
            let ptr = shared.as_mut_ptr();
            let mut inputs = [
                x.view(),
                skip.view(),
                scale.view(),
                beta.view(),
                bias.view(),
            ];
            if slot < 5 {
                inputs[slot] = TensorView::new(
                    DevicePtr(ptr.cast()),
                    DataType::Float32,
                    if slot < 2 { &[2, 4] } else { &[4] },
                    if slot < 2 { &[4, 1] } else { &[1] },
                    DeviceId::cpu(),
                );
            } else {
                inputs[0] = TensorView::new(
                    DevicePtr(ptr.cast()),
                    DataType::Float32,
                    &[2, 4],
                    &[4, 1],
                    DeviceId::cpu(),
                );
            }
            let out = if slot < 5 {
                TensorMut::new(
                    DevicePtrMut(ptr.cast()),
                    DataType::Float32,
                    &[2, 4],
                    &[4, 1],
                    DeviceId::cpu(),
                )
            } else {
                y.view_mut()
            };
            let stat = if slot == 5 {
                TensorMut::new(
                    DevicePtrMut(ptr.cast()),
                    DataType::Float32,
                    &[2, 1],
                    &[1, 1],
                    DeviceId::cpu(),
                )
            } else {
                mean.view_mut()
            };
            kernel
                .execute_prepared(&inputs, &mut [out, stat, inv.view_mut(), sum.view_mut()])
                .unwrap();
            assert_eq!(
                if slot < 5 {
                    shared.to_vec()
                } else {
                    y.to_f32()
                },
                expected[0]
            );
            assert_eq!(
                if slot == 5 {
                    shared[..2].to_vec()
                } else {
                    mean.to_f32()
                },
                expected[1]
            );
            assert_eq!(inv.to_f32(), expected[2]);
            assert_eq!(sum.to_f32(), expected[3]);
        }
    }

    #[test]
    fn layernorm_empty_groups_preserve_parameter_view_and_output_guards() {
        let x = Owned::zeros_f32(&[0, 4]);
        let scale = Owned::f32(&[4], &[1.; 4]);
        let mut y = Owned::zeros_f32(&[0, 4]);
        standard()
            .execute(&[x.view(), scale.view()], &mut [y.view_mut()])
            .unwrap();
        LayerNormKernel::skip(1e-5)
            .execute(&[x.view(), x.view(), scale.view()], &mut [y.view_mut()])
            .unwrap();
        let mut bad = scale.view();
        bad.device = onnx_runtime_ir::DeviceId::cuda(0);
        let error = standard()
            .execute(&[x.view(), bad], &mut [y.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("input 1") && error.contains("Host-accessible"),
            "{error}"
        );
        let mut bad = y.view_mut();
        bad.strides = &[];
        assert!(
            standard()
                .execute(&[x.view(), scale.view()], &mut [bad])
                .unwrap_err()
                .to_string()
                .contains("output 0 view is invalid")
        );
        let wrong = Owned::f32(&[3], &[1.; 3]);
        assert!(
            standard()
                .execute(&[x.view(), wrong.view()], &mut [y.view_mut()])
                .is_err()
        );
        let empty = Owned::zeros_f32(&[2, 0]);
        let unit = Owned::f32(&[], &[1.]);
        let mut out = Owned::zeros_f32(&[2, 0]);
        assert!(
            standard()
                .execute(&[empty.view(), unit.view()], &mut [out.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("empty normalization axis")
        );
    }

    #[test]
    fn skip_sum_preserves_the_unconditional_bias_add_and_optional_output_holes() {
        let x = Owned::f32(&[1, 4], &[-0.; 4]);
        let skip = Owned::f32(&[1, 4], &[-0.; 4]);
        let scale = Owned::f32(&[4], &[1.; 4]);
        let mut y = Owned::zeros_f32(&[1, 4]);
        let mut omitted = Owned::f32(&[1, 1], &[-123.]);
        let mut inv = Owned::zeros_f32(&[1, 1]);
        let mut sum = Owned::zeros_f32(&[1, 4]);
        LayerNormKernel::skip(1e-5)
            .execute_prepared(
                &[x.view(), skip.view(), scale.view()],
                &mut [
                    y.view_mut(),
                    omitted.view_mut().mark_absent(),
                    inv.view_mut(),
                    sum.view_mut(),
                ],
            )
            .unwrap();
        assert!(
            sum.to_f32().iter().all(|x| x.to_bits() == 0),
            "(-0 + -0) + absent-bias(+0) must produce +0"
        );
        assert_eq!(omitted.to_f32(), [-123.]);
        assert_eq!(
            inv.to_f32()[0].to_bits(),
            (1.0f32 / 1e-5f32.sqrt()).to_bits()
        );
    }

    #[test]
    fn layernorm_strided_half_operands_and_outputs_preserve_padding() {
        let values = [1., 2., 3., 4., 2., 3., 4., 5.];
        let scales = [1., 2., 0.5, 1.5];
        let padded = values
            .into_iter()
            .flat_map(|x| [x, 123.])
            .collect::<Vec<_>>();
        let padded_scale = scales
            .into_iter()
            .flat_map(|x| [x, 456.])
            .collect::<Vec<_>>();
        let x = Owned::f16(&[2, 8], &padded).with_view(&[2, 4], &[8, 2]);
        let scale = Owned::f16(&[8], &padded_scale).with_view(&[4], &[2]);
        let mut y = Owned::f16(&[2, 8], &[-123.; 16]).with_view(&[2, 4], &[8, 2]);
        let mut mean = Owned::zeros_f32(&[2, 1]);
        let mut inv = Owned::zeros_f32(&[2, 1]);
        standard()
            .execute_prepared(
                &[x.view(), scale.view()],
                &mut [y.view_mut(), mean.view_mut(), inv.view_mut()],
            )
            .unwrap();
        for (g, row) in values.chunks_exact(4).enumerate() {
            let m = row.iter().map(|&x| f64::from(x)).sum::<f64>() / 4.;
            let variance = row.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>() / 4.;
            let inverse = 1. / (variance + 1e-5).sqrt();
            assert!((f64::from(mean.to_f32()[g]) - m).abs() < 1e-6);
            assert!((f64::from(inv.to_f32()[g]) - inverse).abs() < 1e-6);
            for e in 0..4 {
                let expected =
                    half::f16::from_f64((f64::from(row[e]) - m) * inverse * f64::from(scales[e]))
                        .to_bits();
                assert_eq!(y.to_u16_bits()[(g * 4 + e) * 2], expected);
                assert_eq!(
                    y.to_u16_bits()[(g * 4 + e) * 2 + 1],
                    half::f16::from_f32(-123.).to_bits()
                );
            }
        }
    }

    #[test]
    fn governed_layernorm_and_skip_share_one_warm_lane_without_issuer_callbacks() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::Arc;
        let books = Arc::new(RecordingGovernor::new_host(80));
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
        let x = Owned::f32(&[2, 4], &[1., 2., 3., 4., 2., 3., 4., 5.]);
        let skip = Owned::f32(&[2, 4], &[0.5, -1., 1., 0., 1., 0., -1., 2.]);
        let scale = Owned::f32(&[4], &[1.; 4]);
        let scalar = Owned::f32(&[], &[1.]);
        let group = Owned::f32(&[2, 1], &[1., 2.]);
        let scalar_inputs = [x.view(), scalar.view()];
        let group_inputs = [x.view(), group.view()];
        let scalar_meta = metadata(&scalar_inputs);
        let group_meta = metadata(&group_inputs);
        let ordinary = [x.view(), scale.view()];
        let residual = [x.view(), skip.view(), scale.view()];
        let ordinary_meta = metadata(&ordinary);
        let residual_meta = metadata(&residual);
        let kernels = [standard(), LayerNormKernel::skip(1e-5)];
        let outputs = [
            OutputMetadata::tensor(DataType::Float32, &[2, 4]),
            OutputMetadata::tensor(DataType::Float32, &[2, 1]),
            OutputMetadata::tensor(DataType::Float32, &[2, 1]),
            OutputMetadata::tensor(DataType::Float32, &[2, 4]),
        ];
        let request = kernels[1]
            .workspace_requirement(&residual_meta, &outputs)
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(request.capacity.minimum(), 80);
        let first = provider
            .allocate_workspace(
                onnx_runtime_ep_api::CapacityRange::exact(80),
                request.alignment,
                request.role(),
            )
            .unwrap();
        let identity = first.managed_owner().unwrap().identity();
        assert!(
            provider
                .allocate_workspace(
                    onnx_runtime_ep_api::CapacityRange::exact(80),
                    request.alignment,
                    request.role()
                )
                .is_err()
        );
        provider.deallocate_workspace(first).unwrap();
        let before = (books.claims(), books.releases());
        drop(
            books
                .reserve(Tier::Host, 0, request.role(), HolderId::new(99))
                .unwrap(),
        );
        books.probe_zero_release();
        assert_eq!(
            (books.claims(), books.releases()),
            (before.0 + 1, before.1 + 1)
        );
        let calls = (books.claims(), books.releases());
        let mut y = Owned::zeros_f32(&[2, 4]);
        let mut mean = Owned::zeros_f32(&[2, 1]);
        let mut inv = Owned::zeros_f32(&[2, 1]);
        let mut sum = Owned::zeros_f32(&[2, 4]);
        for i in 0..4096 {
            let (which, inputs, meta, nout) = match i % 4 {
                0 => (0, &ordinary[..], &ordinary_meta[..], 3),
                1 => (1, &residual[..], &residual_meta[..], 4),
                2 => (0, &scalar_inputs[..], &scalar_meta[..], 3),
                _ => (0, &group_inputs[..], &group_meta[..], 3),
            };
            let request = kernels[which]
                .workspace_requirement_for_execution(inputs, &[], meta, &outputs[..nout], None)
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(request.capacity.minimum(), if which == 0 { 48 } else { 80 });
            let mut allocation = provider
                .allocate_workspace(
                    onnx_runtime_ep_api::CapacityRange::exact(
                        (request.capacity.minimum() as usize) as u64,
                    ),
                    request.alignment,
                    request.role(),
                )
                .unwrap();
            assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
            let view = WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(allocation.as_mut_ptr()),
                allocation.len(),
            );
            let mut out = [
                y.view_mut(),
                mean.view_mut(),
                inv.view_mut(),
                sum.view_mut(),
            ];
            kernels[which]
                .execute_in_context(
                    inputs,
                    &mut out[..nout],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
                )
                .unwrap();
            provider.deallocate_workspace(allocation).unwrap();
        }
        assert_eq!(
            (books.claims(), books.releases()),
            calls,
            "including zero-byte callbacks"
        );
        assert_eq!(sum.to_f32(), [1.5, 1., 4., 4., 3., 3., 3., 7.]);
        for (g, row) in [1f32, 2., 3., 4., 2., 3., 4., 5.]
            .chunks_exact(4)
            .enumerate()
        {
            let mean = row.iter().sum::<f32>() / 4.;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.;
            let inv = 1. / (var + 1e-5).sqrt();
            for (e, &value) in row.iter().enumerate() {
                assert_eq!(
                    y.to_f32()[g * 4 + e].to_bits(),
                    ((value - mean) * inv * (g + 1) as f32).to_bits()
                );
            }
        }
        assert_eq!(books.used(Tier::Host), 80);
        assert_eq!(manager.process_used(Tier::Host), 80);
        pool.trim_idle(80).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    fn affine_fixtures(offset: f32) -> Vec<(Vec<usize>, Vec<f32>, Vec<f32>)> {
        let shapes: [&[usize]; 9] = [
            &[],
            &[4],
            &[3, 1],
            &[2, 1, 1],
            &[1, 3, 1],
            &[3, 4],
            &[2, 3, 4],
            &[1, 1, 1],
            &[1, 3, 4],
        ];
        shapes
            .iter()
            .enumerate()
            .map(|(case, shape)| {
                let n = shape.iter().product::<usize>();
                let values = (0..n)
                    .map(|i| offset + i as f32 * 0.125)
                    .collect::<Vec<_>>();
                let mut expanded = Vec::new();
                for batch in 0..2 {
                    for row in 0..3 {
                        for column in 0..4 {
                            let index = match case {
                                0 | 7 => 0,
                                1 => column,
                                2 | 4 => row,
                                3 => batch,
                                5 | 8 => row * 4 + column,
                                6 => batch * 12 + row * 4 + column,
                                _ => unreachable!(),
                            };
                            expanded.push(values[index]);
                        }
                    }
                }
                (shape.to_vec(), values, expanded)
            })
            .collect()
    }

    #[test]
    fn layernorm_affine_broadcast_matrix_matches_independent_f64_coordinates() {
        let values = (0..24)
            .map(|i| (i as f32 * 0.375).sin() * 3. + i as f32 * 0.125)
            .collect::<Vec<_>>();
        let x = Owned::f32(&[2, 3, 4], &values);
        let scales = affine_fixtures(0.5);
        let biases = affine_fixtures(-0.25);
        let mut cells = 0;
        for raw_axis in [-3, -2, -1, 0, 1, 2] {
            let axis = if raw_axis < 0 {
                (raw_axis + 3) as usize
            } else {
                raw_axis as usize
            };
            let width = [2, 3, 4][axis..].iter().product::<usize>();
            let groups = 24 / width;
            let mut reduced = [2, 3, 4];
            reduced[axis..].fill(1);
            for (ss, sv, se) in &scales {
                for (bs, bv, be) in &biases {
                    let scale = Owned::f32(ss, sv);
                    let bias = Owned::f32(bs, bv);
                    let mut y = Owned::zeros_f32(&[2, 3, 4]);
                    let mut mean = Owned::zeros_f32(&reduced);
                    let mut inv = Owned::zeros_f32(&reduced);
                    let kernel = LayerNormKernel {
                        axis: raw_axis,
                        epsilon: 1e-5,
                        kind: LayerNormKind::Standard,
                    };
                    let inputs = [x.view(), scale.view(), bias.view()];
                    let outputs = [
                        OutputMetadata::from_view(&y.view_mut()),
                        OutputMetadata::from_view(&mean.view_mut()),
                        OutputMetadata::from_view(&inv.view_mut()),
                    ];
                    let request = kernel
                        .workspace_requirement(&metadata(&inputs), &outputs)
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    assert_eq!(
                        request.capacity.minimum(),
                        ((24 + 2 * groups) * 4) as u64,
                        "coefficients never expand into workspace"
                    );
                    kernel
                        .execute_prepared(
                            &inputs,
                            &mut [y.view_mut(), mean.view_mut(), inv.view_mut()],
                        )
                        .unwrap();
                    let actual = y.to_f32();
                    let means = mean.to_f32();
                    let inverses = inv.to_f32();
                    for (g, row) in values.chunks_exact(width).enumerate() {
                        let m = row.iter().map(|&x| f64::from(x)).sum::<f64>() / width as f64;
                        let v = row.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>()
                            / width as f64;
                        let r = 1. / (v + 1e-5).sqrt();
                        assert!((f64::from(means[g]) - m).abs() < 1e-5);
                        assert!((f64::from(inverses[g]) - r).abs() < 1e-5);
                        for (e, &value) in row.iter().enumerate() {
                            let flat = g * width + e;
                            let expected = (f64::from(value) - m) * r * f64::from(se[flat])
                                + f64::from(be[flat]);
                            assert!(
                                (f64::from(actual[flat]) - expected).abs() < 2e-5,
                                "axis={raw_axis}, Scale={ss:?}, B={bs:?}, lane={flat}: {} vs {expected}",
                                actual[flat]
                            );
                        }
                    }
                    cells += 1;
                }
            }
        }
        assert_eq!(cells, 486);
    }

    #[test]
    fn equal_parameter_and_normalized_counts_do_not_imply_row_local_coefficients() {
        let x = Owned::f32(&[2, 2], &[-1., 1., -1., 1.]);
        let group = Owned::f32(&[2, 1], &[10., 20.]);
        let unit = Owned::f32(&[2], &[1., 1.]);
        let zero = Owned::f32(&[], &[0.]);
        let mut y = Owned::zeros_f32(&[2, 2]);
        let kernel = LayerNormKernel {
            axis: -1,
            epsilon: 0.,
            kind: LayerNormKind::Standard,
        };
        kernel
            .execute_prepared(&[x.view(), group.view(), zero.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), [-10., 10., -20., 20.]);
        kernel
            .execute_prepared(&[x.view(), unit.view(), group.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), [9., 11., 19., 21.]);
    }

    #[test]
    fn affine_shape_refusals_keep_empty_guards_and_skip_contract() {
        let x = Owned::f32(&[2, 4], &[1.; 8]);
        let scale = Owned::f32(&[4], &[1.; 4]);
        let mut y = Owned::f32(&[2, 4], &[-123.; 8]);
        for shape in [&[2usize, 2][..], &[4, 1][..], &[1, 1, 4][..]] {
            let parameter = Owned::f32(shape, &vec![1.; shape.iter().product()]);
            for slot in [1, 2] {
                let inputs = if slot == 1 {
                    [x.view(), parameter.view(), scale.view()]
                } else {
                    [x.view(), scale.view(), parameter.view()]
                };
                let error = standard()
                    .execute_prepared(&inputs, &mut [y.view_mut()])
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains(&format!("affine input {slot}"))
                        && error.contains("cannot broadcast"),
                    "{error}"
                );
                assert_eq!(y.to_f32(), [-123.; 8]);
            }
        }
        let empty = TensorMetadata::new(DataType::Float32, &[0, 4], true);
        let incompatible = TensorMetadata::new(DataType::Float32, &[2, 1], true);
        assert!(
            standard()
                .workspace_requirement(&[empty, incompatible], &[])
                .unwrap_err()
                .to_string()
                .contains("cannot broadcast")
        );
        let huge_shape = [1, isize::MAX as usize / 4 + 1];
        let huge = TensorMetadata::new(DataType::Float32, &huge_shape, true);
        let scalar = TensorMetadata::new(DataType::Float32, &[], true);
        assert!(
            standard()
                .workspace_requirement(&[huge, scalar], &[])
                .unwrap_err()
                .to_string()
                .contains("Y staging")
        );
        let scalar = Owned::f32(&[], &[1.]);
        assert!(
            LayerNormKernel::skip(1e-5)
                .execute_prepared(&[x.view(), x.view(), scalar.view()], &mut [y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("expected 4")
        );
    }

    fn affine_owned(dtype: DataType, shape: &[usize], data: &[f32]) -> Owned {
        match dtype {
            DataType::Float16 => Owned::f16(shape, data),
            DataType::BFloat16 => Owned::bf16(shape, data),
            DataType::Float32 => Owned::f32(shape, data),
            DataType::Float64 => Owned::f64(
                shape,
                &data.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
            ),
            _ => unreachable!(),
        }
    }
    fn affine_values(value: &Owned) -> Vec<f32> {
        match value.dtype {
            DataType::Float16 => value.to_f16_as_f32(),
            DataType::BFloat16 => value.to_bf16_as_f32(),
            DataType::Float32 => value.to_f32(),
            DataType::Float64 => value.to_f64().into_iter().map(|x| x as f32).collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn broadcast_affine_preserves_supported_storage_dtypes_and_strided_half_io() {
        let values = (0..24).map(|i| i as f32 - 12.).collect::<Vec<_>>();
        for dtype in [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float32,
            DataType::Float64,
        ] {
            let x = affine_owned(dtype, &[2, 3, 4], &values);
            let scale = affine_owned(dtype, &[2, 1, 1], &[0.5, 1.5]);
            let bias = affine_owned(dtype, &[3, 1], &[-0.125, 0.25, -0.5]);
            let mut y = Owned::zeros(dtype, &[2, 3, 4]);
            let kernel = LayerNormKernel {
                axis: 1,
                epsilon: 1e-5,
                kind: LayerNormKind::Standard,
            };
            kernel
                .execute_prepared(&[x.view(), scale.view(), bias.view()], &mut [y.view_mut()])
                .unwrap();
            for (g, row) in values.chunks_exact(12).enumerate() {
                let m = row.iter().map(|&x| f64::from(x)).sum::<f64>() / 12.;
                let v = row.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>() / 12.;
                let r = 1. / (v + 1e-5).sqrt();
                for (e, &x) in row.iter().enumerate() {
                    let want = (f64::from(x) - m) * r * [0.5, 1.5][g] + [-0.125, 0.25, -0.5][e / 4];
                    let got = affine_values(&y)[g * 12 + e];
                    let tolerance = if dtype == DataType::BFloat16 {
                        0.02
                    } else if dtype == DataType::Float16 {
                        0.002
                    } else {
                        1e-5
                    };
                    assert!(
                        (f64::from(got) - want).abs() < tolerance,
                        "{dtype:?} {got} vs {want}"
                    );
                }
            }
        }
        let padded = values.iter().flat_map(|&x| [x, 123.]).collect::<Vec<_>>();
        let x = Owned::f16(&[2, 3, 8], &padded).with_view(&[2, 3, 4], &[24, 8, 2]);
        let scale = Owned::f16(&[6], &[1., 456., 2., 456., 0.5, 456.]).with_view(&[3, 1], &[2, 1]);
        let bias = Owned::f16(&[], &[-0.25]);
        let mut y = Owned::f16(&[2, 3, 8], &[-123.; 48]).with_view(&[2, 3, 4], &[24, 8, 2]);
        let kernel = LayerNormKernel {
            axis: 1,
            epsilon: 1e-5,
            kind: LayerNormKind::Standard,
        };
        kernel
            .execute_prepared(&[x.view(), scale.view(), bias.view()], &mut [y.view_mut()])
            .unwrap();
        let physical = y.to_f16_as_f32();
        for (g, row) in values.chunks_exact(12).enumerate() {
            let m = row.iter().map(|&x| f64::from(x)).sum::<f64>() / 12.;
            let v = row.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>() / 12.;
            let r = 1. / (v + 1e-5).sqrt();
            for (e, &x) in row.iter().enumerate() {
                let want = (f64::from(x) - m) * r * [1., 2., 0.5][e / 4] - 0.25;
                assert!((f64::from(physical[(g * 12 + e) * 2]) - want).abs() < 0.002);
                assert_eq!(physical[(g * 12 + e) * 2 + 1], -123.);
            }
        }
    }

    #[test]
    fn broadcast_coefficients_can_alias_output_without_early_overwrite() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        let values = (0..24).map(|i| i as f32 - 12.).collect::<Vec<_>>();
        let x = Owned::f32(&[2, 3, 4], &values);
        let scale = Owned::f32(&[2, 1, 1], &[0.5, 1.5]);
        let bias = Owned::f32(&[3, 1], &[-0.125, 0.25, -0.5]);
        let mut y = Owned::zeros_f32(&[2, 3, 4]);
        let kernel = LayerNormKernel {
            axis: 1,
            epsilon: 1e-5,
            kind: LayerNormKind::Standard,
        };
        kernel
            .execute_prepared(&[x.view(), scale.view(), bias.view()], &mut [y.view_mut()])
            .unwrap();
        let expected = y.to_f32();
        for slot in 0..3 {
            let mut shared = values.clone();
            let source = if slot == 0 {
                &values[..]
            } else if slot == 1 {
                &[0.5, 1.5][..]
            } else {
                &[-0.125, 0.25, -0.5][..]
            };
            shared[..source.len()].copy_from_slice(source);
            let ptr = shared.as_mut_ptr();
            let mut inputs = [x.view(), scale.view(), bias.view()];
            let (shape, strides): (&[usize], &[i64]) = match slot {
                0 => (&[2, 3, 4], &[12, 4, 1]),
                1 => (&[2, 1, 1], &[1, 1, 1]),
                _ => (&[3, 1], &[1, 1]),
            };
            inputs[slot] = TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Float32,
                shape,
                strides,
                DeviceId::cpu(),
            );
            let out = TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Float32,
                &[2, 3, 4],
                &[12, 4, 1],
                DeviceId::cpu(),
            );
            kernel.execute_prepared(&inputs, &mut [out]).unwrap();
            assert_eq!(shared, expected);
        }
    }

    #[test]
    fn layernorm_serial_uninit_direct_write_and_numerical_edge_cases() {
        use onnx_runtime_ep_api::DevicePtrMut;
        use onnx_runtime_ir::DeviceId;

        // Small serial shape (< MIN_PARALLEL_LAYERNORM_ELEMENTS) exercises
        // genuinely uninitialized `MaybeUninit<f32>` direct writes without
        // touching OS topology discovery (Miri-portable on macOS and Linux).
        let groups = 2usize;
        let norm_size = 19usize;
        let count = groups * norm_size;
        let x_data: Vec<f32> = (0..count).map(|i| (i as f32 - 19.0) * 0.25).collect();
        let scale_data: Vec<f32> = (0..norm_size).map(|i| 0.5 + i as f32 * 0.1).collect();
        let beta_data: Vec<f32> = (0..norm_size).map(|i| -0.25 + i as f32 * 0.05).collect();
        let x = Owned::f32(&[groups, norm_size], &x_data);
        let scale = Owned::f32(&[norm_size], &scale_data);
        let beta = Owned::f32(&[norm_size], &beta_data);

        let mut uninit_out: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); count];
        let out_shape = [groups, norm_size];
        let out_strides = [norm_size as i64, 1];
        let y_uninit_view = TensorMut::new(
            DevicePtrMut(uninit_out.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let poison = 0x7fc0_beef_u32;
        let mut ws_backing = vec![poison; count];
        let ws = WorkspaceView::new(
            DevicePtrMut(ws_backing.as_mut_ptr().cast()),
            count * size_of::<f32>(),
        );
        standard()
            .execute_in_context(
                &[x.view(), scale.view(), beta.view()],
                &mut [y_uninit_view],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(ws), None),
            )
            .unwrap();
        assert!(ws_backing.iter().all(|&v| v == poison));
        let direct_got: Vec<f32> = uninit_out
            .into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        let mut y_staged = Owned::zeros_f32(&[groups, norm_size]);
        let mut mean_out = Owned::zeros_f32(&[groups, 1]);
        let mut inv_out = Owned::zeros_f32(&[groups, 1]);
        standard()
            .execute_prepared(
                &[x.view(), scale.view(), beta.view()],
                &mut [y_staged.view_mut(), mean_out.view_mut(), inv_out.view_mut()],
            )
            .unwrap();
        assert_eq!(
            direct_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y_staged
                .to_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );

        // Constant rows across Float32, Float16, and BFloat16 (including prime
        // widths like 3 and 7) must normalize to exact zero (no reciprocal drift).
        for (dtype, width, val) in [
            (DataType::Float32, 3usize, 0.1f32),
            (DataType::Float16, 7, 60_000.0f32),
            (DataType::BFloat16, 7, 43_776.0f32),
        ] {
            // `half::f16::from_f32` uses inline `fcvt` assembly on AArch64, which
            // Miri cannot execute; x86_64 Miri and all native runs exercise it.
            if cfg!(all(target_arch = "aarch64", miri)) && dtype == DataType::Float16 {
                continue;
            }
            let cx = affine_owned(dtype, &[1, width], &vec![val; width]);
            let cs = affine_owned(dtype, &[width], &vec![1.0; width]);
            let mut cy = Owned::zeros(dtype, &[1, width]);
            let mut cm = Owned::zeros_f32(&[1, 1]);
            let mut ci = Owned::zeros_f32(&[1, 1]);
            standard()
                .execute_prepared(
                    &[cx.view(), cs.view()],
                    &mut [cy.view_mut(), cm.view_mut(), ci.view_mut()],
                )
                .unwrap();
            assert_eq!(cm.to_f32()[0], val, "{dtype:?} width={width}");
            assert!(
                affine_values(&cy).iter().all(|&v| v == 0.0),
                "{dtype:?} width={width}: constant row produced {:?}",
                affine_values(&cy)
            );
        }

        // Opposing extreme values must cancel in f64 fallback instead of turning
        // into NaN from intermediate lane overflow.
        let mut extreme = vec![0.0f32; 32];
        extreme[0] = 2e38;
        extreme[1] = -2e38;
        extreme[16] = 2e38;
        extreme[17] = -2e38;
        let ex = Owned::f32(&[1, 32], &extreme);
        let es = Owned::f32(&[32], &[1.0; 32]);
        let mut ey = Owned::zeros_f32(&[1, 32]);
        let mut em = Owned::zeros_f32(&[1, 1]);
        standard()
            .execute_prepared(&[ex.view(), es.view()], &mut [ey.view_mut(), em.view_mut()])
            .unwrap();
        assert_eq!(em.to_f32()[0], 0.0);
        assert!(ey.to_f32().iter().all(|v| !v.is_nan()));

        // All-`-0.0` row preserves `Mean = -0.0` and `Y = +0.0` (`(-0.0 - -0.0) * inv_std`).
        for width in [1usize, 4, 16, 32, 65] {
            let nx = Owned::f32(&[1, width], &vec![-0.0f32; width]);
            let ns = Owned::f32(&[width], &vec![1.0f32; width]);
            let mut ny = Owned::zeros_f32(&[1, width]);
            let mut nm = Owned::zeros_f32(&[1, 1]);
            standard()
                .execute_prepared(&[nx.view(), ns.view()], &mut [ny.view_mut(), nm.view_mut()])
                .unwrap();
            assert_eq!(
                nm.to_f32()[0].to_bits(),
                (-0.0f32).to_bits(),
                "width={width}: mean of all -0.0 must be -0.0"
            );
            assert!(
                ny.to_f32().iter().all(|v| v.to_bits() == 0),
                "width={width}: Y of all -0.0 must be +0.0"
            );
        }

        // Absent-bias `-0.0 + -0.0 + 0.0 == +0.0` across SIMD blocks and scalar tails.
        let skip_kernel = LayerNormKernel::skip(1e-5);
        for width in [1usize, 4, 7, 16, 19, 33, 67] {
            let neg = Owned::f32(&[1, width], &vec![-0.0f32; width]);
            let ones = Owned::f32(&[width], &vec![1.0f32; width]);
            let mut y = Owned::zeros_f32(&[1, width]);
            let mut sum = Owned::f32(&[1, width], &vec![-1.0f32; width]);
            let mut mean = Owned::zeros_f32(&[1, 1]);
            let mut inv = Owned::zeros_f32(&[1, 1]);
            skip_kernel
                .execute_prepared(
                    &[neg.view(), neg.view(), ones.view()],
                    &mut [
                        y.view_mut(),
                        mean.view_mut().mark_absent(),
                        inv.view_mut().mark_absent(),
                        sum.view_mut(),
                    ],
                )
                .unwrap();
            assert!(
                sum.to_f32().iter().all(|v| v.to_bits() == 0),
                "width {width}: absent bias must preserve +0.0 bits"
            );
        }

        // NaN propagation across vector and tail lanes.
        for pos in [0usize, 3, 4, 7, 8, 15, 16, 18] {
            let mut row = vec![1.0f32; 19];
            row[pos] = f32::NAN;
            let x = Owned::f32(&[1, 19], &row);
            let s = Owned::f32(&[19], &[1.0; 19]);
            let mut y = Owned::zeros_f32(&[1, 19]);
            standard()
                .execute_prepared(&[x.view(), s.view()], &mut [y.view_mut()])
                .unwrap();
            assert!(
                y.to_f32().iter().all(|v| v.is_nan()),
                "NaN at pos {pos} must propagate across the normalized row"
            );
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn layernorm_direct_write_and_parallel_prefill_preserve_uninit_safety_and_untouched_workspace()
    {
        use onnx_runtime_ep_api::DevicePtrMut;
        use onnx_runtime_ir::DeviceId;

        let groups = 64usize;
        let norm_size = 513usize; // crosses 16K parallel threshold and all SIMD tails
        let count = groups * norm_size;
        let x_data: Vec<f32> = (0..count)
            .map(|i| ((i * 29 % 199) as f32 - 99.0) * 0.03125)
            .collect();
        let scale_data: Vec<f32> = (0..norm_size)
            .map(|i| 0.5 + (i % 17) as f32 * 0.0625)
            .collect();
        let beta_data: Vec<f32> = (0..norm_size)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();

        let x = Owned::f32(&[groups, norm_size], &x_data);
        let scale = Owned::f32(&[norm_size], &scale_data);
        let beta = Owned::f32(&[norm_size], &beta_data);

        // Truly uninitialized output buffer (simulates fresh HostAllocator memory).
        let mut uninit_out: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); count];
        let out_shape = [groups, norm_size];
        let out_strides = [norm_size as i64, 1];
        let y_uninit_view = TensorMut::new(
            DevicePtrMut(uninit_out.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );

        let poison = 0x7fc0_beef_u32;
        let mut ws_backing = vec![poison; count];
        let ws = WorkspaceView::new(
            DevicePtrMut(ws_backing.as_mut_ptr().cast()),
            count * size_of::<f32>(),
        );
        standard()
            .execute_in_context(
                &[x.view(), scale.view(), beta.view()],
                &mut [y_uninit_view],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(ws), None),
            )
            .unwrap();
        assert!(
            ws_backing.iter().all(|&v| v == poison),
            "direct-write fast path must leave workspace untouched"
        );

        // SAFETY: `execute_in_context` initialized all `count` slots.
        let direct_got: Vec<f32> = uninit_out
            .into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();

        // Compare bit-for-bit against the workspace-staged stats path and closely against f64.
        let mut y_staged = Owned::zeros_f32(&[groups, norm_size]);
        let mut mean_out = Owned::zeros_f32(&[groups, 1]);
        let mut inv_out = Owned::zeros_f32(&[groups, 1]);
        standard()
            .execute_prepared(
                &[x.view(), scale.view(), beta.view()],
                &mut [y_staged.view_mut(), mean_out.view_mut(), inv_out.view_mut()],
            )
            .unwrap();
        assert_eq!(
            direct_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y_staged
                .to_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "parallel direct-write and staged stats paths must be bit-identical"
        );

        for g in 0..groups {
            let row = &x_data[g * norm_size..(g + 1) * norm_size];
            let m = row.iter().map(|&v| f64::from(v)).sum::<f64>() / norm_size as f64;
            let v = row.iter().map(|&v| (f64::from(v) - m).powi(2)).sum::<f64>() / norm_size as f64;
            let inv = 1.0 / (v + 1e-5_f64).sqrt();
            for e in 0..norm_size {
                let want = (f64::from(row[e]) - m) * inv * f64::from(scale_data[e])
                    + f64::from(beta_data[e]);
                let got = f64::from(direct_got[g * norm_size + e]);
                assert!(
                    (got - want).abs() < 1e-5,
                    "group {g} elem {e}: got {got} vs f64 {want}"
                );
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn skip_layernorm_parallel_tail_widths_and_non_finite_values() {
        let kernel = LayerNormKernel::skip(1e-5);
        // Parallel path (>16K elements, 64 groups over 32-row min chunks = 2+ worker tasks)
        // with non-multiple-of-16 width, with/without bias, and with/without output 3 (sum).
        let groups = 64usize;
        let norm_size = 515usize;
        let count = groups * norm_size;
        let x_data: Vec<f32> = (0..count)
            .map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.0625)
            .collect();
        let skip_data: Vec<f32> = (0..count)
            .map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.0625)
            .collect();
        let scale_data: Vec<f32> = (0..norm_size)
            .map(|i| 0.75 + (i % 13) as f32 * 0.05)
            .collect();
        let beta_data: Vec<f32> = (0..norm_size)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
            .collect();
        let bias_data: Vec<f32> = (0..norm_size)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.02)
            .collect();

        let x = Owned::f32(&[groups, norm_size], &x_data);
        let skip = Owned::f32(&[groups, norm_size], &skip_data);
        let scale = Owned::f32(&[norm_size], &scale_data);
        let beta = Owned::f32(&[norm_size], &beta_data);
        let bias = Owned::f32(&[norm_size], &bias_data);

        for with_bias in [false, true] {
            let mut y = Owned::zeros_f32(&[groups, norm_size]);
            let mut y_no_sum = Owned::zeros_f32(&[groups, norm_size]);
            let mut y_with_stats = Owned::zeros_f32(&[groups, norm_size]);
            let mut sum = Owned::zeros_f32(&[groups, norm_size]);
            let mut mean = Owned::zeros_f32(&[groups, 1]);
            let mut inv = Owned::zeros_f32(&[groups, 1]);
            let inputs_with = [
                x.view(),
                skip.view(),
                scale.view(),
                beta.view(),
                bias.view(),
            ];
            let inputs_without = [x.view(), skip.view(), scale.view(), beta.view()];
            let active_inputs: &[TensorView] = if with_bias {
                &inputs_with
            } else {
                &inputs_without
            };
            kernel
                .execute_prepared(
                    active_inputs,
                    &mut [
                        y.view_mut(),
                        mean.view_mut().mark_absent(),
                        inv.view_mut().mark_absent(),
                        sum.view_mut(),
                    ],
                )
                .unwrap();
            // Omitting output 3 (`sum`) must produce bit-identical `Y`.
            kernel
                .execute_prepared(active_inputs, &mut [y_no_sum.view_mut()])
                .unwrap();
            assert_eq!(
                y.to_f32().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                y_no_sum
                    .to_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "with_bias={with_bias}: omitting sum output must not alter Y"
            );
            // Requesting optional stats must produce bit-identical `Y`.
            kernel
                .execute_prepared(
                    active_inputs,
                    &mut [y_with_stats.view_mut(), mean.view_mut(), inv.view_mut()],
                )
                .unwrap();
            assert_eq!(
                y.to_f32().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                y_with_stats
                    .to_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "with_bias={with_bias}: requesting optional stats must not alter Y"
            );
            let got_y = y.to_f32();
            let got_sum = sum.to_f32();
            for g in 0..groups {
                let mut row_sum = Vec::with_capacity(norm_size);
                for (e, &bias_elem) in bias_data.iter().enumerate() {
                    let idx = g * norm_size + e;
                    let s = x_data[idx] + skip_data[idx] + if with_bias { bias_elem } else { 0.0 };
                    assert_eq!(got_sum[idx].to_bits(), s.to_bits());
                    row_sum.push(s);
                }
                let m = row_sum.iter().map(|&v| f64::from(v)).sum::<f64>() / norm_size as f64;
                let v = row_sum
                    .iter()
                    .map(|&v| (f64::from(v) - m).powi(2))
                    .sum::<f64>()
                    / norm_size as f64;
                let r = 1.0 / (v + 1e-5_f64).sqrt();
                for e in 0..norm_size {
                    let want = (f64::from(row_sum[e]) - m) * r * f64::from(scale_data[e])
                        + f64::from(beta_data[e]);
                    assert!(
                        (f64::from(got_y[g * norm_size + e]) - want).abs() < 2e-5,
                        "with_bias={with_bias} g={g} e={e}"
                    );
                }
            }
        }

        // Absent-bias `-0.0 + -0.0 + 0.0 == +0.0` across SIMD blocks and scalar tails.
        for width in [1usize, 4, 7, 16, 19, 33, 67] {
            let neg = Owned::f32(&[1, width], &vec![-0.0f32; width]);
            let ones = Owned::f32(&[width], &vec![1.0f32; width]);
            let mut y = Owned::zeros_f32(&[1, width]);
            let mut sum = Owned::f32(&[1, width], &vec![-1.0f32; width]);
            let mut mean = Owned::zeros_f32(&[1, 1]);
            let mut inv = Owned::zeros_f32(&[1, 1]);
            kernel
                .execute_prepared(
                    &[neg.view(), neg.view(), ones.view()],
                    &mut [
                        y.view_mut(),
                        mean.view_mut().mark_absent(),
                        inv.view_mut().mark_absent(),
                        sum.view_mut(),
                    ],
                )
                .unwrap();
            assert!(
                sum.to_f32().iter().all(|v| v.to_bits() == 0),
                "width {width}: absent bias must preserve +0.0 bits"
            );
        }

        // NaN propagation across vector and tail lanes.
        for pos in [0usize, 3, 4, 7, 8, 15, 16, 18] {
            let mut row = vec![1.0f32; 19];
            row[pos] = f32::NAN;
            let x = Owned::f32(&[1, 19], &row);
            let s = Owned::f32(&[19], &[1.0; 19]);
            let mut y = Owned::zeros_f32(&[1, 19]);
            standard()
                .execute_prepared(&[x.view(), s.view()], &mut [y.view_mut()])
                .unwrap();
            assert!(
                y.to_f32().iter().all(|v| v.is_nan()),
                "NaN at pos {pos} must propagate across the normalized row"
            );
        }
    }

    #[test]
    #[ignore = "timing micro-bench; run explicitly"]
    fn bench_layernorm_row() {
        use std::hint::black_box;
        use std::time::Instant;

        let groups = 64usize;
        let norm_size = 1024usize;
        let count = groups * norm_size;
        let x_data: Vec<f32> = (0..count)
            .map(|i| ((i * 29 % 199) as f32 - 99.0) * 0.03125)
            .collect();
        let scale_data: Vec<f32> = (0..norm_size)
            .map(|i| 0.5 + (i % 17) as f32 * 0.0625)
            .collect();
        let beta_data: Vec<f32> = (0..norm_size)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
            .collect();
        let x = Owned::f32(&[groups, norm_size], &x_data);
        let scale = Owned::f32(&[norm_size], &scale_data);
        let beta = Owned::f32(&[norm_size], &beta_data);
        let mut y = Owned::zeros_f32(&[groups, norm_size]);
        let mut ws_backing = vec![0.0f32; count];
        let ws = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(ws_backing.as_mut_ptr().cast()),
            count * size_of::<f32>(),
        );
        let kernel = standard();

        // Scalar serial baseline for direct comparison.
        let mut y_scalar = vec![0.0f32; count];
        let run_scalar = |out: &mut [f32]| {
            for (g, slice) in x_data.chunks_exact(norm_size).enumerate() {
                let base = g * norm_size;
                let mean = slice.iter().sum::<f32>() / norm_size as f32;
                let var =
                    slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / norm_size as f32;
                let inv_std = 1.0 / (var + 1e-5f32).sqrt();
                for e in 0..norm_size {
                    out[base + e] = ((slice[e] - mean) * inv_std) * scale_data[e] + beta_data[e];
                }
            }
        };

        let iters = 2_000;
        for _ in 0..100 {
            run_scalar(black_box(&mut y_scalar));
            kernel
                .execute_in_context(
                    black_box(&[x.view(), scale.view(), beta.view()]),
                    &mut [y.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(ws), None),
                )
                .unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_scalar(black_box(&mut y_scalar));
        }
        let scalar_us = t0.elapsed().as_nanos() as f64 / (iters as f64 * 1000.0);

        let t1 = Instant::now();
        for _ in 0..iters {
            kernel
                .execute_in_context(
                    black_box(&[x.view(), scale.view(), beta.view()]),
                    &mut [y.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(ws), None),
                )
                .unwrap();
        }
        let fast_us = t1.elapsed().as_nanos() as f64 / (iters as f64 * 1000.0);
        println!(
            "LayerNorm([64, 1024]): scalar-serial {scalar_us:.2} us/call, \
             direct-SIMD-parallel {fast_us:.2} us/call ({:.2}x)",
            scalar_us / fast_us
        );
    }
}
