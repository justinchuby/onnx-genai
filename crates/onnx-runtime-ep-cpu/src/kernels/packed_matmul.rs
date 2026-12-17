//! Dense projection that reads packed weights a block at a time.
use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceExecutionPreparation, WorkspacePreparation,
    resources::KernelExecutionContext,
};
use onnx_runtime_ir::{
    DataType, Node,
    dequantize_packed::Metadata,
    packed_matmul::{HALF_OP, OP, half_metadata},
};

use super::{
    half_gemm::HalfFormat,
    host_rows::{Rows, validate_float_host_storage},
    packed_bank,
    typed_workspace::TypedWorkspace,
};

const FLOAT_COMPUTE: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
pub(super) const INPUT_DTYPES: &[(usize, &[DataType])] =
    &[(0, FLOAT_COMPUTE), (1, &[DataType::Uint8])];
pub(super) const HALF_INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, FLOAT_COMPUTE),
    (1, &[DataType::Float16, DataType::BFloat16]),
];
pub(super) const OUTPUT_DTYPES: &[(usize, &[DataType])] = &[(0, FLOAT_COMPUTE)];

pub(super) struct Factory;

struct PackedMatMul {
    weights: Metadata,
    width: usize,
    depth: usize,
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{OP}: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let weights = Metadata::from_node(node).map_err(invalid)?;
        let &[width, depth] = weights.shape() else {
            return Err(invalid("set shape to [output_width, input_width]"));
        };
        if width == 0
            || depth == 0
            || !onnx_runtime_ir::gguf_functions::is_float_compute_dtype(weights.dtype())
        {
            return Err(invalid(
                "use positive weight dimensions and FLOAT/FLOAT16/BFLOAT16 projection",
            ));
        }
        Ok(Box::new(PackedMatMul {
            weights,
            width,
            depth,
        }))
    }
}

impl PackedMatMul {
    fn validate_shapes(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<usize> {
        let [x, packed] = inputs else {
            return Err(invalid("bind activation X and packed weights W"));
        };
        let Some((&depth, leading)) = x.shape.split_last() else {
            return Err(invalid("bind X with rank >= 1 ending with input_width"));
        };
        if depth != self.depth || !onnx_runtime_ir::gguf_functions::is_float_compute_dtype(x.dtype)
        {
            return Err(invalid(format!(
                "bind FLOAT/FLOAT16/BFLOAT16 X ending with input width {}",
                self.depth
            )));
        }
        let rows = onnx_runtime_ir::checked_numel(leading)
            .ok_or_else(|| invalid("X leading row count overflows"))?;
        match outputs {
            [] => {} // Workspace may be requested before allocating Y.
            [y] if onnx_runtime_ir::gguf_functions::is_float_compute_dtype(y.dtype)
                && y.shape.len() == x.shape.len()
                && y.shape[..leading.len()] == *leading
                && y.shape[leading.len()] == self.width => {}
            _ => {
                return Err(invalid(format!(
                    "bind FLOAT/FLOAT16/BFLOAT16 Y with leading shape {leading:?} and width {}",
                    self.width
                )));
            }
        }
        self.weights
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        Ok(rows)
    }

    fn plan(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<TypedWorkspace<f32, 2>> {
        let rows = self.validate_shapes(inputs, outputs)?;
        let elements = rows.checked_mul(self.width).ok_or_else(|| {
            invalid("output element count overflows; reduce projection dimensions")
        })?;
        let scratch = if rows == 0 {
            0
        } else {
            Rows::new(OP, "X", &inputs[0])?.scratch_len()
        };
        TypedWorkspace::new(OP, [("Y staging", elements), ("activation row", scratch)])
    }
}

impl Kernel for PackedMatMul {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        Ok(WorkspaceExecutionPreparation::Ready(
            self.plan(inputs, outputs)?.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let [y] = outputs else {
            return Err(invalid("bind one output Y"));
        };
        let rows_count = self.validate_shapes(inputs, std::slice::from_ref(y))?;
        let plan = self.plan(inputs, std::slice::from_ref(y))?;
        if rows_count == 0 {
            return Ok(());
        }
        let x = &inputs[0];
        let view = TensorView::new(
            DevicePtr(y.data.0.cast_const()),
            y.dtype,
            y.shape,
            y.strides,
            y.device,
        )
        .with_byte_offset(y.byte_offset);
        validate_float_host_storage(OP, "Y", &view)?;
        let rows = Rows::new(OP, "X", x)?;
        let packed = packed_bank::Prepared::new(OP, "W", &inputs[1], &self.weights)?;
        // SAFETY: execution workspace is exclusively loaned and disjoint from
        // every tensor. Publish Y only after all input reads have finished.
        unsafe {
            plan.with_buffers(context.workspace(), |[staged, scratch]| {
                let bank = packed.read();
                for (row, out) in staged.chunks_exact_mut(self.width).enumerate() {
                    bank.project(0, rows.get(row, scratch)?, out);
                }
                crate::dtype::write_dense_f32_narrow(OP, y, staged)
                    .map_err(|error| invalid(format!("cannot publish Y: {error}")))
            })
        }
    }
}

pub(super) struct HalfFactory;

struct HalfWeightMatMul {
    width: usize,
    depth: usize,
    weight_dtype: DataType,
}

fn invalid_half(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{HALF_OP}: {detail}"))
}

impl KernelFactory for HalfFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let ([width, depth], weight_dtype) = half_metadata(node).map_err(invalid_half)?;
        Ok(Box::new(HalfWeightMatMul {
            width,
            depth,
            weight_dtype,
        }))
    }
}

impl HalfWeightMatMul {
    fn validate_shapes(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<usize> {
        let [x, w] = inputs else {
            return Err(invalid_half("bind activation X and half weights W"));
        };
        let Some((&depth, leading)) = x.shape.split_last() else {
            return Err(invalid_half("X must have rank >= 1 ending with K"));
        };
        if !onnx_runtime_ir::gguf_functions::is_float_compute_dtype(x.dtype) || depth != self.depth
        {
            return Err(invalid_half(format!(
                "bind FLOAT/FLOAT16/BFLOAT16 X ending with K={}",
                self.depth
            )));
        }
        if w.dtype != self.weight_dtype || w.shape != [self.width, self.depth] {
            return Err(invalid_half(format!(
                "bind {:?} W with shape [{}, {}]",
                self.weight_dtype, self.width, self.depth
            )));
        }
        if !w.is_contiguous() {
            return Err(invalid_half("half weights W must be contiguous"));
        }
        let rows = onnx_runtime_ir::checked_numel(leading)
            .ok_or_else(|| invalid_half("X leading row count overflows"))?;
        match outputs {
            [] => {}
            [y] if onnx_runtime_ir::gguf_functions::is_float_compute_dtype(y.dtype)
                && y.shape.len() == x.shape.len()
                && y.shape[..leading.len()] == *leading
                && y.shape[leading.len()] == self.width => {}
            _ => {
                return Err(invalid_half(format!(
                    "bind FLOAT/FLOAT16/BFLOAT16 Y with leading shape {leading:?} and N={}",
                    self.width
                )));
            }
        }
        Ok(rows)
    }

    fn plan(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<TypedWorkspace<f32, 2>> {
        let rows = self.validate_shapes(inputs, outputs)?;
        let elements = rows
            .checked_mul(self.width)
            .ok_or_else(|| invalid_half("output element count overflows"))?;
        let scratch = if rows == 0 {
            0
        } else {
            Rows::new(HALF_OP, "X", &inputs[0])?.scratch_len()
        };
        TypedWorkspace::new(
            HALF_OP,
            [("Y staging", elements), ("activation row", scratch)],
        )
    }
}

impl Kernel for HalfWeightMatMul {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        Ok(WorkspaceExecutionPreparation::Ready(
            self.plan(inputs, outputs)?.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let [y] = outputs else {
            return Err(invalid_half("bind one output Y"));
        };
        let rows_count = self.validate_shapes(inputs, std::slice::from_ref(y))?;
        let plan = self.plan(inputs, std::slice::from_ref(y))?;
        if rows_count == 0 {
            return Ok(());
        }
        let x = &inputs[0];
        let w = &inputs[1];
        w.validate()?;
        if !w.data_ptr::<u16>().is_aligned() {
            return Err(invalid_half("half weights W must be 2-byte aligned"));
        }
        let view = TensorView::new(
            DevicePtr(y.data.0.cast_const()),
            y.dtype,
            y.shape,
            y.strides,
            y.device,
        )
        .with_byte_offset(y.byte_offset);
        validate_float_host_storage(HALF_OP, "Y", &view)?;
        crate::dtype::validate_f32_widen_input(HALF_OP, w)?;
        let x_rows = Rows::new(HALF_OP, "X", x)?;
        let format = match self.weight_dtype {
            DataType::Float16 => HalfFormat::F16,
            DataType::BFloat16 => HalfFormat::Bf16,
            _ => unreachable!("half_metadata validates F16/BF16"),
        };
        let weight_elems = self.width * self.depth;
        // SAFETY: validate_host_storage and alignment checks prove W is a live
        // contiguous [N, K] u16 slice for the duration of this synchronous call.
        let w_bits = unsafe { std::slice::from_raw_parts(w.data_ptr::<u16>(), weight_elems) };
        // Direct-write fast path when X and Y are contiguous non-aliasing Host
        // f32 buffers: avoids staging zero-fill and the final `write_dense` copy.
        let out_elems = rows_count * self.width;
        let x_start = x.data_ptr::<u8>() as usize;
        let w_start = w.data_ptr::<u8>() as usize;
        if x.is_contiguous()
            && x_rows.scratch_len() == 0
            && let Some(x_end) = x_start.checked_add(x.byte_size())
            && let Some(w_end) = w_start.checked_add(w.byte_size())
            && crate::dtype::output_direct_write_eligible(
                y,
                out_elems,
                &[x_start..x_end, w_start..w_end],
            )
        {
            // SAFETY: `output_direct_write_eligible` proved `y` is a live
            // aligned contiguous Host f32 buffer of `out_elems` disjoint from
            // `x` and `w`. Writing through `&mut [MaybeUninit<f32>]` stays
            // sound on uninitialized `HostAllocator` outputs.
            let direct_out = unsafe {
                std::slice::from_raw_parts_mut(
                    y.data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                    out_elems,
                )
            };
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if rows_count >= 2
                && rows_count
                    .saturating_mul(self.width)
                    .saturating_mul(self.depth)
                    >= 64 * 1024
                && crate::task_runtime::caller_has_standard_fp_mode()
                && use_neon_half_aarch64(format)
            {
                let width = self.width;
                let depth = self.depth;
                // SAFETY: `x.is_contiguous()` and `Rows::new` validated `x` holds
                // `rows_count * self.depth` aligned Host `f32` elements.
                let x_flat = unsafe {
                    std::slice::from_raw_parts(x.data_ptr::<f32>(), rows_count * self.depth)
                };
                if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                    if rayon::current_num_threads() > 1 {
                        use rayon::prelude::*;
                        direct_out.par_chunks_exact_mut(width).enumerate().for_each(
                            |(row, out)| {
                                let activation = &x_flat[row * depth..(row + 1) * depth];
                                gemv_half_nk_chunk_aarch64(
                                    format, activation, w_bits, 0, out, depth,
                                );
                            },
                        );
                        return Ok(());
                    }
                } else if crate::task_runtime::can_parallelize() {
                    crate::task_runtime::chunk_runs_mut(
                        direct_out,
                        width,
                        1,
                        |row_start, out_run| {
                            for (offset, out) in out_run.chunks_exact_mut(width).enumerate() {
                                let row = row_start + offset;
                                let activation = &x_flat[row * depth..(row + 1) * depth];
                                gemv_half_nk_chunk_aarch64(
                                    format, activation, w_bits, 0, out, depth,
                                );
                            }
                        },
                    );
                    return Ok(());
                }
            }
            for (row, out) in direct_out.chunks_exact_mut(self.width).enumerate() {
                let activation = x_rows.get(row, &mut [])?;
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                gemv_half_nk_4row_aarch64(format, activation, w_bits, out, self.depth, self.width);
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                super::half_gemv::gemv_half_nk_uninit(
                    format, activation, w_bits, out, self.depth, self.width,
                );
                #[cfg(any(
                    miri,
                    not(any(
                        target_arch = "x86",
                        target_arch = "x86_64",
                        target_arch = "aarch64"
                    ))
                ))]
                {
                    for (col, slot) in out.iter_mut().enumerate() {
                        let w_row = &w_bits[col * self.depth..(col + 1) * self.depth];
                        let mut sum = 0.0f32;
                        for (&a, &bits) in activation.iter().zip(w_row) {
                            let wv = match format {
                                HalfFormat::F16 => half::f16::from_bits(bits).to_f32_const(),
                                HalfFormat::Bf16 => f32::from_bits((bits as u32) << 16),
                            };
                            sum = wv.mul_add(a, sum);
                        }
                        slot.write(sum);
                    }
                }
            }
            return Ok(());
        }
        // SAFETY: execution workspace is exclusively loaned and disjoint from
        // every tensor. Publish Y only after all input reads have finished.
        unsafe {
            plan.with_buffers(context.workspace(), |[staged, scratch]| {
                for (row, out) in staged.chunks_exact_mut(self.width).enumerate() {
                    let activation = x_rows.get(row, scratch)?;
                    #[cfg(all(target_arch = "aarch64", not(miri)))]
                    {
                        let len = out.len();
                        let out_uninit = std::slice::from_raw_parts_mut(
                            out.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>(),
                            len,
                        );
                        gemv_half_nk_4row_aarch64(
                            format, activation, w_bits, out_uninit, self.depth, self.width,
                        );
                    }
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    super::half_gemv::gemv_half_nk(
                        format, activation, w_bits, out, self.depth, self.width,
                    );
                    #[cfg(any(
                        miri,
                        not(any(
                            target_arch = "x86",
                            target_arch = "x86_64",
                            target_arch = "aarch64"
                        ))
                    ))]
                    {
                        for (col, slot) in out.iter_mut().enumerate() {
                            let w_row = &w_bits[col * self.depth..(col + 1) * self.depth];
                            let mut sum = 0.0f32;
                            for (&a, &bits) in activation.iter().zip(w_row) {
                                let wv = match format {
                                    HalfFormat::F16 => half::f16::from_bits(bits).to_f32_const(),
                                    HalfFormat::Bf16 => f32::from_bits((bits as u32) << 16),
                                };
                                sum = wv.mul_add(a, sum);
                            }
                            *slot = sum;
                        }
                    }
                }
                crate::dtype::write_dense_f32_narrow(HALF_OP, y, staged)
                    .map_err(|error| invalid_half(format!("cannot publish Y: {error}")))
            })
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn dot_8rows_bf16_neon(a: *const f32, w_base: *const u16, k: usize, out: *mut f32) {
    use std::arch::aarch64::*;
    let r0 = w_base;
    let r1 = unsafe { w_base.add(k) };
    let r2 = unsafe { w_base.add(k * 2) };
    let r3 = unsafe { w_base.add(k * 3) };
    let r4 = unsafe { w_base.add(k * 4) };
    let r5 = unsafe { w_base.add(k * 5) };
    let r6 = unsafe { w_base.add(k * 6) };
    let r7 = unsafe { w_base.add(k * 7) };
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut s4 = vdupq_n_f32(0.0);
    let mut s5 = vdupq_n_f32(0.0);
    let mut s6 = vdupq_n_f32(0.0);
    let mut s7 = vdupq_n_f32(0.0);
    let mut t0 = vdupq_n_f32(0.0);
    let mut t1 = vdupq_n_f32(0.0);
    let mut t2 = vdupq_n_f32(0.0);
    let mut t3 = vdupq_n_f32(0.0);
    let mut t4 = vdupq_n_f32(0.0);
    let mut t5 = vdupq_n_f32(0.0);
    let mut t6 = vdupq_n_f32(0.0);
    let mut t7 = vdupq_n_f32(0.0);
    let zero = vdupq_n_u16(0);
    let mut p = 0usize;
    macro_rules! step8 {
        ($off:expr, $acc0:expr, $acc1:expr, $acc2:expr, $acc3:expr, $acc4:expr, $acc5:expr, $acc6:expr, $acc7:expr) => {{
            let a0 = vld1q_f32(a.add($off));
            let a1 = vld1q_f32(a.add($off + 4));
            let w0 = vld1q_u16(r0.add($off));
            let w1 = vld1q_u16(r1.add($off));
            let w2 = vld1q_u16(r2.add($off));
            let w3 = vld1q_u16(r3.add($off));
            $acc0 = vfmaq_f32($acc0, vreinterpretq_f32_u16(vzip1q_u16(zero, w0)), a0);
            $acc1 = vfmaq_f32($acc1, vreinterpretq_f32_u16(vzip1q_u16(zero, w1)), a0);
            $acc2 = vfmaq_f32($acc2, vreinterpretq_f32_u16(vzip1q_u16(zero, w2)), a0);
            $acc3 = vfmaq_f32($acc3, vreinterpretq_f32_u16(vzip1q_u16(zero, w3)), a0);
            $acc0 = vfmaq_f32($acc0, vreinterpretq_f32_u16(vzip2q_u16(zero, w0)), a1);
            $acc1 = vfmaq_f32($acc1, vreinterpretq_f32_u16(vzip2q_u16(zero, w1)), a1);
            $acc2 = vfmaq_f32($acc2, vreinterpretq_f32_u16(vzip2q_u16(zero, w2)), a1);
            $acc3 = vfmaq_f32($acc3, vreinterpretq_f32_u16(vzip2q_u16(zero, w3)), a1);

            let w4 = vld1q_u16(r4.add($off));
            let w5 = vld1q_u16(r5.add($off));
            let w6 = vld1q_u16(r6.add($off));
            let w7 = vld1q_u16(r7.add($off));
            $acc4 = vfmaq_f32($acc4, vreinterpretq_f32_u16(vzip1q_u16(zero, w4)), a0);
            $acc5 = vfmaq_f32($acc5, vreinterpretq_f32_u16(vzip1q_u16(zero, w5)), a0);
            $acc6 = vfmaq_f32($acc6, vreinterpretq_f32_u16(vzip1q_u16(zero, w6)), a0);
            $acc7 = vfmaq_f32($acc7, vreinterpretq_f32_u16(vzip1q_u16(zero, w7)), a0);
            $acc4 = vfmaq_f32($acc4, vreinterpretq_f32_u16(vzip2q_u16(zero, w4)), a1);
            $acc5 = vfmaq_f32($acc5, vreinterpretq_f32_u16(vzip2q_u16(zero, w5)), a1);
            $acc6 = vfmaq_f32($acc6, vreinterpretq_f32_u16(vzip2q_u16(zero, w6)), a1);
            $acc7 = vfmaq_f32($acc7, vreinterpretq_f32_u16(vzip2q_u16(zero, w7)), a1);
        }};
    }
    unsafe {
        while p + 16 <= k {
            if p + 96 < k {
                let pf = p + 96;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p3}]",
                    "prfm pldl1strm, [{p4}]",
                    "prfm pldl1strm, [{p5}]",
                    "prfm pldl1strm, [{p6}]",
                    "prfm pldl1strm, [{p7}]",
                    p0 = in(reg) r0.add(pf),
                    p1 = in(reg) r1.add(pf),
                    p2 = in(reg) r2.add(pf),
                    p3 = in(reg) r3.add(pf),
                    p4 = in(reg) r4.add(pf),
                    p5 = in(reg) r5.add(pf),
                    p6 = in(reg) r6.add(pf),
                    p7 = in(reg) r7.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            }
            step8!(p, s0, s1, s2, s3, s4, s5, s6, s7);
            step8!(p + 8, t0, t1, t2, t3, t4, t5, t6, t7);
            p += 16;
        }
        if p + 8 <= k {
            step8!(p, s0, s1, s2, s3, s4, s5, s6, s7);
            p += 8;
        }
        s0 = vaddq_f32(s0, t0);
        s1 = vaddq_f32(s1, t1);
        s2 = vaddq_f32(s2, t2);
        s3 = vaddq_f32(s3, t3);
        s4 = vaddq_f32(s4, t4);
        s5 = vaddq_f32(s5, t5);
        s6 = vaddq_f32(s6, t6);
        s7 = vaddq_f32(s7, t7);
        let mut sums = [0.0f32; 8];
        vst1q_f32(
            sums.as_mut_ptr(),
            vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3)),
        );
        vst1q_f32(
            sums.as_mut_ptr().add(4),
            vpaddq_f32(vpaddq_f32(s4, s5), vpaddq_f32(s6, s7)),
        );
        while p < k {
            let av = *a.add(p);
            sums[0] = f32::from_bits((*r0.add(p) as u32) << 16).mul_add(av, sums[0]);
            sums[1] = f32::from_bits((*r1.add(p) as u32) << 16).mul_add(av, sums[1]);
            sums[2] = f32::from_bits((*r2.add(p) as u32) << 16).mul_add(av, sums[2]);
            sums[3] = f32::from_bits((*r3.add(p) as u32) << 16).mul_add(av, sums[3]);
            sums[4] = f32::from_bits((*r4.add(p) as u32) << 16).mul_add(av, sums[4]);
            sums[5] = f32::from_bits((*r5.add(p) as u32) << 16).mul_add(av, sums[5]);
            sums[6] = f32::from_bits((*r6.add(p) as u32) << 16).mul_add(av, sums[6]);
            sums[7] = f32::from_bits((*r7.add(p) as u32) << 16).mul_add(av, sums[7]);
            p += 1;
        }
        vst1q_f32(out, vld1q_f32(sums.as_ptr()));
        vst1q_f32(out.add(4), vld1q_f32(sums.as_ptr().add(4)));
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn dot_4rows_bf16_neon(a: *const f32, w_base: *const u16, k: usize, out: *mut f32) {
    use std::arch::aarch64::*;
    let r0 = w_base;
    let r1 = unsafe { w_base.add(k) };
    let r2 = unsafe { w_base.add(k * 2) };
    let r3 = unsafe { w_base.add(k * 3) };
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut t0 = vdupq_n_f32(0.0);
    let mut t1 = vdupq_n_f32(0.0);
    let mut t2 = vdupq_n_f32(0.0);
    let mut t3 = vdupq_n_f32(0.0);
    let zero = vdupq_n_u16(0);
    let mut p = 0usize;
    unsafe {
        while p + 8 <= k {
            let a0 = vld1q_f32(a.add(p));
            let a1 = vld1q_f32(a.add(p + 4));
            let w0 = vld1q_u16(r0.add(p));
            let w1 = vld1q_u16(r1.add(p));
            let w2 = vld1q_u16(r2.add(p));
            let w3 = vld1q_u16(r3.add(p));
            s0 = vfmaq_f32(s0, vreinterpretq_f32_u16(vzip1q_u16(zero, w0)), a0);
            t0 = vfmaq_f32(t0, vreinterpretq_f32_u16(vzip2q_u16(zero, w0)), a1);
            s1 = vfmaq_f32(s1, vreinterpretq_f32_u16(vzip1q_u16(zero, w1)), a0);
            t1 = vfmaq_f32(t1, vreinterpretq_f32_u16(vzip2q_u16(zero, w1)), a1);
            s2 = vfmaq_f32(s2, vreinterpretq_f32_u16(vzip1q_u16(zero, w2)), a0);
            t2 = vfmaq_f32(t2, vreinterpretq_f32_u16(vzip2q_u16(zero, w2)), a1);
            s3 = vfmaq_f32(s3, vreinterpretq_f32_u16(vzip1q_u16(zero, w3)), a0);
            t3 = vfmaq_f32(t3, vreinterpretq_f32_u16(vzip2q_u16(zero, w3)), a1);
            p += 8;
        }
        let v0 = vaddq_f32(s0, t0);
        let v1 = vaddq_f32(s1, t1);
        let v2 = vaddq_f32(s2, t2);
        let v3 = vaddq_f32(s3, t3);
        let mut sums = [0.0f32; 4];
        vst1q_f32(
            sums.as_mut_ptr(),
            vpaddq_f32(vpaddq_f32(v0, v1), vpaddq_f32(v2, v3)),
        );
        while p < k {
            let av = *a.add(p);
            sums[0] = f32::from_bits((*r0.add(p) as u32) << 16).mul_add(av, sums[0]);
            sums[1] = f32::from_bits((*r1.add(p) as u32) << 16).mul_add(av, sums[1]);
            sums[2] = f32::from_bits((*r2.add(p) as u32) << 16).mul_add(av, sums[2]);
            sums[3] = f32::from_bits((*r3.add(p) as u32) << 16).mul_add(av, sums[3]);
            p += 1;
        }
        vst1q_f32(out, vld1q_f32(sums.as_ptr()));
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot_4rows_f16_neon(a: *const f32, w_base: *const u16, k: usize, out: *mut f32) {
    use std::arch::aarch64::*;
    let r0 = w_base;
    let r1 = unsafe { w_base.add(k) };
    let r2 = unsafe { w_base.add(k * 2) };
    let r3 = unsafe { w_base.add(k * 3) };
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let mut s2 = vdupq_n_f32(0.0);
    let mut s3 = vdupq_n_f32(0.0);
    let mut t0 = vdupq_n_f32(0.0);
    let mut t1 = vdupq_n_f32(0.0);
    let mut t2 = vdupq_n_f32(0.0);
    let mut t3 = vdupq_n_f32(0.0);
    let mut p = 0usize;
    unsafe {
        while p + 8 <= k {
            let a0 = vld1q_f32(a.add(p));
            let a1 = vld1q_f32(a.add(p + 4));
            let w0 = vld1q_u16(r0.add(p));
            let w1 = vld1q_u16(r1.add(p));
            let w2 = vld1q_u16(r2.add(p));
            let w3 = vld1q_u16(r3.add(p));
            s0 = vfmaq_f32(s0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w0))), a0);
            t0 = vfmaq_f32(
                t0,
                vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w0))),
                a1,
            );
            s1 = vfmaq_f32(s1, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w1))), a0);
            t1 = vfmaq_f32(
                t1,
                vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w1))),
                a1,
            );
            s2 = vfmaq_f32(s2, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w2))), a0);
            t2 = vfmaq_f32(
                t2,
                vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w2))),
                a1,
            );
            s3 = vfmaq_f32(s3, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w3))), a0);
            t3 = vfmaq_f32(
                t3,
                vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w3))),
                a1,
            );
            p += 8;
        }
        let v0 = vaddq_f32(s0, t0);
        let v1 = vaddq_f32(s1, t1);
        let v2 = vaddq_f32(s2, t2);
        let v3 = vaddq_f32(s3, t3);
        let mut sums = [0.0f32; 4];
        vst1q_f32(
            sums.as_mut_ptr(),
            vpaddq_f32(vpaddq_f32(v0, v1), vpaddq_f32(v2, v3)),
        );
        while p < k {
            let av = *a.add(p);
            sums[0] = half::f16::from_bits(*r0.add(p))
                .to_f32()
                .mul_add(av, sums[0]);
            sums[1] = half::f16::from_bits(*r1.add(p))
                .to_f32()
                .mul_add(av, sums[1]);
            sums[2] = half::f16::from_bits(*r2.add(p))
                .to_f32()
                .mul_add(av, sums[2]);
            sums[3] = half::f16::from_bits(*r3.add(p))
                .to_f32()
                .mul_add(av, sums[3]);
            p += 1;
        }
        vst1q_f32(out, vld1q_f32(sums.as_ptr()));
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
fn use_neon_half_aarch64(format: HalfFormat) -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
        && (format == HalfFormat::Bf16 || std::arch::is_aarch64_feature_detected!("fp16"))
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn gemv_half_nk_chunk_aarch64(
    format: HalfFormat,
    a: &[f32],
    w_bits: &[u16],
    j0: usize,
    dst: &mut [std::mem::MaybeUninit<f32>],
    k: usize,
) {
    let mut local = 0usize;
    if format == HalfFormat::Bf16 {
        let full8 = dst.len() / 8 * 8;
        while local < full8 {
            let row = j0 + local;
            if local + 8 < full8 {
                let next_base = unsafe { w_bits.as_ptr().add((row + 8) * k) };
                unsafe {
                    std::arch::asm!(
                        "prfm pldl1strm, [{p0}]",
                        "prfm pldl1strm, [{p0}, #128]",
                        "prfm pldl1strm, [{p1}]",
                        "prfm pldl1strm, [{p1}, #128]",
                        "prfm pldl1strm, [{p2}]",
                        "prfm pldl1strm, [{p2}, #128]",
                        "prfm pldl1strm, [{p3}]",
                        "prfm pldl1strm, [{p3}, #128]",
                        "prfm pldl1strm, [{p4}]",
                        "prfm pldl1strm, [{p4}, #128]",
                        "prfm pldl1strm, [{p5}]",
                        "prfm pldl1strm, [{p5}, #128]",
                        "prfm pldl1strm, [{p6}]",
                        "prfm pldl1strm, [{p6}, #128]",
                        "prfm pldl1strm, [{p7}]",
                        "prfm pldl1strm, [{p7}, #128]",
                        p0 = in(reg) next_base,
                        p1 = in(reg) next_base.add(k),
                        p2 = in(reg) next_base.add(k * 2),
                        p3 = in(reg) next_base.add(k * 3),
                        p4 = in(reg) next_base.add(k * 4),
                        p5 = in(reg) next_base.add(k * 5),
                        p6 = in(reg) next_base.add(k * 6),
                        p7 = in(reg) next_base.add(k * 7),
                        options(nostack, readonly, preserves_flags),
                    );
                }
            }
            // SAFETY: row + 7 < n, w_bits.len() == n * k, and NEON detected.
            unsafe {
                dot_8rows_bf16_neon(
                    a.as_ptr(),
                    w_bits.as_ptr().add(row * k),
                    k,
                    dst.as_mut_ptr().cast::<f32>().add(local),
                );
            }
            local += 8;
        }
    }
    let full4 = dst.len() / 4 * 4;
    while local < full4 {
        let row = j0 + local;
        // SAFETY: row + 3 < n, w_bits.len() == n * k, and NEON (+FP16 for F16) detected.
        unsafe {
            match format {
                HalfFormat::Bf16 => dot_4rows_bf16_neon(
                    a.as_ptr(),
                    w_bits.as_ptr().add(row * k),
                    k,
                    dst.as_mut_ptr().cast::<f32>().add(local),
                ),
                HalfFormat::F16 => dot_4rows_f16_neon(
                    a.as_ptr(),
                    w_bits.as_ptr().add(row * k),
                    k,
                    dst.as_mut_ptr().cast::<f32>().add(local),
                ),
            }
        }
        local += 4;
    }
    for (off, slot) in dst[full4..].iter_mut().enumerate() {
        let row = j0 + full4 + off;
        let w_row = &w_bits[row * k..(row + 1) * k];
        let mut sum = 0.0f32;
        for (&av, &bits) in a.iter().zip(w_row) {
            let wv = match format {
                HalfFormat::F16 => half::f16::from_bits(bits).to_f32(),
                HalfFormat::Bf16 => f32::from_bits((bits as u32) << 16),
            };
            sum = wv.mul_add(av, sum);
        }
        slot.write(sum);
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn gemv_half_nk_4row_aarch64(
    format: HalfFormat,
    a: &[f32],
    w_bits: &[u16],
    out: &mut [std::mem::MaybeUninit<f32>],
    k: usize,
    n: usize,
) {
    if !use_neon_half_aarch64(format) {
        super::half_gemv::gemv_half_nk_uninit(format, a, w_bits, out, k, n);
        return;
    }
    if k.saturating_mul(n) >= 32 * 1024 && crate::task_runtime::caller_has_standard_fp_mode() {
        // Keep BF16 aligned to 8 rows across every chunk so non-tail columns always
        // use `dot_8rows_bf16_neon` regardless of worker count (bit-identical to serial).
        let grain = if format == HalfFormat::Bf16 { 8 } else { 4 };
        if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            if rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                let stripe = n
                    .div_ceil(rayon::current_num_threads().max(1) * 4)
                    .div_ceil(grain)
                    .max(1)
                    * grain;
                out.par_chunks_mut(stripe)
                    .enumerate()
                    .for_each(|(tile, dst)| {
                        gemv_half_nk_chunk_aarch64(format, a, w_bits, tile * stripe, dst, k);
                    });
                return;
            }
        } else if crate::task_runtime::can_parallelize() {
            crate::task_runtime::chunk_runs_mut(out, grain, 1, |chunk_start, dst| {
                gemv_half_nk_chunk_aarch64(format, a, w_bits, chunk_start * grain, dst, k);
            });
            return;
        }
    }
    gemv_half_nk_chunk_aarch64(format, a, w_bits, 0, out, k);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use onnx_runtime_ir::{Attribute, Graph, NodeId, graph_rewrite::PassContext, static_shape};

    #[test]
    fn transposed_half_matmul_matches_scalar_reference_for_f16_and_bf16() {
        for (dtype, make_w) in [
            (
                DataType::Float16,
                Owned::f16 as fn(&[usize], &[f32]) -> Owned,
            ),
            (
                DataType::BFloat16,
                Owned::bf16 as fn(&[usize], &[f32]) -> Owned,
            ),
        ] {
            for (rows, width, depth) in [(1, 7, 35), (3, 19, 67), (1, 267, 131), (4, 139, 131)] {
                let mut node = Node::new(NodeId(0), HALF_OP, vec![], vec![]);
                node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
                node.version = Some(1);
                node.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![width as i64, depth as i64]),
                );
                node.attributes
                    .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
                let kernel = HalfFactory.create(&node, &[]).unwrap();

                let x_vals: Vec<f32> = (0..rows * depth)
                    .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.125)
                    .collect();
                let w_vals: Vec<f32> = (0..width * depth)
                    .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.0625)
                    .collect();
                let x = Owned::f32(&[rows, depth], &x_vals);
                let w = make_w(&[width, depth], &w_vals);
                let w_roundtrip: Vec<f32> = w_vals
                    .iter()
                    .map(|&v| match dtype {
                        DataType::Float16 => half::f16::from_f32(v).to_f32(),
                        DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
                        _ => unreachable!(),
                    })
                    .collect();
                let mut expected = vec![0.0f32; rows * width];
                for r in 0..rows {
                    for c in 0..width {
                        let mut sum = 0.0f32;
                        for k in 0..depth {
                            sum = w_roundtrip[c * depth + k].mul_add(x_vals[r * depth + k], sum);
                        }
                        expected[r * width + c] = sum;
                    }
                }

                // Exercise default task_runtime dispatch and explicit Rayon pool dispatch.
                let mut y = Owned::zeros_f32(&[rows, width]);
                kernel
                    .execute_prepared(&[x.view(), w.view()], &mut [y.view_mut()])
                    .unwrap();
                let got = y.to_f32();
                for (idx, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "{dtype:?} task_runtime rows={rows} width={width} depth={depth} idx={idx}: got={a} expected={b}"
                    );
                }
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap();
                let mut y_rayon = Owned::zeros_f32(&[rows, width]);
                let rayon_kernel = HalfFactory.create(&node, &[]).unwrap();
                pool.install(move || {
                    rayon_kernel
                        .execute_prepared(&[x.view(), w.view()], &mut [y_rayon.view_mut()])
                        .unwrap();
                    let got_rayon = y_rayon.to_f32();
                    for (idx, (&a, &b)) in got_rayon.iter().zip(&expected).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-4,
                            "{dtype:?} rayon rows={rows} width={width} depth={depth} idx={idx}: got={a} expected={b}"
                        );
                    }
                    assert_eq!(
                        got_rayon.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{dtype:?} rows={rows} width={width} depth={depth}: rayon vs task_runtime bits diverged"
                    );
                });
            }
        }
    }

    #[test]
    fn narrow_bf16_decode_is_bit_identical_across_serial_rayon_and_task_runtime() {
        let (width, depth) = (64usize, 2048usize);
        let mut node = Node::new(NodeId(0), HALF_OP, vec![], vec![]);
        node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![width as i64, depth as i64]),
        );
        node.attributes.insert(
            "weight_dtype".into(),
            Attribute::Int(DataType::BFloat16 as i64),
        );
        let mut x_vals = vec![0.0f32; depth];
        let big = 2.0f32.powi(127);
        x_vals[0] = big;
        x_vals[4] = -big;
        x_vals[8] = big;
        x_vals[12] = -big;
        let x = Owned::f32(&[1, depth], &x_vals);
        let w = Owned::bf16(&[width, depth], &vec![1.0f32; width * depth]);

        let serial_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let serial_kernel = HalfFactory.create(&node, &[]).unwrap();
        let (x_ref, w_ref) = (&x, &w);
        let serial_bits: Vec<u32> = serial_pool.install(move || {
            let mut y = Owned::zeros_f32(&[1, width]);
            serial_kernel
                .execute_prepared(&[x_ref.view(), w_ref.view()], &mut [y.view_mut()])
                .unwrap();
            y.to_f32().into_iter().map(f32::to_bits).collect()
        });

        let mut y_task = Owned::zeros_f32(&[1, width]);
        HalfFactory
            .create(&node, &[])
            .unwrap()
            .execute_prepared(&[x.view(), w.view()], &mut [y_task.view_mut()])
            .unwrap();
        let task_bits: Vec<u32> = y_task.to_f32().into_iter().map(f32::to_bits).collect();
        assert_eq!(task_bits, serial_bits);

        let par_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let par_kernel = HalfFactory.create(&node, &[]).unwrap();
        let par_bits: Vec<u32> = par_pool.install(move || {
            let mut y = Owned::zeros_f32(&[1, width]);
            par_kernel
                .execute_prepared(&[x_ref.view(), w_ref.view()], &mut [y.view_mut()])
                .unwrap();
            y.to_f32().into_iter().map(f32::to_bits).collect()
        });
        assert_eq!(par_bits, serial_bits);
    }

    #[test]
    fn cpu_optimizer_fuses_bf16_cast_transpose_matmul_into_transposed_half_matmul() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 21);
        let x = graph.create_value(DataType::Float32, static_shape([1, 16]));
        let w = graph.create_value(DataType::BFloat16, static_shape([8, 16]));
        let w_f32 = graph.create_value(DataType::Float32, static_shape([8, 16]));
        let w_t = graph.create_value(DataType::Float32, static_shape([16, 8]));
        let y = graph.create_value(DataType::Float32, static_shape([1, 8]));
        graph.add_input(x);
        graph.add_input(w);
        graph.add_output(y);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(w)], vec![w_f32]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        graph.insert_node(Node::new(
            NodeId(1),
            "Transpose",
            vec![Some(w_f32)],
            vec![w_t],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "MatMul",
            vec![Some(x), Some(w_t)],
            vec![y],
        ));

        let ctx = PassContext::default();
        for pass in crate::optimizer::cpu_compute_optimization_passes() {
            pass.run(&mut graph, &ctx).unwrap();
        }
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.domain() == onnx_runtime_ir::RUNTIME_DOMAIN && n.op_type == HALF_OP),
            "expected {HALF_OP} after cpu_compute_optimization_passes, got: {:?}",
            graph
                .nodes()
                .values()
                .map(|n| (n.domain(), &n.op_type))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn half_weight_matmul_accepts_uninit_output_and_padded_outer_x_stride() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        let (rows, width, depth) = (2usize, 5usize, 8usize);
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut node = Node::new(NodeId(0), HALF_OP, vec![], vec![]);
            node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![width as i64, depth as i64]),
            );
            node.attributes
                .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
            let kernel = HalfFactory.create(&node, &[]).unwrap();

            let w_f32: Vec<f32> = (0..width * depth)
                .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.125)
                .collect();
            let w_bits: Vec<u16> = w_f32
                .iter()
                .map(|&v| match dtype {
                    DataType::Float16 => half::f16::from_f32_const(v).to_bits(),
                    DataType::BFloat16 => half::bf16::from_f32_const(v).to_bits(),
                    _ => unreachable!(),
                })
                .collect();
            let w_shape = [width, depth];
            let w_strides = [depth as i64, 1];
            let w_view = TensorView::new(
                DevicePtr(w_bits.as_ptr().cast()),
                dtype,
                &w_shape,
                &w_strides,
                DeviceId::cpu(),
            );

            // 1. Contiguous X into genuinely uninitialized `MaybeUninit<f32>` output.
            let x_vals: Vec<f32> = (0..rows * depth).map(|i| (i as f32 - 7.0) * 0.25).collect();
            let x_shape = [rows, depth];
            let x_strides = [depth as i64, 1];
            let x_view = TensorView::new(
                DevicePtr(x_vals.as_ptr().cast()),
                DataType::Float32,
                &x_shape,
                &x_strides,
                DeviceId::cpu(),
            );
            let mut y_uninit = vec![MaybeUninit::<f32>::uninit(); rows * width];
            let y_shape = [rows, width];
            let y_strides = [width as i64, 1];
            let y_mut = TensorMut::new(
                DevicePtrMut(y_uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &y_shape,
                &y_strides,
                DeviceId::cpu(),
            );
            kernel
                .execute_prepared(&[x_view, w_view], &mut [y_mut])
                .unwrap();
            let got_contig: Vec<f32> = y_uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();

            // 2. Padded outer-stride X (`[2, 8]` with strides `[12, 1]`): inner rows are
            //    contiguous (`scratch_len() == 0`), but `X` is non-contiguous and must not
            //    assume a flat `rows * depth` layout.
            let mut x_padded = vec![999.0f32; rows * 12];
            x_padded[..depth].copy_from_slice(&x_vals[..depth]);
            x_padded[12..12 + depth].copy_from_slice(&x_vals[depth..]);
            let x_pad_strides = [12i64, 1];
            let x_pad_view = TensorView::new(
                DevicePtr(x_padded.as_ptr().cast()),
                DataType::Float32,
                &x_shape,
                &x_pad_strides,
                DeviceId::cpu(),
            );
            let mut y_pad = vec![MaybeUninit::<f32>::uninit(); rows * width];
            let y_pad_mut = TensorMut::new(
                DevicePtrMut(y_pad.as_mut_ptr().cast()),
                DataType::Float32,
                &y_shape,
                &y_strides,
                DeviceId::cpu(),
            );
            kernel
                .execute_prepared(&[x_pad_view, w_view], &mut [y_pad_mut])
                .unwrap();
            let got_padded: Vec<f32> = y_pad
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            for (i, (&a, &b)) in got_contig.iter().zip(&got_padded).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5,
                    "{dtype:?} padded mismatch at {i}: {a} vs {b}"
                );
            }
        }
    }
}
