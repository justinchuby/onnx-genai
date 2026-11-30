//! Potential fused-prefill input proof, independent of cache-admission outcomes.
//! Execution preserves NT/cache priority; this only funds every reachable GEBP.
use super::*;
use crate::kernels::decoded_projection::ProjectionScratch;
use crate::kernels::matmul::x86_sgemm::{Int4Weight, Int8Weight, QuantPlan};

enum Weight<'a> {
    Int4(Int4Weight<'a>),
    Int8(Int8Weight<'a>),
}

pub(super) struct QuantWorkspace<'a> {
    plan: QuantPlan,
    weight: Weight<'a>,
    scales: BorrowedScales<'a>,
}

impl<'a> QuantWorkspace<'a> {
    pub(super) fn new(
        kernel: &MatMulNBitsKernel,
        inputs: &[TensorView<'a>],
        m: usize,
        borrowed_int4: Option<BorrowedInt4<'a>>,
    ) -> Result<Option<Self>> {
        if m == 0
            || kernel.k == 0
            || kernel.n == 0
            || kernel.round_affine_weights
            || kernel.weight_prepacked
            || optional_input(inputs, 4).is_some()
        {
            return Ok(None);
        }
        let points = optional_input(inputs, 3);
        let eligible = match kernel.bits {
            4 => {
                borrowed_int4.is_some()
                    && m >= int4_prefill_gebp_min_rows(
                        kernel.k.checked_mul(kernel.n).ok_or_else(|| {
                            error("GEBP weight geometry overflows; reduce K or N")
                        })? / 2,
                        kernel.block_size,
                    )
                    && kernel.block_size.is_multiple_of(2)
                    && crate::backend::has_simd_x86()
                    && int4_prefill_gebp_enabled()
            }
            8 => {
                m >= INT8_PREFILL_GEBP_MIN_ROWS
                    && crate::backend::has_simd_x86()
                    && int8_prefill_gebp_enabled()
            }
            _ => false,
        };
        if !eligible {
            return Ok(None);
        }
        let (packed, scales, zero_points) = if let Some(proof) = borrowed_int4 {
            (proof.packed, proof.scales, proof.zero_points)
        } else {
            let Some(packed) = contiguous_host_slice::<u8>(&inputs[1]) else {
                return Ok(None);
            };
            let Some(scales) = borrowed_scales(&inputs[2]) else {
                return Ok(None);
            };
            let Some(points) = borrow_optional_packed_zero_points(points) else {
                return Ok(None);
            };
            (packed, scales, points)
        };
        let block_count = kernel.k.div_ceil(kernel.block_size);
        let required_scales = kernel
            .n
            .checked_mul(block_count)
            .ok_or_else(|| error("GEBP scale geometry overflows; reduce N or K"))?;
        let row_bytes = block_count
            .checked_mul(
                kernel
                    .block_size
                    .checked_mul(kernel.bits)
                    .ok_or_else(|| error("GEBP block size overflows; reduce block size"))?
                    / 8,
            )
            .ok_or_else(|| error("GEBP packed row size overflows; reduce K or block size"))?;
        let required_packed = kernel
            .n
            .checked_mul(row_bytes)
            .ok_or_else(|| error("GEBP packed weight size overflows; reduce N or K"))?;
        let point_row = block_count
            .checked_mul(kernel.bits)
            .ok_or_else(|| error("GEBP zero-point row overflows; reduce K"))?
            .div_ceil(8);
        let required_points = kernel
            .n
            .checked_mul(point_row)
            .ok_or_else(|| error("GEBP zero-point geometry overflows; reduce N or K"))?;
        if packed.len() < required_packed
            || scales.len() < required_scales
            || zero_points.is_some_and(|v| v.len() < required_points)
        {
            return Ok(None);
        }
        let weight = match kernel.bits {
            4 => Weight::Int4(Int4Weight {
                packed,
                zero_points,
                block_size: kernel.block_size,
                block_count,
            }),
            8 => Weight::Int8(Int8Weight {
                packed,
                zero_points,
                block_size: kernel.block_size,
                block_count,
            }),
            _ => unreachable!("eligibility admits exactly 4/8 bits"),
        };
        Ok(Some(Self {
            plan: QuantPlan::new(m, kernel.k, kernel.n)?,
            weight,
            scales,
        }))
    }
    pub(super) fn region(&self) -> std::alloc::Layout {
        self.plan.allocation_layout()
    }
    pub(super) fn is_int8(&self) -> bool {
        matches!(self.weight, Weight::Int8(_))
    }
    pub(super) fn run(
        &self,
        a: &[f32],
        bias: Option<&[f32]>,
        output: &mut [f32],
        scratch: &mut ProjectionScratch<'_>,
    ) -> Result<()> {
        let bytes = scratch.byte_storage(self.region().size())?;
        let view = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(bytes.as_mut_ptr().cast()),
            bytes.len(),
        );
        // SAFETY: byte_storage exclusively borrows the complete admitted Host
        // prefix, disjoint from live operands. Bound callbacks join in this scope.
        let mut bound = unsafe { self.plan.bind(Some(view)) }?;
        // SAFETY: construction checked AVX2/FMA and complete original input
        // spans. These two fixed packers and direct scale reads never yield.
        unsafe {
            match &self.weight {
                Weight::Int4(w) => bound.run(a, w, |index| self.scales.get(index), bias, output),
                Weight::Int8(w) => bound.run(a, w, |index| self.scales.get(index), bias, output),
            }
        }
    }
}

pub(super) fn try_int8(
    plan: Option<&QuantWorkspace<'_>>,
    scratch: &mut ProjectionScratch<'_>,
    a: &[f32],
    output: &mut [f32],
) -> Result<bool> {
    let Some(plan) = plan.filter(|p| p.is_int8()) else {
        return Ok(false);
    };
    plan.run(a, None, output, scratch)?;
    Ok(true)
}
