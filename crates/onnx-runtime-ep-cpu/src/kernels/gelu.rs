//! `com.microsoft::Gelu`: the exact (error-function) Gaussian Error Linear
//! Unit, `0.5·x·(1 + erf(x / √2))`, elementwise for f32.
//!
//! Emitted by the optimizer's GELU fusion (`onnx_runtime_optimizer::fusion`),
//! which collapses the op-by-op `Mul/Div → Erf → Add → Mul` decomposition into
//! a single node. The error function is the SAME one the standalone `Erf`
//! kernel uses (`kernels::simd_activations`, which dispatches to the ported
//! MLAS polynomial on AVX2+FMA and to `libm::erf` otherwise), so the fused op
//! stays numerically identical to the decomposition it replaces.

use std::borrow::Cow;
use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::check_arity;
use crate::dtype::{
    output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed, to_dense_f32_widen,
    validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_GELU_F64_ELEMS: usize = 8 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_GELU_F64_ELEMS: usize = 32;

#[cfg(not(miri))]
const GELU_F64_TASK_WORK_ELEMS: usize = 4 * 1024;
#[cfg(miri)]
const GELU_F64_TASK_WORK_ELEMS: usize = 16;

#[cfg(test)]
static PARALLEL_GELU_F64_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_gelu_f64_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_GELU_F64_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

/// `√(2/π)`, the outer scale of the tanh GELU approximation, in `f64`.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

/// Tanh-approximation GELU of one element (the standard `ai.onnx::Gelu`
/// `approximate="tanh"` path): `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.
/// Computed in `f64` and rounded to `f32` to mirror the exact path's precision.
pub(crate) fn tanh_gelu(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = x as f64;
    let inner = SQRT_2_OVER_PI * (xf + 0.044_715 * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

/// Stateless f32 exact-GELU kernel. Carries the static element count (when
/// known) purely so it can report structural FLOPs (issue #995).
#[derive(Default)]
pub struct GeluKernel {
    /// Output element count if statically known at build time; `None` otherwise
    /// (never fabricated).
    flops: Option<u64>,
}

/// Factory for [`GeluKernel`] (no attributes).
pub struct GeluFactory;

impl KernelFactory for GeluFactory {
    fn create(&self, _node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let flops = input_shapes.first().map(|s| super::flops::numel(s));
        Ok(Box::new(GeluKernel { flops }))
    }
}

impl Kernel for GeluKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Gelu", inputs, outputs, 1, 1, 1)?;
        if outputs[0].shape != inputs[0].shape || outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "Gelu: output {:?}{:?} must match input {:?}{:?}",
                outputs[0].dtype, outputs[0].shape, inputs[0].dtype, inputs[0].shape
            )));
        }
        if inputs[0].dtype == DataType::Float64 {
            return execute_gelu_f64(false, &inputs[0], &mut outputs[0]);
        }
        // Keep the borrowed `x` view strictly scoped so `finish_mapped` runs after
        // all input borrows drop (sound for aliased / in-place buffers under Miri).
        let prepared = {
            let x = to_dense_f32_widen("Gelu", &inputs[0])?;
            super::simd_activations::prepare_mapped_reading(
                "Gelu",
                &mut outputs[0],
                &x,
                &[],
                super::simd_activations::erf_gelu_f32_slice,
            )?
        };
        super::simd_activations::finish_mapped("Gelu", &mut outputs[0], prepared)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

/// Standard-domain `ai.onnx::Gelu` (opset 20) kernel honoring the `approximate`
/// attribute: `"none"` (default) uses the exact erf path, `"tanh"` uses the
/// tanh approximation. Distinct from [`GeluKernel`] (the `com.microsoft` exact
/// op) so the contrib op's behavior is untouched.
pub struct StdGeluKernel {
    /// `true` for `approximate="tanh"`, `false` for the exact erf path.
    tanh: bool,
    /// Output element count if statically known at build time; `None` otherwise
    /// (never fabricated).
    flops: Option<u64>,
}

/// Factory for [`StdGeluKernel`], reading the `approximate` attribute.
pub struct StdGeluFactory;

impl KernelFactory for StdGeluFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let tanh = match node.attr("approximate") {
            None => false,
            Some(Attribute::String(bytes)) => match bytes.as_slice() {
                b"none" => false,
                b"tanh" => true,
                other => {
                    return Err(EpError::KernelFailed(format!(
                        "Gelu: unsupported `approximate` attribute {:?}; expected \"none\" or \"tanh\"",
                        String::from_utf8_lossy(other)
                    )));
                }
            },
            Some(_) => {
                return Err(EpError::KernelFailed(
                    "Gelu: `approximate` attribute must be a string (\"none\" or \"tanh\")".into(),
                ));
            }
        };
        let flops = input_shapes.first().map(|s| super::flops::numel(s));
        Ok(Box::new(StdGeluKernel { tanh, flops }))
    }
}

#[inline]
fn gelu_f64_scalar(v: f64, tanh: bool) -> f64 {
    if v == f64::NEG_INFINITY {
        0.0
    } else {
        let activation = if tanh {
            (SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v)).tanh()
        } else {
            libm::erf(v * std::f64::consts::FRAC_1_SQRT_2)
        };
        (0.5 * v) * (1.0 + activation)
    }
}

fn execute_gelu_f64(tanh: bool, input: &TensorView, output: &mut TensorMut) -> Result<()> {
    input.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Gelu: input 0 is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    validate_host_output("Gelu", output)?;
    if input.shape.contains(&0) {
        return Ok(());
    }
    let len = onnx_runtime_ir::checked_numel(input.shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Gelu: shape {:?} overflows element count",
            input.shape
        ))
    })?;

    // Exact same-origin in-place path: transform f64 elements directly without copying.
    let in_start = (input.data.0 as usize).checked_add(input.byte_offset);
    let out_start = (output.data.0 as usize).checked_add(output.byte_offset);
    if input.is_contiguous()
        && output.is_contiguous()
        && in_start.is_some()
        && in_start == out_start
        && let Ok(layout) = std::alloc::Layout::array::<f64>(len)
        && in_start.unwrap().is_multiple_of(align_of::<f64>())
        && in_start.unwrap().checked_add(layout.size()).is_some()
    {
        // SAFETY: exact same-origin aligned contiguous host buffer of `len` initialized `f64`s.
        let slice = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<f64>(), len) };
        if len >= MIN_PARALLEL_GELU_F64_ELEMS && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let min_elems = GELU_F64_TASK_WORK_ELEMS.clamp(1, len);
            if len / min_elems >= 2 {
                let backend = crate::task_runtime::chunk_runs_mut(slice, 1, min_elems, |_, run| {
                    let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                    for slot in run.iter_mut() {
                        *slot = gelu_f64_scalar(*slot, tanh);
                    }
                });
                record_parallel_gelu_f64_dispatch(backend);
                return Ok(());
            }
        }
        for slot in slice.iter_mut() {
            *slot = gelu_f64_scalar(*slot, tanh);
        }
        return Ok(());
    }

    let mut staged: Vec<f64> = Vec::new();
    let direct;
    {
        let x_cow = to_dense_borrowed::<f64>("Gelu", input)?;
        let x: &[f64] = &x_cow;
        let mut read_ranges = Vec::with_capacity(1);
        if let Cow::Borrowed(s) = &x_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = output_direct_write_eligible_typed::<f64>(output, len, &read_ranges);
        let fill = |dst: &mut [MaybeUninit<f64>]| {
            if len >= MIN_PARALLEL_GELU_F64_ELEMS
                && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let min_elems = GELU_F64_TASK_WORK_ELEMS.clamp(1, len);
                if len / min_elems >= 2 {
                    let backend =
                        crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                            let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                            for (i, slot) in run.iter_mut().enumerate() {
                                slot.write(gelu_f64_scalar(x[start + i], tanh));
                            }
                        });
                    record_parallel_gelu_f64_dispatch(backend);
                    return;
                }
            }
            for (&v, slot) in x.iter().zip(dst.iter_mut()) {
                slot.write(gelu_f64_scalar(v, tanh));
            }
        };
        if direct {
            // SAFETY: disjoint aligned contiguous host f64 storage of `len` slots.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f64>>(), len)
            };
            fill(dst);
        } else {
            staged.try_reserve_exact(len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Gelu: failed to allocate {len} f64 output elements; reduce tensor shape"
                ))
            })?;
            fill(&mut staged.spare_capacity_mut()[..len]);
            // SAFETY: `fill` initialized all `len` slots.
            unsafe { staged.set_len(len) };
        }
    }
    if direct {
        Ok(())
    } else {
        write_dense::<f64>(output, &staged)
    }
}

impl Kernel for StdGeluKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Gelu", inputs, outputs, 1, 1, 1)?;
        if outputs[0].shape != inputs[0].shape || outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "Gelu: output {:?}{:?} must match input {:?}{:?}",
                outputs[0].dtype, outputs[0].shape, inputs[0].dtype, inputs[0].shape
            )));
        }
        if inputs[0].dtype == DataType::Float64 {
            return execute_gelu_f64(self.tanh, &inputs[0], &mut outputs[0]);
        }
        let tanh = self.tanh;
        let prepared = {
            let x = to_dense_f32_widen("Gelu", &inputs[0])?;
            super::simd_activations::prepare_mapped_reading(
                "Gelu",
                &mut outputs[0],
                &x,
                &[],
                |x, y| {
                    if tanh {
                        super::simd_activations::tanh_gelu_f32_slice(x, y);
                    } else {
                        super::simd_activations::erf_gelu_f32_slice(x, y);
                    }
                },
            )?
        };
        super::simd_activations::finish_mapped("Gelu", &mut outputs[0], prepared)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::elementwise::erf;
    use crate::kernels::testutil::Owned;

    #[test]
    fn gelu_bf16_matches_widened_f32_reference() {
        let xs = [-3.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
        let a = Owned::f32(&[xs.len()], &xs);
        let mut ref_out = Owned::zeros_f32(&[xs.len()]);
        GeluKernel::default()
            .execute(&[a.view()], &mut [ref_out.view_mut()])
            .unwrap();

        let a = Owned::bf16(&[xs.len()], &xs);
        let mut bf16_out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[xs.len()]);
        GeluKernel::default()
            .execute(&[a.view()], &mut [bf16_out.view_mut()])
            .unwrap();
        for (&r, &g) in ref_out
            .to_f32()
            .iter()
            .zip(bf16_out.to_bf16_as_f32().iter())
        {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "gelu bf16 {g} vs f32 {r}"
            );
        }
    }

    fn reference(x: f32) -> f32 {
        let xf = x as f64;
        (0.5 * xf * (1.0 + erf(xf / std::f64::consts::SQRT_2))) as f32
    }

    #[test]
    fn gelu_known_values() {
        // gelu(0)=0; gelu is monotone & odd-ish: gelu(-x) = x - gelu(x) is NOT
        // exact, so assert against the reference and a couple of hand values.
        let xs = [-3.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
        let a = Owned::f32(&[xs.len()], &xs);
        let mut out = Owned::zeros_f32(&[xs.len()]);
        GeluKernel::default()
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        let got = out.to_f32();
        for (&x, &g) in xs.iter().zip(got.iter()) {
            assert!((g - reference(x)).abs() <= 1e-6, "gelu({x}) = {g}");
        }
        // gelu(0) is exactly 0.
        assert_eq!(got[xs.iter().position(|&v| v == 0.0).unwrap()], 0.0);
    }

    #[test]
    fn gelu_reads_strided_view() {
        // Backing [2,2] row-major; expose transposed [2,2] with strides [1,2].
        let a = Owned::f32(&[2, 2], &[-1.0, 1.0, 2.0, -2.0]).with_view(&[2, 2], &[1, 2]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        GeluKernel::default()
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        // Transposed read order: [-1, 2, 1, -2].
        let expect: Vec<f32> = [-1.0f32, 2.0, 1.0, -2.0]
            .iter()
            .map(|&v| reference(v))
            .collect();
        assert_eq!(out.to_f32(), expect);
    }

    /// Reference tanh-approximation GELU computed independently in `f64`.
    fn reference_tanh(x: f32) -> f32 {
        let xf = x as f64;
        let inner = (2.0f64 / std::f64::consts::PI).sqrt() * (xf + 0.044_715 * xf * xf * xf);
        (0.5 * xf * (1.0 + inner.tanh())) as f32
    }

    #[test]
    fn std_gelu_approximate_none_matches_exact() {
        let xs = [-3.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
        let a = Owned::f32(&[xs.len()], &xs);
        let mut out = Owned::zeros_f32(&[xs.len()]);
        StdGeluKernel {
            tanh: false,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap();
        for (&x, &g) in xs.iter().zip(out.to_f32().iter()) {
            assert!((g - reference(x)).abs() <= 1e-6, "gelu({x}) = {g}");
        }
    }

    #[test]
    fn std_gelu_approximate_tanh_matches_reference() {
        let xs = [-3.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
        let a = Owned::f32(&[xs.len()], &xs);
        let mut out = Owned::zeros_f32(&[xs.len()]);
        StdGeluKernel {
            tanh: true,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap();
        let got = out.to_f32();
        for (&x, &g) in xs.iter().zip(got.iter()) {
            assert!(
                (g - reference_tanh(x)).abs() <= 1e-6,
                "gelu_tanh({x}) = {g}"
            );
        }
        // gelu(0) is exactly 0 in both paths.
        assert_eq!(got[3], 0.0);
        // Hand value: gelu_tanh(1) ≈ 0.841192.
        assert!(
            (got[5] - 0.841_192).abs() < 1e-4,
            "gelu_tanh(1) = {}",
            got[5]
        );
    }

    #[test]
    fn std_gelu_factory_reads_approximate_attr() {
        use onnx_runtime_ir::{Attribute, Node, NodeId};
        let mut node = Node::new(NodeId(0), "Gelu", vec![], vec![]);
        node.attributes.insert(
            "approximate".to_string(),
            Attribute::String(b"tanh".to_vec()),
        );
        let k = StdGeluFactory.create(&node, &[]).unwrap();
        let a = Owned::f32(&[1], &[1.0]);
        let mut out = Owned::zeros_f32(&[1]);
        k.execute(&[a.view()], &mut [out.view_mut()]).unwrap();
        assert!((out.to_f32()[0] - reference_tanh(1.0)).abs() < 1e-6);
    }

    #[test]
    fn std_gelu_opset20_preserves_float64_precision() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ir::{Attribute, NodeId};

        let ep = crate::CpuExecutionProvider::new().unwrap();
        let shape = [2, 2];
        let xs = [
            -3.123_456_789_012_345_f64,
            0.613_579_246_801_357,
            -0.731_234_567_890_123,
            2.123_456_789_012_345,
        ];
        let input = Owned::f64(&shape, &xs).with_view(&shape, &[1, 2]);
        for mode in [None, Some("none"), Some("tanh")] {
            let mut node = Node::new(NodeId(0), "Gelu", vec![], vec![]);
            if let Some(mode) = mode {
                node.attributes.insert(
                    "approximate".into(),
                    Attribute::String(mode.as_bytes().to_vec()),
                );
            }
            let kernel = ep.get_kernel(&node, &[shape.to_vec()], 20).unwrap();
            let mut out = Owned::zeros(DataType::Float64, &shape);
            kernel
                .execute(&[input.view()], &mut [out.view_mut()])
                .unwrap();
            for (i, (got, x)) in out
                .to_f64()
                .into_iter()
                .zip([xs[0], xs[2], xs[1], xs[3]])
                .enumerate()
            {
                let expected = if mode == Some("tanh") {
                    let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3));
                    x * (1.0 + inner.tanh()) / 2.0
                } else {
                    x * libm::erfc(-x / std::f64::consts::SQRT_2) / 2.0
                };
                assert!(
                    (got - expected).abs() <= 2e-15,
                    "{mode:?} at index {i}: GELU({x})={got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn gelu_parallel_f64_inplace_aliased_attr_and_host_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{Attribute, NodeId};

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Gelu Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = cfg!(miri) && pool_width >= 2;

        // 1. Reject invalid `approximate` attribute values.
        let mut bad_attr = Node::new(NodeId(0), "Gelu", vec![], vec![]);
        bad_attr
            .attributes
            .insert("approximate".into(), Attribute::String(b"bogus".to_vec()));
        assert!(StdGeluFactory.create(&bad_attr, &[]).is_err());

        // 2. Parallel Float64 disjoint MaybeUninit<f64> direct write (native-endian typed view).
        let n = if cfg!(miri) { 64usize } else { 16_384usize };
        let vals: Vec<f64> = (0..n).map(|i| (i % 17) as f64 * 0.25 - 2.0).collect();
        let shape = [n];
        let x_view = TensorView::new(
            DevicePtr(vals.as_ptr().cast()),
            DataType::Float64,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let mut uninit = vec![MaybeUninit::<f64>::uninit(); n];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let k = StdGeluKernel {
            tanh: false,
            flops: None,
        };
        assert!(!k.uses_workspace());
        let before = PARALLEL_GELU_F64_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        k.execute(&[x_view], std::slice::from_mut(&mut ov)).unwrap();
        let after = PARALLEL_GELU_F64_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(after > before, "Gelu f64 disjoint expected Backend::Native");
        }
        for (i, slot) in uninit.iter().enumerate() {
            let got = unsafe { slot.assume_init() };
            assert_eq!(got, gelu_f64_scalar(vals[i], false));
        }

        // Contrib Gelu must preserve Float64 range without f32 overflow (1e40 stays finite).
        let big_f64 = [1e40_f64, -1e40_f64];
        let mut big_out = [MaybeUninit::<f64>::uninit(); 2];
        GeluKernel::default()
            .execute(
                &[TensorView::new(
                    DevicePtr(big_f64.as_ptr().cast()),
                    DataType::Float64,
                    &[2],
                    &[1],
                    DeviceId::cpu(),
                )],
                &mut [TensorMut::new(
                    DevicePtrMut(big_out.as_mut_ptr().cast()),
                    DataType::Float64,
                    &[2],
                    &[1],
                    DeviceId::cpu(),
                )],
            )
            .unwrap();
        assert!((unsafe { big_out[0].assume_init() } - 1e40_f64).abs() <= 1e26_f64);
        assert_eq!(unsafe { big_out[1].assume_init() }, 0.0);

        // 3. Parallel Float64 exact in-place.
        let mut inplace = vals.clone();
        let ptr = inplace.as_mut_ptr();
        let before = PARALLEL_GELU_F64_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        StdGeluKernel {
            tanh: true,
            flops: None,
        }
        .execute(
            &[TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Float64,
                &shape,
                &[1],
                DeviceId::cpu(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Float64,
                &shape,
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        let after = PARALLEL_GELU_F64_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(after > before, "Gelu f64 in-place expected Backend::Native");
        }
        for (i, &got) in inplace.iter().enumerate() {
            let want = gelu_f64_scalar(vals[i], true);
            assert!((got - want).abs() <= 1e-14, "idx {i}: {got} != {want}");
        }

        // 4. Float32 exact in-place on GeluKernel (verifies scoped Cow borrow drop before finish_mapped).
        let mut f32_buf = [-1.0f32, 0.0, 1.0, 2.0];
        let fptr = f32_buf.as_mut_ptr();
        GeluKernel::default()
            .execute(
                &[TensorView::new(
                    DevicePtr(fptr.cast()),
                    DataType::Float32,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                )],
                &mut [TensorMut::new(
                    DevicePtrMut(fptr.cast()),
                    DataType::Float32,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                )],
            )
            .unwrap();
        assert_eq!(f32_buf[1], 0.0);
        assert!((f32_buf[2] - reference(1.0)).abs() <= 1e-6);

        // 5. Reject mismatched output shape and non-host device.
        let mut bad_shape = Owned::zeros(DataType::Float64, &[2, n / 2]);
        assert!(k.execute(&[x_view], &mut [bad_shape.view_mut()]).is_err());
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f64>::dangling().as_ptr().cast()),
            DataType::Float64,
            &shape,
            &[1],
            DeviceId::cuda(0),
        );
        assert!(k.execute(&[gpu_in], std::slice::from_mut(&mut ov)).is_err());
    }
}
