//! ONNX window generators: `HannWindow`, `HammingWindow`, and `BlackmanWindow`.

use std::mem::MaybeUninit;

use onnx_runtime_ep_api::window::parse_hamming_coeffs as parse_hamming_coeffs_raw;
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node, Shape};

use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, validate_host_output, write_dense,
};

use super::{check_arity, to_dense_i64};

#[derive(Clone, Copy)]
enum WindowKind {
    Hann,
    Hamming,
    Blackman,
}

impl WindowKind {
    fn name(self) -> &'static str {
        match self {
            Self::Hann => "HannWindow",
            Self::Hamming => "HammingWindow",
            Self::Blackman => "BlackmanWindow",
        }
    }
}

pub struct HannWindowFactory;
pub struct HammingWindowFactory {
    pub since_version: u64,
}
pub struct BlackmanWindowFactory;

fn parse_window_common(op: &str, node: &Node) -> Result<(bool, DataType)> {
    let periodic = match node.attr("periodic") {
        None | Some(Attribute::Int(1)) => true,
        Some(Attribute::Int(0)) => false,
        Some(Attribute::Int(value)) => {
            return Err(EpError::KernelFailed(format!(
                "{op}: `periodic` attribute must be 0 or 1, got {value}"
            )));
        }
        Some(_) => {
            return Err(EpError::KernelFailed(format!(
                "{op}: `periodic` attribute must be an integer"
            )));
        }
    };
    let output_dtype = match node.attr("output_datatype") {
        None => DataType::Float32,
        Some(Attribute::Int(value)) => {
            let dtype = i32::try_from(*value)
                .ok()
                .and_then(DataType::from_onnx)
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "{op}: unsupported output_datatype attribute value {value}"
                    ))
                })?;
            if !super::ARITH_DTYPES.contains(&dtype) {
                return Err(EpError::KernelFailed(format!(
                    "{op}: output_datatype {dtype:?} is not supported by CPU window kernels"
                )));
            }
            dtype
        }
        Some(_) => {
            return Err(EpError::KernelFailed(format!(
                "{op}: `output_datatype` attribute must be an integer"
            )));
        }
    };
    Ok((periodic, output_dtype))
}

fn parse_hamming_coeffs(node: &Node, since_version: u64) -> Result<(f64, f64)> {
    parse_hamming_coeffs_raw(node, since_version).map_err(EpError::KernelFailed)
}

impl KernelFactory for HannWindowFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[Shape],
        _input_dtypes: &[DataType],
    ) -> Option<String> {
        parse_window_common("HannWindow", node)
            .err()
            .map(|err| err.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let (periodic, output_dtype) = parse_window_common("HannWindow", node)?;
        Ok(Box::new(WindowKernel {
            kind: WindowKind::Hann,
            periodic,
            output_dtype: Some(output_dtype),
            alpha: 0.0,
            beta: 0.0,
        }))
    }
}

impl KernelFactory for HammingWindowFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[Shape],
        _input_dtypes: &[DataType],
    ) -> Option<String> {
        if let Err(err) = parse_window_common("HammingWindow", node) {
            return Some(err.to_string());
        }
        parse_hamming_coeffs(node, self.since_version)
            .err()
            .map(|err| err.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let (periodic, output_dtype) = parse_window_common("HammingWindow", node)?;
        let (alpha, beta) = parse_hamming_coeffs(node, self.since_version)?;
        Ok(Box::new(WindowKernel {
            kind: WindowKind::Hamming,
            periodic,
            output_dtype: Some(output_dtype),
            alpha,
            beta,
        }))
    }
}

impl KernelFactory for BlackmanWindowFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[Shape],
        _input_dtypes: &[DataType],
    ) -> Option<String> {
        parse_window_common("BlackmanWindow", node)
            .err()
            .map(|err| err.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let (periodic, output_dtype) = parse_window_common("BlackmanWindow", node)?;
        Ok(Box::new(WindowKernel {
            kind: WindowKind::Blackman,
            periodic,
            output_dtype: Some(output_dtype),
            alpha: 0.0,
            beta: 0.0,
        }))
    }
}

struct WindowKernel {
    kind: WindowKind,
    periodic: bool,
    output_dtype: Option<DataType>,
    alpha: f64,
    beta: f64,
}

impl Kernel for WindowKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.kind.name();
        check_arity(op, inputs, outputs, 1, 1, 1)?;
        inputs[0].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "{op}: size input is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        validate_host_output(op, &outputs[0])?;
        if !inputs[0].shape.is_empty() {
            return Err(EpError::KernelFailed(format!(
                "{op}: size input must be a scalar"
            )));
        }
        let size = to_dense_i64(&inputs[0])?[0];
        let size = usize::try_from(size)
            .map_err(|_| EpError::KernelFailed(format!("{op}: size must be non-negative")))?;
        if outputs[0].shape != [size] {
            return Err(EpError::KernelFailed(format!(
                "{op}: output shape must be [{size}]"
            )));
        }
        let output_dtype = self.output_dtype.ok_or_else(|| {
            EpError::KernelFailed(format!("{op}: unsupported output_datatype attribute"))
        })?;
        if outputs[0].dtype != output_dtype {
            return Err(EpError::KernelFailed(format!(
                "{op}: output dtype {:?} does not match output_datatype {output_dtype:?}",
                outputs[0].dtype
            )));
        }
        if size == 0 {
            return Ok(());
        }

        if output_dtype == DataType::Float64 {
            return write_window_f64(
                op,
                self.kind,
                size,
                self.periodic,
                self.alpha,
                self.beta,
                &mut outputs[0],
            );
        }
        crate::dispatch_arith!(output_dtype, op, T => {
            write_window_typed::<T>(
                op,
                self.kind,
                size,
                self.periodic,
                self.alpha as f32,
                self.beta as f32,
                &mut outputs[0],
            )
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[inline]
fn window_sample_f32(
    kind: WindowKind,
    n: usize,
    size: usize,
    periodic: bool,
    alpha: f32,
    beta: f32,
    denominator: f32,
) -> f32 {
    if size == 1 && !periodic {
        return 1.0_f32;
    }
    let n = n as f32;
    match kind {
        WindowKind::Hann => (n * std::f32::consts::PI / denominator).sin().powi(2),
        WindowKind::Hamming => alpha - (n * std::f32::consts::PI * 2.0 / denominator).cos() * beta,
        WindowKind::Blackman => {
            let mut value = (n * (std::f32::consts::PI * 2.0) / denominator).cos() * -0.5;
            value += (n * (std::f32::consts::PI * 4.0) / denominator).cos() * 0.08;
            value += 0.42;
            value
        }
    }
}

#[inline]
fn window_sample_f64(
    kind: WindowKind,
    n: usize,
    size: usize,
    periodic: bool,
    alpha: f64,
    beta: f64,
    denominator: f64,
) -> f64 {
    if size == 1 && !periodic {
        return 1.0_f64;
    }
    let n = n as f64;
    match kind {
        WindowKind::Hann => (n * std::f64::consts::PI / denominator).sin().powi(2),
        WindowKind::Hamming => alpha - (n * std::f64::consts::PI * 2.0 / denominator).cos() * beta,
        WindowKind::Blackman => {
            let mut value = (n * (std::f64::consts::PI * 2.0) / denominator).cos() * -0.5;
            value += (n * (std::f64::consts::PI * 4.0) / denominator).cos() * 0.08;
            value += 0.42;
            value
        }
    }
}

fn write_window_typed<T: NumericElem + Copy>(
    op: &str,
    kind: WindowKind,
    size: usize,
    periodic: bool,
    alpha: f32,
    beta: f32,
    output: &mut TensorMut,
) -> Result<()> {
    let denominator = if periodic {
        size as f32
    } else {
        size as f32 - 1.0
    };
    let fill = |dst: &mut [MaybeUninit<T>]| {
        for (n, slot) in dst.iter_mut().enumerate() {
            slot.write(T::from_f32_scalar(window_sample_f32(
                kind,
                n,
                size,
                periodic,
                alpha,
                beta,
                denominator,
            )));
        }
    };
    if output_direct_write_eligible_typed::<T>(output, size, &[]) {
        // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
        // host output storage of `size` `T`s; `inputs[0]` was already copied out.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), size)
        };
        fill(dst);
        return Ok(());
    }
    let mut staged = Vec::new();
    staged.try_reserve_exact(size).map_err(|_| {
        EpError::KernelFailed(format!(
            "{op}: failed to allocate {size} output elements; reduce window size"
        ))
    })?;
    fill(&mut staged.spare_capacity_mut()[..size]);
    // SAFETY: `fill` initialized all `size` elements.
    unsafe { staged.set_len(size) };
    write_dense::<T>(output, &staged)
}

fn write_window_f64(
    op: &str,
    kind: WindowKind,
    size: usize,
    periodic: bool,
    alpha: f64,
    beta: f64,
    output: &mut TensorMut,
) -> Result<()> {
    let denominator = if periodic {
        size as f64
    } else {
        size as f64 - 1.0
    };
    let fill = |dst: &mut [MaybeUninit<f64>]| {
        for (n, slot) in dst.iter_mut().enumerate() {
            slot.write(window_sample_f64(
                kind,
                n,
                size,
                periodic,
                alpha,
                beta,
                denominator,
            ));
        }
    };
    if output_direct_write_eligible_typed::<f64>(output, size, &[]) {
        // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
        // host output storage of `size` `f64`s; `inputs[0]` was already copied out.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f64>>(), size)
        };
        fill(dst);
        return Ok(());
    }
    let mut staged = Vec::new();
    staged.try_reserve_exact(size).map_err(|_| {
        EpError::KernelFailed(format!(
            "{op}: failed to allocate {size} output elements; reduce window size"
        ))
    })?;
    fill(&mut staged.spare_capacity_mut()[..size]);
    // SAFETY: `fill` initialized all `size` elements.
    unsafe { staged.set_len(size) };
    write_dense::<f64>(output, &staged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ep_api::window::{
        HAMMING_OPSET17_ALPHA, HAMMING_OPSET17_BETA, HAMMING_OPSET29_ALPHA, HAMMING_OPSET29_BETA,
    };
    use onnx_runtime_ir::{Attribute, NodeId, ValueId, static_shape};

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
        }
    }

    #[test]
    fn window_bf16_matches_widened_f32_reference() {
        let size = Owned::i64(&[], &[5]);
        let mut ref_out = Owned::zeros_f32(&[5]);
        WindowKernel {
            kind: WindowKind::Hann,
            periodic: true,
            output_dtype: Some(DataType::Float32),
            alpha: 0.0,
            beta: 0.0,
        }
        .execute(&[size.view()], &mut [ref_out.view_mut()])
        .unwrap();

        let mut bf16_out = Owned::zeros(DataType::BFloat16, &[5]);
        WindowKernel {
            kind: WindowKind::Hann,
            periodic: true,
            output_dtype: Some(DataType::BFloat16),
            alpha: 0.0,
            beta: 0.0,
        }
        .execute(&[size.view()], &mut [bf16_out.view_mut()])
        .unwrap();
        for (&r, &g) in ref_out
            .to_f32()
            .iter()
            .zip(bf16_out.to_bf16_as_f32().iter())
        {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "window bf16 {g} vs f32 {r}"
            );
        }
    }

    fn run(kind: WindowKind, periodic: bool) -> Vec<f32> {
        let size = Owned::i64(&[], &[5]);
        let mut output = Owned::zeros_f32(&[5]);
        WindowKernel {
            kind,
            periodic,
            output_dtype: Some(DataType::Float32),
            alpha: HAMMING_OPSET17_ALPHA,
            beta: HAMMING_OPSET17_BETA,
        }
        .execute(&[size.view()], &mut [output.view_mut()])
        .unwrap();
        output.to_f32()
    }

    #[test]
    fn hann_periodic_and_symmetric_match_onnx_reference() {
        assert_close(
            &run(WindowKind::Hann, true),
            &[0.0, 0.34549153, 0.90450853, 0.904_508_5, 0.34549144],
        );
        assert_close(
            &run(WindowKind::Hann, false),
            &[0.0, 0.5, 1.0, 0.5, 7.642743e-15],
        );
    }

    #[test]
    fn hamming_periodic_and_symmetric_match_onnx_reference() {
        assert_close(
            &run(WindowKind::Hamming, true),
            &[0.08695652, 0.4024053, 0.9128121, 0.9128121, 0.40240523],
        );
        assert_close(
            &run(WindowKind::Hamming, false),
            &[0.08695652, 0.5434783, 1.0, 0.54347825, 0.08695652],
        );
    }

    #[test]
    fn blackman_periodic_and_symmetric_match_onnx_reference() {
        assert_close(
            &run(WindowKind::Blackman, true),
            &[0.0, 0.20077014, 0.8492299, 0.8492299, 0.20077014],
        );
        assert_close(
            &run(WindowKind::Blackman, false),
            &[0.0, 0.34, 1.0, 0.34, 0.0],
        );
    }

    #[test]
    fn hamming_opset17_vs_opset29_defaults_and_custom_alpha_beta() {
        let ep = CpuExecutionProvider::new().unwrap();
        let make_node = |periodic: i64, alpha: Option<f32>, beta: Option<f32>| {
            let mut node = Node::new(
                NodeId(0),
                "HammingWindow",
                vec![Some(ValueId(0))],
                vec![ValueId(1)],
            );
            node.attributes
                .insert("periodic".into(), Attribute::Int(periodic));
            if let Some(a) = alpha {
                node.attributes.insert("alpha".into(), Attribute::Float(a));
            }
            if let Some(b) = beta {
                node.attributes.insert("beta".into(), Attribute::Float(b));
            }
            node
        };
        let size = Owned::i64(&[], &[5]);

        // Opset 17 preserves 25/46 and 21/46 defaults.
        let mut out17 = Owned::f32(&[5], &[f32::NAN; 5]);
        ep.get_kernel(&make_node(1, None, None), &[], 17)
            .unwrap()
            .execute(&[size.view()], &mut [out17.view_mut()])
            .unwrap();
        assert_close(
            &out17.to_f32(),
            &[0.08695652, 0.4024053, 0.9128121, 0.9128121, 0.40240523],
        );

        // Opset 29 defaults to alpha=0.54, beta=0.46 (matching PyTorch torch.hamming_window).
        let mut out29_periodic = Owned::f32(&[5], &[f32::NAN; 5]);
        ep.get_kernel(&make_node(1, None, None), &[], 29)
            .unwrap()
            .execute(&[size.view()], &mut [out29_periodic.view_mut()])
            .unwrap();
        assert_close(
            &out29_periodic.to_f32(),
            &[0.08, 0.3978522, 0.9121478, 0.9121478, 0.39785212],
        );

        let mut out29_sym = Owned::f32(&[5], &[f32::NAN; 5]);
        ep.get_kernel(&make_node(0, None, None), &[], 29)
            .unwrap()
            .execute(&[size.view()], &mut [out29_sym.view_mut()])
            .unwrap();
        assert_close(&out29_sym.to_f32(), &[0.08, 0.54, 1.0, 0.54, 0.08]);

        // Opset 29 custom alpha=0.5, beta=0.5 matches HannWindow.
        let mut out29_custom = Owned::f32(&[5], &[f32::NAN; 5]);
        ep.get_kernel(&make_node(1, Some(0.5), Some(0.5)), &[], 29)
            .unwrap()
            .execute(&[size.view()], &mut [out29_custom.view_mut()])
            .unwrap();
        assert_close(
            &out29_custom.to_f32(),
            &[0.0, 0.34549153, 0.9045085, 0.9045085, 0.34549144],
        );

        // Opset < 29 rejects explicit alpha/beta attributes clearly.
        let bad_node = make_node(1, Some(0.54), Some(0.46));
        let claim = ep.supports_op(
            &bad_node,
            17,
            &[static_shape([] as [usize; 0])],
            &[DataType::Int64],
            &[],
        );
        assert!(!claim.is_supported());
        assert!(claim.reason().unwrap().contains("opset 29"));
    }

    #[test]
    fn windows_size_one_match_onnx_periodic_and_symmetric_spec() {
        let size_one = Owned::i64(&[], &[1]);
        let size_zero = Owned::i64(&[], &[0]);
        for (kind, alpha, beta, expected_periodic) in [
            (WindowKind::Hann, 0.0, 0.0, 0.0_f64),
            (
                WindowKind::Hamming,
                HAMMING_OPSET17_ALPHA,
                HAMMING_OPSET17_BETA,
                HAMMING_OPSET17_ALPHA - HAMMING_OPSET17_BETA,
            ),
            (
                WindowKind::Hamming,
                HAMMING_OPSET29_ALPHA,
                HAMMING_OPSET29_BETA,
                HAMMING_OPSET29_ALPHA - HAMMING_OPSET29_BETA,
            ),
            (WindowKind::Hamming, 0.6, 0.25, 0.35_f64),
            (WindowKind::Blackman, 0.0, 0.0, 0.0_f64),
        ] {
            for (periodic, expected) in [(false, 1.0_f64), (true, expected_periodic)] {
                let mut out_f32 = Owned::f32(&[1], &[f32::NAN]);
                WindowKernel {
                    kind,
                    periodic,
                    output_dtype: Some(DataType::Float32),
                    alpha,
                    beta,
                }
                .execute(&[size_one.view()], &mut [out_f32.view_mut()])
                .unwrap();
                assert!(
                    (out_f32.to_f32()[0] - expected as f32).abs() <= 1e-6,
                    "{} periodic={periodic}: got {}, expected {expected}",
                    kind.name(),
                    out_f32.to_f32()[0]
                );

                let mut out_f64 = Owned::zeros(DataType::Float64, &[1]);
                WindowKernel {
                    kind,
                    periodic,
                    output_dtype: Some(DataType::Float64),
                    alpha,
                    beta,
                }
                .execute(&[size_one.view()], &mut [out_f64.view_mut()])
                .unwrap();
                let val_f64 = crate::dtype::to_dense::<f64>(&out_f64.view()).unwrap()[0];
                assert!(
                    (val_f64 - expected).abs() <= 1e-12,
                    "{} f64 periodic={periodic}: got {val_f64}, expected {expected}",
                    kind.name()
                );

                let mut empty = Owned::zeros_f32(&[0]);
                WindowKernel {
                    kind,
                    periodic,
                    output_dtype: Some(DataType::Float32),
                    alpha,
                    beta,
                }
                .execute(&[size_zero.view()], &mut [empty.view_mut()])
                .unwrap();
                assert!(empty.to_f32().is_empty());
            }
        }
    }

    #[test]
    fn window_rejects_truncated_output_datatype_non_host_and_writes_uninit_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtrMut};

        // output_datatype with high bits set must not silently truncate to Float32 (1),
        // non-arithmetic dtypes like Bool (9) or String (8) must be declined at claim time,
        // and periodic outside {0, 1} must be rejected.
        let mut bad_node = Node::new(NodeId(0), "HannWindow", vec![], vec![]);
        bad_node
            .attributes
            .insert("output_datatype".into(), Attribute::Int((1i64 << 32) | 1));
        assert!(HannWindowFactory.create(&bad_node, &[]).is_err());
        assert!(
            HannWindowFactory
                .unsupported_reason(&bad_node, 17, &[], &[DataType::Int64])
                .is_some()
        );

        let mut bool_node = Node::new(NodeId(0), "BlackmanWindow", vec![], vec![]);
        bool_node
            .attributes
            .insert("output_datatype".into(), Attribute::Int(9));
        assert!(
            BlackmanWindowFactory
                .unsupported_reason(&bool_node, 17, &[], &[DataType::Int64])
                .is_some()
        );
        assert!(BlackmanWindowFactory.create(&bool_node, &[]).is_err());

        let mut bad_periodic = Node::new(NodeId(0), "HammingWindow", vec![], vec![]);
        bad_periodic
            .attributes
            .insert("periodic".into(), Attribute::Int(2));
        assert!(
            HammingWindowFactory { since_version: 29 }
                .unsupported_reason(&bad_periodic, 29, &[], &[DataType::Int64])
                .is_some()
        );

        // Direct write into MaybeUninit<f32> output and reject non-host output.
        let size = Owned::i64(&[], &[4]);
        let mut uninit = [MaybeUninit::<f32>::uninit(); 4];
        let mut out_mut = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        WindowKernel {
            kind: WindowKind::Hann,
            periodic: true,
            output_dtype: Some(DataType::Float32),
            alpha: 0.0,
            beta: 0.0,
        }
        .execute(&[size.view()], std::slice::from_mut(&mut out_mut))
        .unwrap();
        let got: Vec<f32> = uninit.iter().map(|s| unsafe { s.assume_init() }).collect();
        assert_close(&got, &[0.0, 0.5, 1.0, 0.5]);

        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            WindowKernel {
                kind: WindowKind::Hann,
                periodic: true,
                output_dtype: Some(DataType::Float32),
                alpha: 0.0,
                beta: 0.0,
            }
            .execute(&[size.view()], std::slice::from_mut(&mut gpu_out))
            .is_err()
        );
    }
}
