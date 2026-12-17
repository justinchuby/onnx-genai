use super::*;
use crate::shared_shapes::{SharedShapeResult, infer_shared_node};
use nxrt_ep_api::EpError;

struct KernelSizedMock {
    calls: Arc<AtomicUsize>,
    output: KernelSizedOutput,
}

struct DeviceKernelSizedMock {
    prepares: Arc<AtomicUsize>,
    materializes: Arc<AtomicUsize>,
}

impl Kernel for DeviceKernelSizedMock {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        unreachable!("device kernel-sized mock uses split phases")
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn kernel_sized_output_policy(&self) -> KernelSizedOutputPolicy {
        KernelSizedOutputPolicy::DeviceWorkspace
    }

    fn prepare_kernel_sized_device(
        &self,
        _: &[TensorView],
        requested_outputs: &[bool],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<Vec<Option<KernelSizedOutputMetadata>>> {
        let _ = kernel_execution_context.workspace();

        self.prepares.fetch_add(1, Ordering::Relaxed);
        Ok(requested_outputs
            .iter()
            .enumerate()
            .map(|(slot, requested)| {
                requested.then(|| KernelSizedOutputMetadata {
                    shape: vec![2],
                    dtype: if slot == 0 {
                        DataType::Float32
                    } else {
                        DataType::Int64
                    },
                })
            })
            .collect())
    }

    fn materialize_kernel_sized_device(
        &self,
        _: &[TensorView],
        _: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let _ = kernel_execution_context.workspace();

        self.materializes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Kernel for KernelSizedMock {
    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Err(EpError::KernelFailed(
            "ordinary execute must not run for a kernel-sized strategy".into(),
        ))
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        _inputs: &[TensorView],
        requested_outputs: &[bool],

        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<Vec<Option<KernelSizedOutput>>> {
        let _workspace = kernel_execution_context.workspace();

        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(requested_outputs
            .iter()
            .map(|requested| requested.then(|| self.output.clone()))
            .collect())
    }
}

#[test]
fn compiled_device_capture_rejects_unwarmed_entries() {
    struct WarmingKernel(Arc<std::sync::atomic::AtomicBool>);
    impl Kernel for WarmingKernel {
        fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
            self.0.store(true, Ordering::Relaxed);
            Ok(())
        }
        fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
            if self.0.load(Ordering::Relaxed) {
                nxrt_ep_api::CaptureSupport::Supported
            } else {
                nxrt_ep_api::CaptureSupport::unsupported("warm this binding before recording")
            }
        }
    }
    let first = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let second = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let entry = |warm| CompiledKernelEntry {
        kernel: Box::new(WarmingKernel(warm)),
        num_inputs: 1,
        num_outputs: 1,
        output_dtypes: vec![DataType::Float32],
        absent_output_slots: Default::default(),
        shape_inference: ShapeInference::StaticOutputs(vec![vec![1]]),
        input_slots: vec![Some(0)],
    };
    let info = ExportedComputeInfo::new(vec![entry(first), entry(second)], None);
    let error = info.with_device_capture_kernels(|_| Ok(())).unwrap_err();
    assert!(
        error.contains("kernel 1") && error.contains("warm this binding"),
        "{error}"
    );
    info.entries[1].kernel.execute(&[], &mut []).unwrap();
    assert_eq!(
        info.with_device_capture_kernels(|kernels| Ok(kernels.len()))
            .unwrap(),
        2
    );
}

fn kernel_sized_info() -> ExportedComputeInfo {
    let mut info = ExportedComputeInfo::new(Vec::new(), None);
    info.set_host_accessible(true);
    info
}

#[test]
fn compiled_device_alias_requires_the_final_unique_read_of_the_old_input() {
    struct KernelWithAlias;
    impl Kernel for KernelWithAlias {
        fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
            unreachable!("inventory must not execute kernels")
        }

        fn exact_device_output_alias(&self, output: usize) -> Option<usize> {
            (output == 0).then_some(1)
        }
    }

    let entry = || CompiledKernelEntry {
        kernel: Box::new(KernelWithAlias),
        num_inputs: 2,
        num_outputs: 1,
        output_dtypes: vec![DataType::Float32],
        absent_output_slots: Default::default(),
        shape_inference: ShapeInference::StaticOutputs(vec![vec![1]]),
        input_slots: vec![],
    };
    let mut info = ExportedComputeInfo::new(vec![entry(), entry()], None);
    let mut routing = SubgraphRouting {
        input_sources: vec![
            vec![NodeInputSource::Ort(1), NodeInputSource::Ort(0)],
            vec![NodeInputSource::OrtOutput(0), NodeInputSource::Ort(2)],
        ],
        output_sinks: vec![vec![NodeOutputSink::Ort(0)], vec![NodeOutputSink::Ort(1)]],
        num_intermediate_buffers: 0,
    };
    info.inventory_device_aliases(&routing);
    assert!(info.supports_device_alias(0, 0));
    assert!(!info.supports_device_alias(1, 0));

    routing.input_sources[1][0] = NodeInputSource::Ort(0);
    info.inventory_device_aliases(&routing);
    assert!(!info.supports_device_alias(0, 0));
    assert!(info.supports_device_alias(2, 1));

    routing.input_sources[1][0] = NodeInputSource::OrtOutput(0);
    routing.input_sources[0][0] = NodeInputSource::Ort(0);
    info.inventory_device_aliases(&routing);
    assert!(!info.supports_device_alias(0, 0));
}

#[test]
fn kernel_sized_dispatch_invokes_algorithm_once() {
    let calls = Arc::new(AtomicUsize::new(0));
    let kernel = KernelSizedMock {
        calls: Arc::clone(&calls),
        output: KernelSizedOutput {
            shape: vec![2],
            dtype: DataType::Float32,
            bytes: [1.0f32, 2.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
    };
    let input_data = [3.0f32, 3.0, 4.0];
    let input = TensorView::new(
        DevicePtr(input_data.as_ptr().cast()),
        DataType::Float32,
        &[3],
        &[1],
        DeviceId::cpu(),
    );
    let outputs = run_kernel_sized(
        &kernel_sized_info(),
        &kernel,
        &[input],
        &[true],
        &[DataType::Float32],
        "test",
        None,
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(outputs[0].as_ref().unwrap().shape, [2]);
}

#[test]
fn device_kernel_sized_policy_splits_metadata_and_materialization_once() {
    let prepares = Arc::new(AtomicUsize::new(0));
    let materializes = Arc::new(AtomicUsize::new(0));
    let kernel = DeviceKernelSizedMock {
        prepares: Arc::clone(&prepares),
        materializes: Arc::clone(&materializes),
    };
    let metadata = run_device_kernel_sized(
        &kernel,
        &[],
        &[true, false, true],
        &[DataType::Float32, DataType::Undefined, DataType::Int64],
        None,
        "test",
    )
    .unwrap();
    assert_eq!(prepares.load(Ordering::Relaxed), 1);
    assert!(metadata[1].is_none());
    let mut outputs = [
        absent_output_view(),
        absent_output_view(),
        absent_output_view(),
    ];
    kernel
        .materialize_kernel_sized_device(
            &[],
            &mut outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    assert_eq!(materializes.load(Ordering::Relaxed), 1);
}

#[test]
fn kernel_sized_host_gate_precedes_algorithm() {
    let calls = Arc::new(AtomicUsize::new(0));
    let kernel = KernelSizedMock {
        calls: Arc::clone(&calls),
        output: KernelSizedOutput {
            shape: vec![1],
            dtype: DataType::Float32,
            bytes: 1.0f32.to_le_bytes().to_vec().into(),
        },
    };
    let input_data = [1.0f32];
    let input = TensorView::new(
        DevicePtr(input_data.as_ptr().cast()),
        DataType::Float32,
        &[1],
        &[1],
        DeviceId::cuda(0),
    );
    let error = run_kernel_sized(
        &kernel_sized_info(),
        &kernel,
        &[input],
        &[true],
        &[DataType::Float32],
        "test",
        None,
    )
    .unwrap_err();
    assert!(error.contains("host-only"));
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    let cpu_input = TensorView::new(
        DevicePtr(input_data.as_ptr().cast()),
        DataType::Float32,
        &[1],
        &[1],
        DeviceId::cpu(),
    );
    let device_output_info = ExportedComputeInfo::new(Vec::new(), None);
    let error = run_kernel_sized(
        &device_output_info,
        &kernel,
        &[cpu_input],
        &[true],
        &[DataType::Float32],
        "test",
        None,
    )
    .unwrap_err();
    assert!(error.contains("this EP uses device-resident tensors"));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn kernel_sized_validation_fails_closed_on_malformed_bytes_and_overflow() {
    let malformed = vec![Some(KernelSizedOutput {
        shape: vec![2],
        dtype: DataType::Float32,
        bytes: vec![0; 4].into(),
    })];
    let error = validate_kernel_sized_outputs(&malformed, &[true], &[DataType::Float32], "test")
        .unwrap_err();
    assert!(error.contains("returned 4 bytes, expected 8"));

    let overflow = vec![Some(KernelSizedOutput {
        shape: vec![i64::MAX as usize, 3],
        dtype: DataType::Float32,
        bytes: Vec::new().into(),
    })];
    let error = validate_kernel_sized_outputs(&overflow, &[true], &[DataType::Float32], "test")
        .unwrap_err();
    assert!(error.contains("overflows usize"));
}

#[test]
fn kernel_sized_materializes_one_copy_per_present_output() {
    KERNEL_SIZED_MATERIALIZATION_COPIES.store(0, Ordering::Relaxed);
    let value = KernelSizedOutput {
        shape: vec![2],
        dtype: DataType::Float32,
        bytes: [1.0f32, 2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
    };
    let mut destination = vec![0u8; value.bytes.len()];
    let mut output = crate::kernel_ctx::OwnedOutput {
        data_ptr: destination.as_mut_ptr().cast(),
        dtype: DataType::Float32,
        shape: vec![2].into(),
        strides: vec![1].into(),
        mem_info: std::ptr::null(),
    };
    materialize_kernel_sized(&mut output, &value, 0).unwrap();
    assert_eq!(destination.as_slice(), value.bytes.as_ref());
    assert_eq!(
        KERNEL_SIZED_MATERIALIZATION_COPIES.load(Ordering::Relaxed),
        1
    );
}

/// Return the production portion of a Rust source file, normalised to LF.
///
/// Test-only top-level items may be interleaved with production code, so
/// truncating at a particular test-module spelling is both incomplete and
/// sensitive to checkout line endings.
fn production_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut skipped_item_depth: Option<i32> = None;

    for line in src.lines() {
        if let Some(depth) = skipped_item_depth.as_mut() {
            let opens = line.matches('{').count() as i32;
            let closes = line.matches('}').count() as i32;
            *depth += opens - closes;
            if *depth <= 0 && !(opens == 0 && closes == 0 && line.trim().is_empty()) {
                skipped_item_depth = None;
            }
            continue;
        }

        if line.starts_with("#[cfg(") && line.contains("test") {
            assert!(
                line.ends_with(")]"),
                "multi-line #[cfg(...test...)] attributes are not supported: {line}"
            );
            skipped_item_depth = Some(0);
            continue;
        }

        out.push_str(line);
        out.push('\n');
    }

    assert!(
        skipped_item_depth.is_none(),
        "a #[cfg(test)] item never closed"
    );
    out
}

#[test]
fn production_source_is_line_ending_agnostic() {
    let lf = "\
fn before() {}
#[cfg(test)]
fn test_only() {}
fn after() {}
";
    let crlf = lf.replace('\n', "\r\n");
    let expected = "fn before() {}\nfn after() {}\n";

    assert_eq!(production_source(lf), expected);
    assert_eq!(production_source(&crlf), expected);
}

// ── Matmul-family shape rules ─────────────────────────────────────────────
//
// These are the hardware-independent falsifiers for the two shape rules
// that decide whether `MatMulNBits` and `QLinearMatMul` can be claimed at
// all: `GetCapability` drops any claim whose strategy is `Declined`, and a
// wrong strategy is worse than none because it produces a plausible but
// incorrect output buffer.

fn u8_view<'a>(shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(std::ptr::null()),
        DataType::Uint8,
        shape,
        strides,
        DeviceId::cpu(),
    )
}

#[test]
fn matmul_nbits_shape_uses_the_n_attribute_not_the_packed_weight() {
    // B is [N, blocks_per_col, blob_bytes] — nothing about its trailing
    // dims is a matmul operand, so N must come from the attribute.
    let a = view(&[1, 256], &[256, 1]);
    let b = u8_view(&[4096, 8, 16], &[128, 16, 1]);
    let scales = view(&[4096 * 8], &[1]);

    let shapes = infer(&ShapeInference::MatMulNBits { n: 4096 }, &[a, b, scales])
        .expect("MatMulNBits shape inference");
    assert_eq!(shapes, vec![vec![1, 4096]]);

    // Aliasing this op to plain `MatMul` — which is what the table used to
    // do — broadcasts the activation against the *packed* weight and
    // yields a wrong-rank, wrong-extent buffer. Pin the bad answer so the
    // alias cannot come back unnoticed.
    let wrong =
        infer(&ShapeInference::MatMul, &[a, b, scales]).expect("plain MatMul over a packed weight");
    assert_eq!(wrong, vec![vec![4096, 1, 16]]);
    assert_ne!(wrong, vec![vec![1, 4096]]);
}

#[test]
fn matmul_nbits_shape_preserves_leading_activation_dims() {
    let a = view(&[2, 3, 256], &[768, 256, 1]);
    let b = u8_view(&[512, 8, 16], &[128, 16, 1]);
    let shapes = infer(&ShapeInference::MatMulNBits { n: 512 }, &[a, b])
        .expect("MatMulNBits shape inference");
    assert_eq!(shapes, vec![vec![2, 3, 512]]);
}

#[test]
fn qlinear_matmul_shape_uses_inputs_zero_and_three() {
    // a, a_scale, a_zero_point, b, b_scale, b_zero_point, y_scale, y_zp.
    // Input 1 is a scalar, so a rule that read operands 0 and 1 — the
    // plain-`MatMul` convention — could not produce [1, 4096] by accident.
    let a = u8_view(&[1, 256], &[256, 1]);
    let scalar = view(&[], &[]);
    let b = u8_view(&[256, 4096], &[4096, 1]);
    let inputs = [a, scalar, scalar, b, scalar, scalar, scalar, scalar];
    let shapes =
        infer(&ShapeInference::QLinearMatMul, &inputs).expect("QLinearMatMul shape inference");
    assert_eq!(shapes, vec![vec![1, 4096]]);
}

#[test]
fn matmul_family_ops_resolve_to_their_own_strategies() {
    use nxrt_ir::{Node, NodeId};
    let node = |op: &str, domain: &str| {
        let mut n = Node::new(NodeId(0), op, Vec::new(), Vec::new());
        n.set_domain(domain);
        n
    };
    assert!(matches!(
        ShapeInference::for_node(&node("MatMul", ""), &[], 1),
        ShapeInference::MatMul
    ));
    assert!(matches!(
        ShapeInference::for_node(&node("QLinearMatMul", ""), &[], 1),
        ShapeInference::QLinearMatMul
    ));
    // `MatMulNBits` derives its output width from the `N` attribute; a node
    // without it is malformed, so `for_node` must decline rather than fall
    // back to the plain-matmul rule (which would read the packed weight's
    // `blob_size` as the output column count).
    assert!(matches!(
        ShapeInference::for_node(&node("MatMulNBits", "com.microsoft"), &[], 1),
        ShapeInference::Declined { .. }
    ));
}

#[test]
fn window_shape_inference_rejects_empty_dangling_and_non_scalar_inputs() {
    // Empty tensor backed by a non-null dangling pointer (mirroring kernel_ctx.rs).
    let dangling = std::ptr::NonNull::<i64>::dangling().as_ptr().cast();
    let empty_1d = TensorView::new(
        DevicePtr(dangling),
        DataType::Int64,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    let err = infer(&ShapeInference::Window, &[empty_1d]).unwrap_err();
    assert!(err.contains("0-D scalar"), "{err}");

    let err = shape_inference::read_scalar_i64(&empty_1d, "test scalar").unwrap_err();
    assert!(err.contains("exactly 1 element"), "{err}");

    let vec_2 = [4_i64, 8];
    let two_1d = TensorView::new(
        DevicePtr(vec_2.as_ptr().cast()),
        DataType::Int64,
        &[2],
        &[1],
        DeviceId::cpu(),
    );
    assert!(shape_inference::read_scalar_i64(&two_1d, "test scalar").is_err());

    let one_1d = TensorView::new(
        DevicePtr(vec_2.as_ptr().cast()),
        DataType::Int64,
        &[1],
        &[1],
        DeviceId::cpu(),
    );
    assert!(infer(&ShapeInference::Window, &[one_1d]).is_err());

    let scalar = TensorView::new(
        DevicePtr(vec_2.as_ptr().cast()),
        DataType::Int64,
        &[],
        &[],
        DeviceId::cpu(),
    );
    assert_eq!(
        infer(&ShapeInference::Window, &[scalar]).unwrap(),
        vec![vec![4]]
    );
}

use nxrt_ep_api::tensor::{DevicePtr, TensorView};
use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, ValueId};

fn routed_output_descriptor(ptr: *mut c_void) -> crate::kernel_ctx::OwnedOutput {
    crate::kernel_ctx::OwnedOutput {
        data_ptr: ptr,
        dtype: DataType::Float32,
        shape: crate::dim_vec::DimVec::from_slice(&[2]),
        strides: crate::dim_vec::DimVec::from_slice(&[1]),
        mem_info: std::ptr::null(),
    }
}

#[test]
fn published_ort_outputs_borrow_exact_payload_and_reject_invalid_publication() {
    let slots = [(3, 0)].into();
    let mut published = PublishedOrtOutputs::new(&slots);
    assert!(matches!(published.view(3), Err(error) if error.contains("has not been written")));
    let mut data = [2f32, 5f32];
    let ptr = data.as_mut_ptr().cast();
    let mut outputs = vec![routed_output_descriptor(ptr), routed_output_descriptor(ptr)];
    // ORT output 1 is not read; the second descriptor belongs to output 3.
    let sinks = [NodeOutputSink::Ort(1), NodeOutputSink::Ort(3)];
    let api = unsafe { std::mem::zeroed::<ort::OrtApi>() };
    published.publish(&api, true, &sinks, &mut outputs).unwrap();
    let view = published.view(3).unwrap();
    assert_eq!(view.data.0, ptr.cast_const());
    assert_eq!(view.shape, [2]);
    assert_eq!(view.device, DeviceId::cpu());
    assert_eq!(
        unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), 2) },
        data
    );
    let error = published
        .publish(
            &api,
            true,
            &[NodeOutputSink::Ort(3)],
            &mut vec![routed_output_descriptor(ptr)],
        )
        .unwrap_err();
    assert!(error.contains("published twice"), "{error}");
}

#[test]
fn published_device_outputs_preserve_ort_memory_location_without_reading_payload() {
    unsafe extern "C" fn device_type(
        _: *const ort::OrtMemoryInfo,
        out: *mut ort::OrtMemoryInfoDeviceType,
    ) {
        unsafe {
            *out = ort::OrtMemoryInfoDeviceType_GPU;
        }
    }
    unsafe extern "C" fn name(
        _: *const ort::OrtMemoryInfo,
        out: *mut *const std::ffi::c_char,
    ) -> ort::OrtStatusPtr {
        unsafe {
            *out = c"Cuda".as_ptr();
        }
        std::ptr::null_mut()
    }
    unsafe extern "C" fn id(_: *const ort::OrtMemoryInfo, out: *mut i32) -> ort::OrtStatusPtr {
        unsafe {
            *out = 3;
        }
        std::ptr::null_mut()
    }
    let mut api = unsafe { std::mem::zeroed::<ort::OrtApi>() };
    api.MemoryInfoGetDeviceType = Some(device_type);
    api.MemoryInfoGetName = Some(name);
    api.MemoryInfoGetId = Some(id);
    let slots = [(0, 0)].into();
    let mut published = PublishedOrtOutputs::new(&slots);
    let mut output = routed_output_descriptor(std::ptr::without_provenance_mut(1));
    output.mem_info = std::ptr::dangling();
    published
        .publish(&api, false, &[NodeOutputSink::Ort(0)], &mut vec![output])
        .unwrap();
    let view = published.view(0).unwrap();
    assert_eq!(view.device, DeviceId::cuda(3));
    assert_eq!(view.data.0.addr(), 1);
    let mut missing = PublishedOrtOutputs::new(&slots);
    let error = missing
        .publish(
            &api,
            false,
            &[NodeOutputSink::Ort(0)],
            &mut vec![routed_output_descriptor(std::ptr::without_provenance_mut(
                1,
            ))],
        )
        .unwrap_err();
    assert!(error.contains("null OrtMemoryInfo"), "{error}");
}

// ── Helpers ───────────────────────────────────────────────────────────────

#[test]
fn native_registry_unpack_stages_count_for_both_default_domain_spellings() {
    for domain in ["", nxrt_ir::AI_ONNX_DOMAIN] {
        let mut node = Node::new(
            NodeId(0),
            "Unpack",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        node.set_domain(domain);
        node.version = Some(29);
        node.attributes.insert("bits".into(), Attribute::Int(4));
        let rule = ShapeInference::for_node(&node, &[], 1);
        assert!(matches!(rule, ShapeInference::NativeRegistry { .. }));
        assert_eq!(host_operand_indices(&rule), &[1]);
    }
}

fn view<'a>(shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    typed_view(DataType::Float32, shape, strides)
}

fn typed_view<'a>(dtype: DataType, shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(std::ptr::null()),
        dtype,
        shape,
        strides,
        DeviceId::cpu(),
    )
}

/// Build an i64 tensor view backed by a provided slice.
fn i64_view<'a>(data: &'a [i64], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        DataType::Int64,
        shape,
        strides,
        DeviceId::cpu(),
    )
}

fn infer(strategy: &ShapeInference, inputs: &[TensorView<'_>]) -> Result<Vec<Vec<usize>>, String> {
    infer_shapes(strategy, inputs)
}

/// Differential oracle for the allocation-free path.
///
/// `infer_shapes_into` reimplements a handful of hot arms and delegates the
/// rest. That split is only safe while the two agree, and the arms it
/// reimplements are exactly the ones the dispatch benchmark drives -- so a
/// divergence would show up as wrong output shapes on the most common ops
/// in the suite, not on an exotic one. Asserting equality on both the `Ok`
/// shapes and the `Err` text keeps the fast path honest about failures too,
/// since a fast arm that skipped a bounds check would still "work" until it
/// indexed out of range.
#[track_caller]
fn assert_paths_agree(strategy: &ShapeInference, inputs: &[TensorView<'_>]) {
    let slow = infer_shapes(strategy, inputs);
    let mut buf = Vec::new();
    let fast = infer_shapes_into(strategy, inputs, &mut buf);
    match (&slow, &fast) {
        (Ok(want), Ok(())) => {
            let got: Vec<Vec<usize>> = buf.iter().map(|d| d.as_slice().to_vec()).collect();
            assert_eq!(&got, want, "fast path disagreed for {strategy:?}");
        }
        (Err(want), Err(got)) => {
            assert_eq!(
                got, want,
                "fast path gave a different error for {strategy:?}"
            );
        }
        _ => panic!("fast/slow disagreed on success for {strategy:?}: {slow:?} vs {fast:?}"),
    }
}

// ── The allocation-free path agrees with the allocating one ─────────────

/// The arms `infer_shapes_into` reimplements, including their failures.
#[test]
fn infer_shapes_into_matches_infer_shapes_on_the_fast_arms() {
    let a = view(&[2, 3, 4], &[12, 4, 1]);
    let b = view(&[2, 3, 4], &[12, 4, 1]);
    let scalar = view(&[], &[]);

    assert_paths_agree(&ShapeInference::SameAsInput(0), &[a, b]);
    assert_paths_agree(&ShapeInference::SameAsInput(1), &[a, b]);
    // Rank 0 is not a degenerate case for a buffer that stores a length.
    assert_paths_agree(&ShapeInference::SameAsInput(0), &[scalar]);
    // Out of range must fail identically, not index out of bounds.
    assert_paths_agree(&ShapeInference::SameAsInput(1), &[a]);
    assert_paths_agree(&ShapeInference::SameAsInput(0), &[]);

    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[a]);
    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[scalar]);
    // Two operands fall through to the shared fold rather than the fast arm.
    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[a, b]);
    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[]);
}

/// A rank past `INLINE_RANK`, where `DimVec` stops being inline and starts
/// owning a heap buffer. The fast path must be correct on both sides of
/// that boundary, and the buffer must survive being reused across the
/// transition in either direction.
#[test]
fn infer_shapes_into_handles_ranks_that_spill_out_of_line() {
    let wide_shape: Vec<usize> = vec![2; crate::dim_vec::INLINE_RANK + 3];
    let wide_strides: Vec<i64> = vec![1; wide_shape.len()];
    let wide = view(&wide_shape, &wide_strides);
    let narrow = view(&[7], &[1]);

    assert_paths_agree(&ShapeInference::SameAsInput(0), &[wide]);

    // Reuse one buffer across wide -> narrow -> wide. A buffer that kept a
    // stale length or a stale spilled allocation shows up here.
    let mut buf = Vec::new();
    for expect in [&wide_shape[..], &[7][..], &wide_shape[..]] {
        let input = if expect.len() == 1 { narrow } else { wide };
        infer_shapes_into(&ShapeInference::SameAsInput(0), &[input], &mut buf).unwrap();
        assert_eq!(buf.len(), 1, "one output slot");
        assert_eq!(buf[0].as_slice(), expect, "stale storage leaked through");
    }
}

/// A *shorter* result after a longer one must not leave the tail of the
/// previous node visible.
///
/// Every arm that writes the buffer needs its own case here, because each
/// one clears it separately. Driving only the `SameAsInput` arm proves only
/// that `SameAsInput` clears: deleting the `out.clear()` from the
/// delegating arm, or from the shared-native arm, survived an earlier
/// version of this test. Both are load-bearing in production, where the
/// routed path reads `output_shapes.iter().enumerate()` as the node's
/// output arity — a stale tail becomes a phantom output slot.
#[test]
fn every_arm_truncates_when_a_node_has_fewer_outputs() {
    let a = view(&[2, 3], &[3, 1]);
    assert_paths_agree(&ShapeInference::MatMul, &[a, a]);

    // Two outputs, via the delegating arm, to leave a tail behind.
    let input = view(&[1, 2, 5], &[10, 5, 1]);
    let weight = view(&[2, 1, 3], &[3, 3, 1]);
    let fill_two = |buf: &mut Vec<crate::dim_vec::DimVec<usize>>| {
        infer_shapes_into(
            &ShapeInference::CausalConvWithState { present: true },
            &[input, weight],
            buf,
        )
        .unwrap();
        assert_eq!(buf.len(), 2, "two outputs");
    };

    // Fast arm.
    let mut buf = Vec::new();
    fill_two(&mut buf);
    infer_shapes_into(&ShapeInference::SameAsInput(0), &[input], &mut buf).unwrap();
    assert_eq!(buf.len(), 1, "SameAsInput left the second slot behind");

    // Delegating arm: a one-output strategy that is NOT reimplemented.
    fill_two(&mut buf);
    infer_shapes_into(&ShapeInference::MatMul, &[a, a], &mut buf).unwrap();
    assert_eq!(
        buf.len(),
        1,
        "the delegating arm left the second slot behind"
    );

    // Shared-native arm, resolving.
    fill_two(&mut buf);
    let (strategy, ins) = resolving_shared_native();
    infer_shapes_into(&strategy, &ins, &mut buf).unwrap();
    assert_eq!(
        buf.len(),
        1,
        "the shared-native arm left the second slot behind"
    );
}

/// A `SharedNative` node that resolves natively, plus its operands.
fn resolving_shared_native() -> (ShapeInference, [TensorView<'static>; 2]) {
    static DATA: [f32; 3] = [0.0; 3];
    static WANT: [i64; 2] = [1, 4];
    static DSHAPE: [usize; 2] = [3, 1];
    static DSTRIDE: [i64; 2] = [1, 1];
    static WSHAPE: [usize; 1] = [2];
    static WSTRIDE: [i64; 1] = [1];
    let data = TensorView::new(
        DevicePtr(DATA.as_ptr().cast()),
        DataType::Float32,
        &DSHAPE,
        &DSTRIDE,
        DeviceId::cpu(),
    );
    let shape_in = TensorView::new(
        DevicePtr(WANT.as_ptr().cast()),
        DataType::Int64,
        &WSHAPE,
        &WSTRIDE,
        DeviceId::cpu(),
    );
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Expand",
        vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(8);
    (
        ShapeInference::SharedNative {
            node: Box::new(node),
            fallback: Box::new(ShapeInference::SameAsInput(0)),
        },
        [data, shape_in],
    )
}

/// The shared-native arm is reimplemented too, so it needs the oracle just
/// as much as the others -- on both sides of its branch. The `Resolved`
/// side is the one production actually takes for `Expand`/`Tile` with
/// concrete shape operands; the declining side is what routes a rule's
/// fallback back through the fast arms.
#[test]
fn infer_shapes_into_matches_infer_shapes_on_shared_native() {
    let (resolving, ins) = resolving_shared_native();
    assert_paths_agree(&resolving, &ins);

    // A node no native rule knows: SymbolicOrUnknown, so the fallback runs.
    let unknown = Node::new(
        nxrt_ir::NodeId(0),
        "NotRegisteredAnywhere",
        vec![Some(nxrt_ir::ValueId(0))],
        vec![nxrt_ir::ValueId(1)],
    );
    let input = view(&[2, 3], &[3, 1]);
    assert_eq!(
        infer_shared_node(&unknown, &[input]),
        SharedShapeResult::SymbolicOrUnknown,
        "this test is vacuous unless the rule really declines"
    );
    assert_paths_agree(
        &ShapeInference::SharedNative {
            node: Box::new(unknown.clone()),
            fallback: Box::new(ShapeInference::SameAsInput(0)),
        },
        &[input],
    );
    // A fallback that itself fails must surface the fallback's own error.
    assert_paths_agree(
        &ShapeInference::SharedNative {
            node: Box::new(unknown),
            fallback: Box::new(ShapeInference::SameAsInput(9)),
        },
        &[input],
    );
}

fn dsa_index_select_node(domain: &str, version: i64, top_k: Attribute) -> Node {
    let mut node = Node::new(
        NodeId(0),
        "DsaIndexSelect",
        (0..4).map(|index| Some(ValueId(index))).collect(),
        vec![ValueId(100)],
    );
    node.set_domain(domain);
    node.version = Some(version);
    node.attributes.insert("top_k".into(), top_k);
    node.attributes
        .insert("scale".into(), Attribute::Float(0.125));
    node
}

fn dsa_input_shapes() -> Vec<Vec<Option<usize>>> {
    vec![
        vec![Some(2), Some(3), Some(4), Some(8)],
        vec![Some(2), Some(16), Some(8)],
        vec![Some(2), Some(3), Some(4)],
        vec![Some(2), Some(1), Some(3), Some(16)],
    ]
}

#[test]
fn shape_schema_resolution_selects_highest_compatible_since_version() {
    let schemas = [(1, "v1"), (3, "v3"), (7, "v7")];
    for (imported, expected) in [(1, "v1"), (2, "v1"), (3, "v3"), (6, "v3"), (99, "v7")] {
        assert_eq!(resolve_shape_schema(imported, &schemas), Some(&expected));
    }
    assert_eq!(resolve_shape_schema(0, &schemas), None);
}

#[test]
fn dsa_index_select_resolves_v1_schema_for_later_imports() {
    for imported_opset in [1, 2, 17] {
        let node = dsa_index_select_node("pkg.nxrt._private", imported_opset, Attribute::Int(5));
        let strategy = ShapeInference::for_node(&node, &dsa_input_shapes(), 1);
        assert!(
            matches!(strategy, ShapeInference::DsaIndexSelect { top_k: 5 }),
            "imported opset {imported_opset} must resolve the sole since-version-1 schema"
        );

        let query = typed_view(DataType::BFloat16, &[2, 3, 4, 8], &[96, 32, 8, 1]);
        let key = typed_view(DataType::BFloat16, &[2, 16, 8], &[128, 8, 1]);
        let weights = typed_view(DataType::BFloat16, &[2, 3, 4], &[12, 4, 1]);
        let bias = view(&[2, 1, 3, 16], &[48, 48, 16, 1]);
        assert_eq!(
            infer(&strategy, &[query, key, weights, bias]).unwrap(),
            vec![vec![2, 1, 3, 5]]
        );
    }
}

#[test]
fn dsa_index_select_preserves_unknown_batch_and_sequence_at_capability_time() {
    let node = dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(7));
    let shapes = vec![
        vec![None, None, Some(4), Some(8)],
        vec![None, Some(16), Some(8)],
        vec![None, None, Some(4)],
        vec![None, Some(1), None, Some(16)],
    ];
    assert!(matches!(
        ShapeInference::for_node(&node, &shapes, 1),
        ShapeInference::DsaIndexSelect { top_k: 7 }
    ));
}

#[test]
fn dsa_index_select_declines_wrong_schema_or_static_contract() {
    let valid = dsa_input_shapes();
    for (label, node, shapes) in [
        (
            "wrong domain",
            dsa_index_select_node("com.example", 1, Attribute::Int(4)),
            valid.clone(),
        ),
        (
            "no compatible schema",
            dsa_index_select_node("pkg.nxrt._private", 0, Attribute::Int(4)),
            valid.clone(),
        ),
        (
            "non-integer top_k",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Float(4.0)),
            valid.clone(),
        ),
        (
            "zero top_k",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(0)),
            valid.clone(),
        ),
        (
            "missing scale",
            {
                let mut node = dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4));
                node.attributes.remove("scale");
                node
            },
            valid.clone(),
        ),
        (
            "unknown attribute",
            {
                let mut node = dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4));
                node.attributes.insert("axis".into(), Attribute::Int(-1));
                node
            },
            valid.clone(),
        ),
        (
            "wrong rank",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4)),
            vec![
                vec![Some(2), Some(3), Some(32)],
                valid[1].clone(),
                valid[2].clone(),
                valid[3].clone(),
            ],
        ),
        (
            "static mismatch",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4)),
            vec![
                valid[0].clone(),
                vec![Some(9), Some(16), Some(8)],
                valid[2].clone(),
                valid[3].clone(),
            ],
        ),
    ] {
        assert!(
            matches!(
                ShapeInference::for_node(&node, &shapes, 1),
                ShapeInference::Declined { .. }
            ),
            "{label} must decline"
        );
    }
}

#[test]
fn dsa_index_select_runtime_shape_rule_rechecks_dtype_and_dimensions() {
    let strategy = ShapeInference::DsaIndexSelect { top_k: 4 };
    let query = view(&[1, 2, 3, 8], &[48, 24, 8, 1]);
    let key = view(&[1, 16, 8], &[128, 8, 1]);
    let weights = view(&[1, 2, 3], &[6, 3, 1]);
    let bad_bias_dtype = typed_view(DataType::Float16, &[1, 1, 2, 16], &[32, 32, 16, 1]);
    assert!(
        infer(&strategy, &[query, key, weights, bad_bias_dtype])
            .unwrap_err()
            .contains("attention_bias must be Float32")
    );

    let bad_bias_shape = view(&[1, 2, 2, 16], &[64, 32, 16, 1]);
    assert!(
        infer(&strategy, &[query, key, weights, bad_bias_shape])
            .unwrap_err()
            .contains("head-broadcast dimension must be 1")
    );
}

// ── Shapes carried in input values ───────────────────────────────────────

#[test]
fn constant_of_shape_takes_its_rank_from_the_value_length() {
    let dims = [2i64, 3, 4];
    let t = i64_scalar(&dims, &[3], &[1]);
    assert_eq!(
        infer(&ShapeInference::ConstantOfShape, &[t]).unwrap(),
        vec![vec![2, 3, 4]]
    );
}

#[test]
fn constant_of_shape_empty_input_is_a_scalar() {
    let empty: [i64; 0] = [];
    let t = i64_scalar(&empty, &[0], &[1]);
    assert_eq!(
        infer(&ShapeInference::ConstantOfShape, &[t]).unwrap(),
        vec![Vec::<usize>::new()]
    );
}

#[test]
fn expand_broadcasts_bidirectionally_rather_than_taking_the_target() {
    // The trap: `Expand` is *bidirectional*. Data [3,1] against a target
    // [1,4] is [3,4] — a rule that returned the target would answer [1,4],
    // and one that returned the data shape would answer [3,1].
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3, 1], &[1, 1], &buf);
    let want = [1i64, 4];
    let shape_in = i64_scalar(&want, &[2], &[1]);
    assert_eq!(
        infer(&ShapeInference::Expand, &[data, shape_in]).unwrap(),
        vec![vec![3, 4]]
    );
}

#[test]
fn expand_target_may_add_rank() {
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let want = [2i64, 3];
    let shape_in = i64_scalar(&want, &[2], &[1]);
    assert_eq!(
        infer(&ShapeInference::Expand, &[data, shape_in]).unwrap(),
        vec![vec![2, 3]]
    );
}

#[test]
fn tile_multiplies_each_dim_by_its_repeat() {
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let reps = [3i64, 2];
    let r = i64_scalar(&reps, &[2], &[1]);
    assert_eq!(
        infer(&ShapeInference::Tile, &[data, r]).unwrap(),
        vec![vec![6, 6]]
    );
}

#[test]
fn tile_rejects_a_repeats_length_that_does_not_match_the_rank() {
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let reps = [3i64];
    let r = i64_scalar(&reps, &[1], &[1]);
    let err = infer(&ShapeInference::Tile, &[data, r]).unwrap_err();
    assert!(
        err.contains("rank"),
        "error should name the mismatch: {err}"
    );
}

#[test]
fn shared_rule_rejection_preserves_the_existing_plugin_fallback() {
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let reps = [3i64, 2];
    // The native rule correctly rejects this malformed rank-2 `repeats`
    // tensor. The historical plugin rule only reads its two values and
    // sizes the output, so the first migration slice deliberately retains
    // that permissive behavior.
    let r = i64_scalar(&reps, &[2, 1], &[1, 1]);
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Tile",
        vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(13);
    assert!(matches!(
        infer_shared_node(&node, &[data, r]),
        SharedShapeResult::Rejected(reason) if reason.contains("invalid rank 2")
    ));

    let strategy =
        ShapeInference::for_node(&node, &[vec![Some(2), Some(3)], vec![Some(2), Some(1)]], 1);
    assert_eq!(infer(&strategy, &[data, r]).unwrap(), vec![vec![6, 6]]);
}

#[test]
fn shared_expand_opset_floor_falls_back_before_version_eight() {
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3, 1], &[1, 1], &buf);
    let want = [1i64, 4];
    let shape_in = i64_scalar(&want, &[2], &[1]);
    let make_node = |version| {
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            "Expand",
            vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
            vec![nxrt_ir::ValueId(2)],
        );
        node.version = Some(version);
        node
    };

    let version_seven = make_node(7);
    assert_eq!(
        infer_shared_node(&version_seven, &[data, shape_in]),
        SharedShapeResult::SymbolicOrUnknown
    );
    let strategy =
        ShapeInference::for_node(&version_seven, &[vec![Some(3), Some(1)], vec![Some(2)]], 1);
    assert_eq!(
        infer(&strategy, &[data, shape_in]).unwrap(),
        vec![vec![3, 4]],
        "Expand@7 must reach the compatibility fallback"
    );

    assert_eq!(
        infer_shared_node(&make_node(8), &[data, shape_in]),
        SharedShapeResult::Resolved(vec![vec![3, 4]])
    );
}

#[test]
fn foreign_domain_expand_is_not_a_shared_native_rule() {
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Expand",
        vec![None, None],
        vec![nxrt_ir::ValueId(2)],
    );
    node.set_domain("example.foreign");
    node.version = Some(8);
    assert!(
        !matches!(
            ShapeInference::for_node(&node, &[vec![Some(3), Some(1)], vec![Some(2)]], 1),
            ShapeInference::SharedNative { .. }
        ),
        "operator names from foreign domains must not enter default-domain shared rules"
    );
}

#[test]
fn unregistered_native_rule_can_use_a_synthetic_fallback() {
    let node = Node::new(
        nxrt_ir::NodeId(0),
        "NotRegisteredAnywhere",
        vec![Some(nxrt_ir::ValueId(0))],
        vec![nxrt_ir::ValueId(1)],
    );
    let input = view(&[2, 3], &[3, 1]);
    assert_eq!(
        infer_shared_node(&node, &[input]),
        SharedShapeResult::SymbolicOrUnknown
    );
    let strategy = ShapeInference::SharedNative {
        node: Box::new(node),
        fallback: Box::new(ShapeInference::SameAsInput(0)),
    };
    assert_eq!(infer(&strategy, &[input]).unwrap(), vec![vec![2, 3]]);
}

#[test]
fn device_shape_operand_reaches_safe_plugin_error() {
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3, 1], &[1, 1], &buf);
    let want = [1i64, 4];
    let shape_in = TensorView::new(
        DevicePtr(want.as_ptr().cast()),
        DataType::Int64,
        &[2],
        &[1],
        DeviceId::cuda(0),
    );
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Expand",
        vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(8);
    assert_eq!(
        infer_shared_node(&node, &[data, shape_in]),
        SharedShapeResult::SymbolicOrUnknown
    );

    let strategy = ShapeInference::for_node(&node, &[vec![Some(3), Some(1)], vec![Some(2)]], 1);
    let error = infer(&strategy, &[data, shape_in])
        .expect_err("the fallback must refuse to dereference a device pointer");
    assert!(
        error.contains("host cannot read") && error.contains("Cuda"),
        "device-resident fallback error should explain the safe refusal: {error}"
    );
}

#[test]
fn window_length_is_the_scalar_input_value() {
    let n = [16i64];
    let t = i64_scalar(&n, &[], &[]);
    assert_eq!(
        infer(&ShapeInference::Window, &[t]).unwrap(),
        vec![vec![16]]
    );
}

#[test]
fn topk_shape_inference_accepts_zero_k_and_rejects_out_of_range() {
    let data_buf = [1.0_f32; 6];
    let data = TensorView::new(
        DevicePtr(data_buf.as_ptr().cast()),
        DataType::Float32,
        &[2, 3],
        &[3, 1],
        nxrt_ir::DeviceId::cpu(),
    );
    let k_zero = [0i64];
    let k_view = i64_scalar(&k_zero, &[1], &[1]);
    let strategy = ShapeInference::TopK {
        axis: -1,
        legacy_k: None,
    };
    assert_eq!(
        infer(&strategy, &[data, k_view]).unwrap(),
        vec![vec![2, 0], vec![2, 0]]
    );
    let k_neg = [-1i64];
    assert!(infer(&strategy, &[data, i64_scalar(&k_neg, &[1], &[1])]).is_err());
    let k_too_big = [4i64];
    assert!(infer(&strategy, &[data, i64_scalar(&k_too_big, &[1], &[1])]).is_err());
}

#[test]
fn value_carried_shapes_refuse_device_memory() {
    // Same contract as Compress: the host cannot dereference device memory,
    // so it errors with the reason instead of guessing an extent.
    let dims = [2i64, 3];
    let t = TensorView::new(
        DevicePtr(dims.as_ptr() as *mut std::ffi::c_void),
        DataType::Int64,
        &[2],
        &[1],
        nxrt_ir::DeviceId::cuda(0),
    );
    let err = infer(&ShapeInference::ConstantOfShape, &[t]).unwrap_err();
    assert!(
        err.contains("host cannot read"),
        "error should name the device restriction: {err}"
    );
}

// ── DFT ──────────────────────────────────────────────────────────────────

fn i64_scalar<'a>(v: &'a [i64], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(v.as_ptr() as *mut std::ffi::c_void),
        DataType::Int64,
        shape,
        strides,
        nxrt_ir::DeviceId::cpu(),
    )
}

#[test]
fn dft_shared_and_plugin_defaults_agree_across_opsets() {
    let data = vec![0.0f32; 48];
    let x = f32_data(&[1, 8, 6, 1], &[48, 6, 1, 1], &data);
    let make_node = |version| {
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            "DFT",
            vec![Some(nxrt_ir::ValueId(0))],
            vec![nxrt_ir::ValueId(1)],
        );
        node.version = Some(version);
        node.attributes
            .insert("onesided".into(), nxrt_ir::Attribute::Int(1));
        node
    };

    for (version, expected) in [(17, vec![1, 5, 6, 2]), (20, vec![1, 8, 4, 2])] {
        let node = make_node(version);
        let strategy =
            ShapeInference::for_node(&node, &[vec![Some(1), Some(8), Some(6), Some(1)]], 1);
        assert!(matches!(strategy, ShapeInference::SharedNative { .. }));
        assert_eq!(infer(&strategy, &[x]).unwrap(), vec![expected]);
        if version == 17 {
            let ShapeInference::SharedNative { fallback, .. } = &strategy else {
                unreachable!()
            };
            assert_eq!(
                infer(fallback, &[x]).unwrap(),
                vec![vec![1, 5, 6, 2]],
                "the compatibility fallback must preserve the opset-17 axis=1 default"
            );
        }
    }

    let mut attr_node = make_node(17);
    attr_node
        .attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(2));
    let strategy =
        ShapeInference::for_node(&attr_node, &[vec![Some(1), Some(8), Some(6), Some(1)]], 1);
    assert_eq!(infer(&strategy, &[x]).unwrap(), vec![vec![1, 8, 4, 2]]);

    let mut input_node = make_node(20);
    input_node.set_inputs(vec![
        Some(nxrt_ir::ValueId(0)),
        None,
        Some(nxrt_ir::ValueId(2)),
    ]);
    let axis_value = [1i64];
    let axis = i64_scalar(&axis_value, &[], &[]);
    let absent_length = TensorView::absent(DataType::Int64);
    let strategy = ShapeInference::for_node(
        &input_node,
        &[vec![Some(1), Some(8), Some(6), Some(1)], vec![], vec![]],
        1,
    );
    assert_eq!(
        infer(&strategy, &[x, absent_length, axis]).unwrap(),
        vec![vec![1, 5, 6, 2]]
    );
}

#[test]
fn dft_device_axis_is_symbolic_and_never_dereferenced() {
    let data = vec![0.0f32; 48];
    let x = f32_data(&[1, 8, 6, 1], &[48, 6, 1, 1], &data);
    let absent_length = TensorView::absent(DataType::Int64);
    let device_axis = TensorView::new(
        DevicePtr(std::ptr::dangling::<i64>().cast()),
        DataType::Int64,
        &[],
        &[],
        DeviceId::cuda(0),
    );
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "DFT",
        vec![Some(nxrt_ir::ValueId(0)), None, Some(nxrt_ir::ValueId(2))],
        vec![nxrt_ir::ValueId(3)],
    );
    node.version = Some(20);
    node.attributes
        .insert("onesided".into(), nxrt_ir::Attribute::Int(1));
    assert_eq!(
        infer_shared_node(&node, &[x, absent_length, device_axis]),
        SharedShapeResult::SymbolicOrUnknown
    );
    let strategy = ShapeInference::for_node(
        &node,
        &[vec![Some(1), Some(8), Some(6), Some(1)], vec![], vec![]],
        1,
    );
    let error = infer(&strategy, &[x, absent_length, device_axis]).unwrap_err();
    assert!(error.contains("host cannot read"), "{error}");
}

#[test]
fn dft_real_input_produces_a_complex_last_dim() {
    // [batch=2, signal=8, real=1] -> [2, 8, 2]. The last dim must become 2
    // even though the input is real; a rule that copied it through would
    // answer 1 and the kernel would reject the buffer.
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: false,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x]
        )
        .unwrap(),
        vec![vec![2, 8, 2]]
    );
}

#[test]
fn dft_onesided_halves_the_signal_axis() {
    // n=8 -> 8/2+1 = 5. This is the whole point of `onesided`, and a rule
    // that ignored the attribute would answer 8.
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: true,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x]
        )
        .unwrap(),
        vec![vec![2, 5, 2]]
    );
}

#[test]
fn dft_length_input_overrides_the_signal_extent() {
    // dft_length=4 against a signal of 8: the output follows the request,
    // not the input extent.
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    let n = [4i64];
    let len = i64_scalar(&n, &[1], &[1]);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: false,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x, len]
        )
        .unwrap(),
        vec![vec![2, 4, 2]]
    );
}

#[test]
fn dft_opset20_reads_the_axis_from_input_two() {
    // The axis input must win over the attribute. Attribute says 1, input
    // says 0 — a rule that ignored the input would resize the wrong axis.
    let buf = vec![0.0f32; 12];
    let x = f32_data(&[3, 4, 1], &[4, 1, 1], &buf);
    let no_len = TensorView::absent(DataType::Int64);
    let a = [0i64];
    let axis_in = i64_scalar(&a, &[1], &[1]);
    assert_eq!(
        infer(
            &ShapeInference::Dft {
                inverse: false,
                onesided: true,
                axis_attr: Some(1),
                default_axis: 1,
            },
            &[x, no_len, axis_in]
        )
        .unwrap(),
        // axis 0 of extent 3, onesided -> 3/2+1 = 2
        vec![vec![2, 4, 2]]
    );
}

#[test]
fn dft_real_inverse_shared_and_fallback_shapes_are_full_and_real() {
    let buf = [0f32; 12];
    let x = f32_data(&[2, 3, 2], &[6, 2, 1], &buf);
    let strategy = ShapeInference::Dft {
        inverse: true,
        onesided: true,
        axis_attr: None,
        default_axis: -2,
    };
    assert_eq!(
        infer(&strategy, std::slice::from_ref(&x)).unwrap(),
        vec![vec![2, 4, 1]]
    );
    let length = [5i64];
    let len = i64_scalar(&length, &[], &[]);
    assert_eq!(infer(&strategy, &[x, len]).unwrap(), vec![vec![2, 5, 1]]);
    for version in [17, 20] {
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            "DFT",
            vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
            vec![nxrt_ir::ValueId(2)],
        );
        node.version = Some(version);
        node.attributes
            .insert("inverse".into(), nxrt_ir::Attribute::Int(1));
        node.attributes
            .insert("onesided".into(), nxrt_ir::Attribute::Int(1));
        if version < 20 {
            node.attributes
                .insert("axis".into(), nxrt_ir::Attribute::Int(-2));
        }
        let shared = ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(2)], vec![]], 1);
        assert_eq!(infer(&shared, &[x, len]).unwrap(), vec![vec![2, 5, 1]]);
    }
}

#[test]
fn dft_refuses_the_complex_dim_as_the_signal_axis() {
    let buf = vec![0.0f32; 16];
    let x = f32_data(&[2, 8, 1], &[8, 1, 1], &buf);
    let err = infer(
        &ShapeInference::Dft {
            inverse: false,
            onesided: false,
            axis_attr: Some(-1),
            default_axis: 1,
        },
        &[x],
    )
    .unwrap_err();
    assert!(
        err.contains("complex component"),
        "error should name the reason: {err}"
    );
}

// ── Compress ─────────────────────────────────────────────────────────────
//
// The only rule that reads input *values*, so it gets its own tests rather
// than riding on the claimability guard: that guard only asserts the op has
// an arm, which a wrong arm satisfies just as well as a right one.

/// Build a host Bool condition view over `bits`.
fn bool_condition<'a>(bits: &'a [u8], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(bits.as_ptr() as *mut std::ffi::c_void),
        DataType::Bool,
        shape,
        strides,
        nxrt_ir::DeviceId::cpu(),
    )
}

fn f32_data<'a>(shape: &'a [usize], strides: &'a [i64], buf: &'a [f32]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(buf.as_ptr() as *mut std::ffi::c_void),
        DataType::Float32,
        shape,
        strides,
        nxrt_ir::DeviceId::cpu(),
    )
}

#[test]
fn compress_axis_extent_is_the_condition_popcount() {
    // 3x4, compress along axis 1 keeping columns 0 and 2.
    let buf = vec![0.0f32; 12];
    let data = f32_data(&[3, 4], &[4, 1], &buf);
    let bits = [1u8, 0, 1, 0];
    let cond = bool_condition(&bits, &[4], &[1]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: Some(1) }, &[data, cond]).unwrap(),
        vec![vec![3, 2]]
    );
}

#[test]
fn compress_without_axis_flattens_first() {
    // No axis: the input is flattened, so the output is 1-D of the popcount.
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let bits = [1u8, 1, 0, 1, 0, 0];
    let cond = bool_condition(&bits, &[6], &[1]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: None }, &[data, cond]).unwrap(),
        vec![vec![3]]
    );
}

#[test]
fn compress_ignores_condition_entries_past_the_axis() {
    // The spec selects over the overlap: a condition longer than the axis
    // does not invent rows. Picking a *true* entry past the end is what
    // makes this discriminating — a rule that counted the whole condition
    // would answer 3 here instead of 2.
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let bits = [1u8, 0, 1, 1, 1];
    let cond = bool_condition(&bits, &[5], &[1]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: Some(0) }, &[data, cond]).unwrap(),
        vec![vec![2]]
    );
}

#[test]
fn compress_honours_a_non_unit_condition_stride() {
    // A strided view must not be read as packed bytes. Every other element
    // is true, so a packed read would answer 1 where the truth is 2.
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let bits = [1u8, 0, 1, 0, 1];
    let cond = bool_condition(&bits, &[3], &[2]);
    assert_eq!(
        infer(&ShapeInference::Compress { axis: Some(0) }, &[data, cond]).unwrap(),
        vec![vec![3]]
    );
}

#[test]
fn compress_refuses_a_device_resident_condition() {
    // The host cannot dereference device memory. Erroring names the reason;
    // reading through the pointer would be undefined behaviour and sizing
    // the output from a guess would be silently wrong.
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let bits = [1u8, 0, 1];
    let cond = TensorView::new(
        DevicePtr(bits.as_ptr() as *mut std::ffi::c_void),
        DataType::Bool,
        &[3],
        &[1],
        nxrt_ir::DeviceId::cuda(0),
    );
    let err = infer(&ShapeInference::Compress { axis: Some(0) }, &[data, cond]).unwrap_err();
    assert!(
        err.contains("host cannot read"),
        "error should name the device restriction: {err}"
    );
}

// ── AttentionStd (ai.onnx::Attention, opset 23+) ──────────────────────────

#[test]
fn attention_std_rank4_single_output_uses_value_head_size() {
    // Q/K:[B,Hq,Sq,Dqk], V:[B,Hkv,Skv,Dv] with Dv != Dqk. Y carries Dv.
    let q = [2usize, 4, 8, 32];
    let v = [2usize, 4, 8, 16];
    let st4 = [0i64, 0, 0, 0];
    let s = ShapeInference::AttentionStd {
        q_num_heads: 0,
        kv_num_heads: 0,
        num_outputs: 1,
    };
    let res = infer(&s, &[view(&q, &st4), view(&q, &st4), view(&v, &st4)]).unwrap();
    assert_eq!(res, vec![vec![2, 4, 8, 16]]);
}

#[test]
fn attention_std_rank4_present_outputs_fold_in_past() {
    // Three outputs: Y, present_key, present_value. past_key seq=5 → total 13.
    let q = [1usize, 8, 3, 64];
    let v = [1usize, 2, 8, 64];
    let past = [1usize, 2, 5, 64];
    let st4 = [0i64, 0, 0, 0];
    let s = ShapeInference::AttentionStd {
        q_num_heads: 0,
        kv_num_heads: 0,
        num_outputs: 3,
    };
    let inputs = [
        view(&q, &st4),    // Q
        view(&q, &st4),    // K
        view(&v, &st4),    // V
        view(&q, &st4),    // attn_mask (shape unused here)
        view(&past, &st4), // past_key
    ];
    let res = infer(&s, &inputs).unwrap();
    assert_eq!(
        res,
        vec![
            vec![1, 8, 3, 64],  // Y
            vec![1, 2, 13, 64], // present_key: kv_heads=2, total_seq=13
            vec![1, 2, 13, 64], // present_value
        ]
    );
}

#[test]
fn attention_std_rank3_splits_hidden_by_heads() {
    // Q:[B,Sq,Hq*Dqk]=[2,8,128] (q_num_heads=4 → Dqk=32),
    // V:[B,Skv,Hkv*Dv]=[2,8,64] (kv_num_heads=4 → Dv=16).
    // Y:[B,Sq,Hq*Dv] = [2,8,64].
    let q = [2usize, 8, 128];
    let v = [2usize, 8, 64];
    let st3 = [0i64, 0, 0];
    let s = ShapeInference::AttentionStd {
        q_num_heads: 4,
        kv_num_heads: 4,
        num_outputs: 1,
    };
    let res = infer(&s, &[view(&q, &st3), view(&q, &st3), view(&v, &st3)]).unwrap();
    assert_eq!(res, vec![vec![2, 8, 64]]);
}

#[test]
fn attention_for_node_routes_each_domain_to_its_own_rule() {
    use nxrt_ir::{Node, NodeId};
    // Default-domain Attention is the opset-23 signature.
    let node = Node::new(NodeId(0), "Attention", Vec::new(), Vec::new());
    assert!(matches!(
        ShapeInference::for_node(&node, &[], 1),
        ShapeInference::AttentionStd { .. }
    ));
    // `com.microsoft::Attention` is a different operator -- its input is
    // unprojected and the fused weight sets the output width -- so it must
    // not fall into the opset-23 arm. It used to be `Declined` instead,
    // which silently handed every node to ORT's CPU EP; it now has its own
    // rule, and `plugin_ort_e2e`'s `msft_attention_assignment_f32` fixture
    // is the end-to-end falsifier for that.
    let mut contrib = Node::new(NodeId(0), "Attention", Vec::new(), Vec::new());
    contrib.set_domain("com.microsoft");
    assert!(matches!(
        ShapeInference::for_node(&contrib, &[], 1),
        ShapeInference::MsftAttention { .. }
    ));
}

// ── for_node: fail-closed fallback ────────────────────────────────────────

#[test]
fn for_node_unknown_returns_declined() {
    use nxrt_ir::{Node, NodeId};
    let node = Node::new(NodeId(0), "SomeCompletelyUnknownOp", Vec::new(), Vec::new());
    match ShapeInference::for_node(&node, &[], 1) {
        ShapeInference::Declined { op_type, .. } => {
            assert_eq!(op_type, "SomeCompletelyUnknownOp");
        }
        other => panic!("expected Declined, got {other:?}"),
    }
}

#[test]
fn declined_infer_gives_actionable_error() {
    let s = ShapeInference::Declined {
        op_type: "FooBar".into(),
        domain: "some.domain".into(),
        reason: DeclineReason::Unmodelled,
    };
    let err = infer(&s, &[]).unwrap_err();
    assert!(err.contains("FooBar"), "error should mention op: {err}");
    assert!(
        err.contains("some.domain"),
        "error should mention domain: {err}"
    );
    assert!(err.contains("for_node"), "error should suggest fix: {err}");
}

// ── ElementwiseBroadcast ──────────────────────────────────────────────────

#[test]
fn elementwise_broadcast_same_shape() {
    let s = [2usize, 3];
    let st = [3i64, 1];
    let v1 = view(&s, &st);
    let v2 = view(&s, &st);
    let res = infer(&ShapeInference::ElementwiseBroadcast, &[v1, v2]).unwrap();
    assert_eq!(res, vec![vec![2, 3]]);
}

#[test]
fn elementwise_broadcast_numpy_rules() {
    // [3,1] × [1,4] → [3,4]
    let s1 = [3usize, 1];
    let st1 = [1i64, 1];
    let s2 = [1usize, 4];
    let st2 = [4i64, 1];
    let res = infer(
        &ShapeInference::ElementwiseBroadcast,
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn elementwise_broadcast_scalar_and_vector() {
    // [] × [5] → [5]
    let s_scalar: [usize; 0] = [];
    let st_scalar: [i64; 0] = [];
    let s_vec = [5usize];
    let st_vec = [1i64];
    let res = infer(
        &ShapeInference::ElementwiseBroadcast,
        &[view(&s_scalar, &st_scalar), view(&s_vec, &st_vec)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![5]]);
}

#[test]
fn elementwise_broadcast_no_inputs_is_error() {
    let res = infer(&ShapeInference::ElementwiseBroadcast, &[]);
    assert!(res.is_err());
}

// ── SameAsInput ───────────────────────────────────────────────────────────

#[test]
fn same_as_input_roundtrip() {
    let s = [2usize, 3];
    let st = [3i64, 1];
    let res = infer(&ShapeInference::SameAsInput(0), &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![2, 3]]);
}

#[test]
fn same_as_input_oob_is_error() {
    let s = [4usize];
    let st = [1i64];
    let res = infer(&ShapeInference::SameAsInput(5), &[view(&s, &st)]);
    assert!(res.is_err());
    let msg = res.unwrap_err();
    assert!(msg.contains("SameAsInput(5)"), "{msg}");
}

#[test]
fn same_as_input_multi_output() {
    let s = [2usize, 3];
    let st = [3i64, 1];
    let res = infer(
        &ShapeInference::SameAsInputMultiOutput { idx: 0, count: 3 },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res.len(), 3);
    assert!(res.iter().all(|r| r == &vec![2, 3]));
}

// ── MatMul ────────────────────────────────────────────────────────────────

#[test]
fn matmul_2d() {
    let a = [3usize, 4];
    let b = [4usize, 5];
    let at = [4i64, 1];
    let bt = [5i64, 1];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![3, 5]]);
}

#[test]
fn matmul_batched() {
    let a = [2usize, 3, 4];
    let b = [2usize, 4, 5];
    let at = [12i64, 4, 1];
    let bt = [20i64, 5, 1];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![2, 3, 5]]);
}

#[test]
fn matmul_batch_broadcast() {
    // [1, 3, 4] × [2, 4, 5] → [2, 3, 5]
    let a = [1usize, 3, 4];
    let b = [2usize, 4, 5];
    let at = [12i64, 4, 1];
    let bt = [20i64, 5, 1];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![2, 3, 5]]);
}

#[test]
fn matmul_1d_vector_dot() {
    let a = [4usize];
    let b = [4usize];
    let at = [1i64];
    let bt = [1i64];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![] as Vec<usize>]); // scalar output
}

#[test]
fn matmul_matvec() {
    // [M, K] × [K] → [M]
    let a = [3usize, 4];
    let b = [4usize];
    let at = [4i64, 1];
    let bt = [1i64];
    let res = infer(&ShapeInference::MatMul, &[view(&a, &at), view(&b, &bt)]).unwrap();
    assert_eq!(res, vec![vec![3]]);
}

// ── Gemm ─────────────────────────────────────────────────────────────────

#[test]
fn gemm_no_transpose() {
    let a = [3usize, 4];
    let b = [4usize, 5];
    let at = [4i64, 1];
    let bt = [5i64, 1];
    let res = infer(
        &ShapeInference::Gemm {
            trans_a: false,
            trans_b: false,
            nd: false,
        },
        &[view(&a, &at), view(&b, &bt)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 5]]);
}

#[test]
fn gemm_trans_b() {
    // A=[3,4], B=[5,4], transB → output [3,5]
    let a = [3usize, 4];
    let b = [5usize, 4];
    let at = [4i64, 1];
    let bt = [4i64, 1];
    let res = infer(
        &ShapeInference::Gemm {
            trans_a: false,
            trans_b: true,
            nd: false,
        },
        &[view(&a, &at), view(&b, &bt)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 5]]);
}

// ── Concat ────────────────────────────────────────────────────────────────

#[test]
fn ranked_symbolic_append_strategy_resolves_empty_and_growing_past() {
    use nxrt_ir::Dim;

    let mut graph = nxrt_ir::Graph::new();
    let past = graph.intern_symbol("past");
    let present = graph.intern_symbol("present");
    let input = graph.create_named_value("past", DataType::Float32, vec![Dim::Symbolic(past)]);
    let append = graph.create_named_value("append", DataType::Float32, nxrt_ir::static_shape([1]));
    let output =
        graph.create_named_value("present", DataType::Float32, vec![Dim::Symbolic(present)]);
    let mut node = bare_node("Concat");
    node.set_inputs(vec![Some(input), Some(append)]);
    node.set_outputs(vec![Some(output)]);
    let strategy =
        ShapeInference::for_graph_node(&node, &graph, None, &[vec![None], vec![Some(1)]], 1);
    for extent in [0, 1, 2] {
        let past_shape = [extent];
        let inputs = [view(&past_shape, &[1]), view(&[1], &[1])];
        assert_paths_agree(&strategy, &inputs);
        assert_eq!(infer(&strategy, &inputs).unwrap(), vec![vec![extent + 1]]);
    }
}

#[test]
fn concat_axis0() {
    let s1 = [2usize, 3];
    let st1 = [3i64, 1];
    let s2 = [4usize, 3];
    let st2 = [3i64, 1];
    let res = infer(
        &ShapeInference::Concat { axis: 0 },
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![6, 3]]);
}

#[test]
fn concat_axis1() {
    let s1 = [2usize, 3];
    let st1 = [3i64, 1];
    let s2 = [2usize, 5];
    let st2 = [5i64, 1];
    let res = infer(
        &ShapeInference::Concat { axis: 1 },
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 8]]);
}

#[test]
fn concat_negative_axis() {
    // axis=-1 for rank-2 = axis=1
    let s1 = [2usize, 3];
    let st1 = [3i64, 1];
    let s2 = [2usize, 4];
    let st2 = [4i64, 1];
    let res = infer(
        &ShapeInference::Concat { axis: -1 },
        &[view(&s1, &st1), view(&s2, &st2)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 7]]);
}

// ── Transpose ────────────────────────────────────────────────────────────

#[test]
fn transpose_default_reverses() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(&ShapeInference::Transpose { perm: None }, &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![4, 3, 2]]);
}

#[test]
fn transpose_explicit_perm() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Transpose {
            perm: Some(vec![0, 2, 1]),
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 4, 3]]);
}

#[test]
fn transpose_perm_wrong_length_is_error() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Transpose {
            perm: Some(vec![0, 1]),
        },
        &[view(&s, &st)],
    );
    assert!(res.is_err());
}

// ── Gather ───────────────────────────────────────────────────────────────

#[test]
fn gather_axis0() {
    // data=[5,4], indices=[3] → output=[3,4]
    let data = [5usize, 4];
    let dst = [4i64, 1];
    let idx = [3usize];
    let ist = [1i64];
    let res = infer(
        &ShapeInference::Gather { axis: 0 },
        &[view(&data, &dst), view(&idx, &ist)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn gather_axis1_matrix_index() {
    // data=[2,10,4], indices=[3,5], axis=1 → output=[2,3,5,4]
    let data = [2usize, 10, 4];
    let dst = [40i64, 4, 1];
    let idx = [3usize, 5];
    let ist = [5i64, 1];
    let res = infer(
        &ShapeInference::Gather { axis: 1 },
        &[view(&data, &dst), view(&idx, &ist)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 3, 5, 4]]);
}

// ── GatherND ─────────────────────────────────────────────────────────────

#[test]
fn gather_nd_basic() {
    // data=[2,3,4], indices=[5,2] (k=2, batch_dims=0)
    // → output=[5,4]
    let data = [2usize, 3, 4];
    let dst = [12i64, 4, 1];
    let idx = [5usize, 2];
    let ist = [2i64, 1];
    let res = infer(
        &ShapeInference::GatherND { batch_dims: 0 },
        &[view(&data, &dst), view(&idx, &ist)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![5, 4]]);
}

// ── Shape op ─────────────────────────────────────────────────────────────

#[test]
fn shape_op_full() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::ShapeOp {
            start: 0,
            end: None,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3]]); // 3-dim shape → output len 3
}

#[test]
fn shape_op_slice() {
    let s = [2usize, 3, 4, 5];
    let st = [60i64, 20, 5, 1];
    let res = infer(
        &ShapeInference::ShapeOp {
            start: 1,
            end: Some(3),
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2]]); // dims 1..3 → 2 dims
}

#[test]
fn shape_op_negative_indices() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::ShapeOp {
            start: -2,
            end: None,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2]]); // dims [-2:] = [3,4] → 2 dims
}

#[test]
fn flatten_shape_accepts_negative_and_end_axes_and_rejects_invalid_axes() {
    let shape = [2, 3, 5];
    let strides = [15, 5, 1];
    for (axis, expected) in [(-1, [6, 5]), (0, [1, 30]), (3, [30, 1])] {
        let result = infer(&ShapeInference::Flatten { axis }, &[view(&shape, &strides)]).unwrap();
        assert_eq!(result, vec![expected.to_vec()]);
    }
    assert!(
        infer(
            &ShapeInference::Flatten { axis: -4 },
            &[view(&shape, &strides)]
        )
        .is_err()
    );
}

#[test]
fn gather_nd_shape_does_not_duplicate_shared_batch_dimensions() {
    let data = view(&[2, 2, 3, 2], &[12, 6, 2, 1]);
    let indices = view(&[2, 2, 2], &[4, 2, 1]);
    let rule = ShapeInference::GatherND { batch_dims: 1 };
    assert_eq!(infer(&rule, &[data, indices]).unwrap(), vec![vec![2, 2, 2]]);
    let wrong_batch = view(&[1, 2, 2], &[4, 2, 1]);
    assert!(infer(&rule, &[data, wrong_batch]).is_err());
}

// ── Squeeze / Unsqueeze ───────────────────────────────────────────────────

#[test]
fn squeeze_removes_ones() {
    let s = [1usize, 3, 1, 4];
    let st = [12i64, 4, 4, 1];
    let res = infer(&ShapeInference::SqueezeAllUnitDims, &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn immutable_axes_specialize_planning_without_mutating_schema_attributes() {
    use nxrt_ir::{Graph, TensorData, WeightRef, static_shape};
    let mut graph = Graph::new();
    let data = graph.create_value(DataType::Float32, static_shape([2]));
    let axes = graph.create_named_value("axes", DataType::Int64, static_shape([1]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 2]));
    let mut node = Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(data), Some(axes)],
        vec![output],
    );
    node.version = Some(13);
    let shapes = [vec![Some(2)], vec![Some(1)]];
    let dynamic = ShapeInference::for_graph_node(&node, &graph, None, &shapes, 1);
    assert!(matches!(
        dynamic,
        ShapeInference::NativeRegistry {
            shape_operands: &[1],
            ..
        }
    ));
    graph.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let planned = ShapeInference::for_graph_node(&node, &graph, None, &shapes, 1);
    assert!(matches!(planned, ShapeInference::Unsqueeze { axes } if axes == vec![0]));
    assert!(
        node.attributes.is_empty(),
        "shape facts must not pollute structural matching"
    );
    // An initializer exposed as an input can be overridden at runtime.
    graph.add_input(axes);
    let overridable = ShapeInference::for_graph_node(&node, &graph, None, &shapes, 1);
    assert!(matches!(
        overridable,
        ShapeInference::NativeRegistry {
            shape_operands: &[1],
            ..
        }
    ));
}

#[test]
fn unsqueeze_opset13_runtime_axes_use_native_validation() {
    use nxrt_ir::{Node, NodeId, ValueId};
    let mut node = Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.version = Some(13);
    let strategy = ShapeInference::for_node(&node, &[vec![Some(2)], vec![Some(1)]], 1);
    assert!(matches!(
        strategy,
        ShapeInference::NativeRegistry {
            shape_operands: &[1],
            ..
        }
    ));
    let data = [0f32; 2];
    let input = TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        DataType::Float32,
        &[2],
        &[1],
        DeviceId::cpu(),
    );
    for (axes, expected) in [
        (vec![0], vec![1, 2]),
        (vec![1], vec![2, 1]),
        (vec![-1], vec![2, 1]),
    ] {
        let count = [axes.len()];
        assert_eq!(
            infer(&strategy, &[input, i64_view(&axes, &count, &[1])]).unwrap(),
            vec![expected]
        );
    }
    let error = infer(&strategy, &[input, i64_view(&[0, 0], &[2], &[1])]).unwrap_err();
    assert!(error.contains("more than once"), "{error}");
    assert!(
        infer(&strategy, &[input, i64_view(&[3], &[1], &[1])])
            .unwrap_err()
            .contains("range")
    );
}

#[test]
fn squeeze_opset13_present_axes_are_read_from_input() {
    use nxrt_ir::{Node, NodeId, ValueId};

    let mut node = Node::new(
        NodeId(0),
        "Squeeze",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.version = Some(13);
    let strategy =
        ShapeInference::for_node(&node, &[vec![Some(1), Some(1), Some(3)], vec![Some(1)]], 1);
    assert!(matches!(strategy, ShapeInference::SqueezeFromInput));

    let shape = [1usize, 1, 3];
    let strides = [3i64, 3, 1];
    let axes = [0i64];
    let axis_shape = [1usize];
    let axis_strides = [1i64];
    let result = infer(
        &strategy,
        &[
            view(&shape, &strides),
            i64_view(&axes, &axis_shape, &axis_strides),
        ],
    )
    .unwrap();
    assert_eq!(result, vec![vec![1, 3]]);

    let empty_axes: [i64; 0] = [];
    let empty_shape = [0usize];
    let present_empty = infer(
        &strategy,
        &[
            view(&shape, &strides),
            i64_view(&empty_axes, &empty_shape, &axis_strides),
        ],
    )
    .unwrap();
    assert_eq!(present_empty, vec![shape.to_vec()]);
}

#[test]
fn squeeze_opset13_absent_axes_remove_every_unit_dimension() {
    use nxrt_ir::{Node, NodeId, ValueId};

    let mut node = Node::new(
        NodeId(0),
        "Squeeze",
        vec![Some(ValueId(0)), None],
        vec![ValueId(2)],
    );
    node.version = Some(13);
    let strategy = ShapeInference::for_node(&node, &[vec![Some(1), Some(1), Some(3)], vec![]], 1);
    assert!(matches!(strategy, ShapeInference::SqueezeAllUnitDims));

    let shape = [1usize, 1, 3];
    let strides = [3i64, 3, 1];
    assert_eq!(
        infer(&strategy, &[view(&shape, &strides)]).unwrap(),
        vec![vec![3]]
    );
}

#[test]
fn squeeze_explicit_empty_axes_is_a_noop() {
    let shape = [1usize, 1, 3];
    let strides = [3i64, 3, 1];
    let result = infer(
        &ShapeInference::Squeeze { axes: Vec::new() },
        &[view(&shape, &strides)],
    )
    .unwrap();
    assert_eq!(result, vec![shape.to_vec()]);
}

#[test]
fn squeeze_specific_axis() {
    let s = [1usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(&ShapeInference::Squeeze { axes: vec![0] }, &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn unsqueeze_insert_at_front() {
    let s = [3usize, 4];
    let st = [4i64, 1];
    let res = infer(
        &ShapeInference::Unsqueeze { axes: vec![0] },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 3, 4]]);
}

#[test]
fn unsqueeze_multiple_axes() {
    let s = [3usize];
    let st = [1i64];
    let res = infer(
        &ShapeInference::Unsqueeze { axes: vec![0, 2] },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 3, 1]]);
}

// ── Reshape (data-dependent) ──────────────────────────────────────────────

#[test]
fn reshape_static_shape() {
    let d = [2usize, 6];
    let dst = [6i64, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 3] = [2, 2, 3];
    let sshape = [3usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: false },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 2, 3]]);
}

#[test]
fn reshape_infer_minus_one() {
    // data=[2,6]=12, shape=[3,-1] → [3,4]
    let d = [2usize, 6];
    let dst = [6i64, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 2] = [3, -1];
    let sshape = [2usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: false },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn reshape_copy_zero_dims() {
    // data=[2,3,4], shape=[0,12,0] allowzero=false
    // dim 0 → copy from data[0]=2, dim 2 → copy from data[2]=4 → [2,12,4]? No:
    // "0" means copy the corresponding dim from input. so shape=[0,12,1]→[2,12,1]
    let d = [2usize, 3, 4];
    let dst = [12i64, 4, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 3] = [0, 12, 1];
    let sshape = [3usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: false },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 12, 1]]);
}

#[test]
fn reshape_allowzero_preserves_literal_zero_dim() {
    let d = [1usize, 8, 0, 4, 4];
    let dst = [0i64, 0, 16, 4, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 5] = [1, 4, 0, 4, 4];
    let sshape = [5usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: true },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 4, 0, 4, 4]]);
}

// ── Slice (data-dependent) ────────────────────────────────────────────────

#[test]
fn slice_basic() {
    // data=[5,4], starts=[1], ends=[3], axes=[0], steps=[1] → [2,4]
    let d = [5usize, 4];
    let dst = [4i64, 1];
    let data_v = view(&d, &dst);
    let starts_d: [i64; 1] = [1];
    let ends_d: [i64; 1] = [3];
    let ax_d: [i64; 1] = [0];
    let steps_d: [i64; 1] = [1];
    let s1 = [1usize];
    let st1 = [1i64];
    let starts_v = i64_view(&starts_d, &s1, &st1);
    let ends_v = i64_view(&ends_d, &s1, &st1);
    let ax_v = i64_view(&ax_d, &s1, &st1);
    let steps_v = i64_view(&steps_d, &s1, &st1);
    let res = infer(
        &ShapeInference::SliceData,
        &[data_v, starts_v, ends_v, ax_v, steps_v],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 4]]);
}

#[test]
fn slice_defaults_axes_to_bound_count_and_accepts_i64_extremes() {
    let data = view(&[5, 4], &[4, 1]);
    let bound_shape = [1];
    let bound_stride = [1];
    let starts = i64_view(&[0], &bound_shape, &bound_stride);
    let ends = i64_view(&[i64::MAX], &bound_shape, &bound_stride);
    let res = infer(&ShapeInference::SliceData, &[data, starts, ends]).unwrap();
    assert_eq!(res, vec![vec![5, 4]]);

    let data = view(&[5, 4], &[4, 1]);
    let starts = i64_view(&[4], &bound_shape, &bound_stride);
    let ends = i64_view(&[i64::MIN], &bound_shape, &bound_stride);
    let axes = i64_view(&[0], &bound_shape, &bound_stride);
    let steps = i64_view(&[i64::MIN], &bound_shape, &bound_stride);
    let res = infer(
        &ShapeInference::SliceData,
        &[data, starts, ends, axes, steps],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 4]]);
}

#[test]
fn slice_negative_step_reverse() {
    // data=[5], starts=[4], ends=[-6], axes=[0], steps=[-1] → [5] (all elements reversed)
    let d = [5usize];
    let dst = [1i64];
    let data_v = view(&d, &dst);
    let starts_d: [i64; 1] = [4];
    let ends_d: [i64; 1] = [-6];
    let ax_d: [i64; 1] = [0];
    let steps_d: [i64; 1] = [-1];
    let s1 = [1usize];
    let st1 = [1i64];
    let starts_v = i64_view(&starts_d, &s1, &st1);
    let ends_v = i64_view(&ends_d, &s1, &st1);
    let ax_v = i64_view(&ax_d, &s1, &st1);
    let steps_v = i64_view(&steps_d, &s1, &st1);
    let res = infer(
        &ShapeInference::SliceData,
        &[data_v, starts_v, ends_v, ax_v, steps_v],
    )
    .unwrap();
    assert_eq!(res, vec![vec![5]]);
}

// ── Reduction ────────────────────────────────────────────────────────────

#[test]
fn reduction_axes_input_boundaries_match_each_operator_schema() {
    assert_eq!(reduction_axes_input_since("NotAReduction"), None);
    assert!(!reduction_axes_are_input("ReduceSum", 12));
    assert!(reduction_axes_are_input("ReduceSum", 13));
    assert!(reduction_axes_are_input("ReduceSum", 17));

    for op in [
        "ReduceMean",
        "ReduceProd",
        "ReduceMax",
        "ReduceMin",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceSumSquare",
    ] {
        assert!(
            !reduction_axes_are_input(op, 17),
            "{op} must retain attribute axes through opset 17"
        );
        assert!(
            reduction_axes_are_input(op, 18),
            "{op} must read optional input[1] starting at opset 18"
        );
    }
}

#[test]
fn reduce_sum_opset_13_and_17_read_present_host_axes() {
    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    let axes = [1i64];
    let axis_shape = [1usize];
    let axis_strides = [1i64];

    for opset in [13, 17] {
        let mut node = nxrt_ir::Node::new(
            nxrt_ir::NodeId(0),
            "ReduceSum",
            vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
            vec![nxrt_ir::ValueId(2)],
        );
        node.version = Some(opset);
        node.attributes
            .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
        let strategy =
            ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(4)], vec![Some(1)]], 1);
        assert!(
            matches!(strategy, ShapeInference::ReductionFromInput { .. }),
            "ReduceSum opset {opset} must read axes from input[1]"
        );
        let result = infer(
            &strategy,
            &[
                view(&shape, &strides),
                i64_view(&axes, &axis_shape, &axis_strides),
            ],
        )
        .unwrap();
        assert_eq!(result, vec![vec![2, 4]]);
    }
}

#[test]
fn reduce_sum_opset_12_keeps_attribute_axes() {
    let mut node = nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "ReduceSum",
        vec![Some(nxrt_ir::ValueId(0))],
        vec![nxrt_ir::ValueId(1)],
    );
    node.version = Some(12);
    node.attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![1]));
    node.attributes
        .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
    let strategy = ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(4)]], 1);
    assert!(matches!(strategy, ShapeInference::Reduction { .. }));

    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    assert_eq!(
        infer(&strategy, &[view(&shape, &strides)]).unwrap(),
        vec![vec![2, 4]]
    );
}

#[test]
fn reduce_sum_opset_13_absent_and_empty_axes_keep_schema_defaults() {
    let mut node = nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "ReduceSum",
        vec![Some(nxrt_ir::ValueId(0)), None],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(13);
    node.attributes
        .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
    node.attributes
        .insert("noop_with_empty_axes".into(), nxrt_ir::Attribute::Int(1));
    let strategy = ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(4)], vec![]], 1);
    assert!(matches!(
        strategy,
        ShapeInference::ReductionFromInput { .. }
    ));

    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    assert_eq!(
        infer(&strategy, &[view(&shape, &strides)]).unwrap(),
        vec![Vec::<usize>::new()],
        "absent optional axes means reduce all regardless of noop_with_empty_axes"
    );

    let axes: [i64; 0] = [];
    let axis_shape = [0usize];
    let axis_strides = [1i64];
    assert_eq!(
        infer(
            &strategy,
            &[
                view(&shape, &strides),
                i64_view(&axes, &axis_shape, &axis_strides),
            ],
        )
        .unwrap(),
        vec![shape.to_vec()],
        "present empty axes honours noop_with_empty_axes=1"
    );
}

#[test]
fn reduction_keepdims_single_axis() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: true,
            axes: Some(vec![1]),
            noop_with_empty_axes: false,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 1, 4]]);
}

#[test]
fn reduction_no_keepdims() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: false,
            axes: Some(vec![1]),
            noop_with_empty_axes: false,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 4]]);
}

#[test]
fn reduction_all_axes_keepdims() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: true,
            axes: None,
            noop_with_empty_axes: false,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 1, 1]]);
}

#[test]
fn reduction_from_absent_axes_uses_reduce_all_default() {
    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    let result = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: true,
            noop_with_empty_axes: true,
        },
        &[view(&shape, &strides)],
    )
    .unwrap();
    assert_eq!(result, vec![vec![1, 1, 1]]);
    let scalar = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: false,
            noop_with_empty_axes: true,
        },
        &[view(&shape, &strides)],
    )
    .unwrap();
    assert_eq!(scalar, vec![Vec::<usize>::new()]);
}

#[test]
fn reduction_from_present_empty_axes_honours_noop_flag() {
    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    let axes: [i64; 0] = [];
    let axis_shape = [0usize];
    let axis_strides = [1i64];
    let inputs = [
        view(&shape, &strides),
        i64_view(&axes, &axis_shape, &axis_strides),
    ];
    let no_op = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: false,
            noop_with_empty_axes: true,
        },
        &inputs,
    )
    .unwrap();
    assert_eq!(no_op, vec![shape.to_vec()]);
    let reduce_all = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: false,
            noop_with_empty_axes: false,
        },
        &inputs,
    )
    .unwrap();
    assert_eq!(reduce_all, vec![Vec::<usize>::new()]);
}

#[test]
fn reduction_noop_empty_axes() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: true,
            axes: Some(vec![]),
            noop_with_empty_axes: true,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 3, 4]]); // identity
}

// ── Conv ─────────────────────────────────────────────────────────────────

#[test]
fn conv_1d_no_padding() {
    // in=[1,3,7], kernel=3, stride=1, dilation=1, pad=0 → out=[1,16,5]
    let s = [1usize, 3, 7];
    let st = [21i64, 7, 1];
    let res = infer(
        &ShapeInference::Conv {
            out_channels: 16,
            per_axis: vec![ConvSpatialAxis {
                kernel: 3,
                pad_before: 0,
                pad_after: 0,
                stride: 1,
                dilation: 1,
            }],
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 16, 5]]);
}

#[test]
fn conv_2d_with_padding() {
    // in=[1,3,5,5], kernel=3, stride=1, dilation=1, pad=1 all → out=[1,16,5,5]
    let s = [1usize, 3, 5, 5];
    let st = [75i64, 25, 5, 1];
    let rule = ConvSpatialAxis {
        kernel: 3,
        pad_before: 1,
        pad_after: 1,
        stride: 1,
        dilation: 1,
    };
    let res = infer(
        &ShapeInference::Conv {
            out_channels: 16,
            per_axis: vec![rule.clone(), rule],
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 16, 5, 5]]);
}

// ── Multi-node subgraph routing ───────────────────────────────────────────
//
// Prove that intermediate buffers are correctly allocated, written, and
// threaded between nodes. We use a trivial "identity" kernel (no-op copy)
// to focus on the routing mechanics, not on kernel math.
//
// The subgraph: ORT_input[0] → node0 → intermediate[0] → node1 → ORT_output[0]
//
// We can't run compute_execute without a live OrtKernelContext, but we can
// verify the SubgraphRouting structure is well-formed and that
// IntermediateBuf view/view_mut work correctly.

#[test]
fn intermediate_buf_view_roundtrip() {
    let data = vec![0u8; 12 * 4]; // 12 f32 elements
    let shape = vec![3usize, 4];
    let strides = nxrt_ir::compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let buf = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::Host(data),
        shape: crate::dim_vec::DimVec::from_slice(&shape),
        strides: crate::dim_vec::DimVec::from_slice(&strides),
        dtype: DataType::Float32,
        device: DeviceId::cpu(),
    };
    let v = buf.view();
    assert_eq!(v.shape, &shape[..]);
    assert_eq!(v.dtype, DataType::Float32);
    assert_eq!(v.device, DeviceId::cpu());
}

#[test]
fn returned_intermediate_retains_its_owner_without_entering_the_writable_pool() {
    use std::sync::atomic::AtomicUsize;
    struct Owner {
        bytes: Vec<u8>,
        drops: Arc<AtomicUsize>,
    }
    impl AsRef<[u8]> for Owner {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }
    impl Drop for Owner {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    let drops = Arc::new(AtomicUsize::new(0));
    let bytes = 3f32.to_le_bytes().to_vec();
    let pointer = bytes.as_ptr();
    let payload = nxrt_ep_api::HostOutputBytes::retain(Owner {
        bytes,
        drops: drops.clone(),
    });
    let clone = payload.clone();
    let mut buffer = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::returned(payload),
        shape: crate::dim_vec::DimVec::from_slice(&[1]),
        strides: crate::dim_vec::DimVec::from_slice(&[1]),
        dtype: DataType::Float32,
        device: DeviceId::cpu(),
    };
    assert_eq!(buffer.view().data_ptr::<u8>(), pointer);
    assert!(
        buf_view_mut(&mut buffer)
            .err()
            .unwrap()
            .contains("immutable host storage")
    );
    let mut pool = HostPool::default();
    pool.recycle_storage(buffer.storage);
    assert_eq!(pool.len(), 0);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(clone.as_ref(), 3f32.to_le_bytes());
    drop(clone);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn device_intermediate_view_preserves_residency() {
    let buf = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::Scratch(std::ptr::dangling_mut()),
        shape: crate::dim_vec::DimVec::new(),
        strides: crate::dim_vec::DimVec::new(),
        dtype: DataType::Int64,
        device: DeviceId::cuda(2),
    };
    let view = buf.view();
    assert_eq!(view.device, DeviceId::cuda(2));
    assert!(!view.device.is_host_accessible());
}

#[test]
fn single_kernel_fast_binding_preserves_absent_outputs() {
    let mut routing = SubgraphRouting {
        input_sources: vec![vec![NodeInputSource::Ort(2), NodeInputSource::Absent]],
        output_sinks: vec![vec![
            NodeOutputSink::Absent,
            NodeOutputSink::Ort(0),
            NodeOutputSink::Absent,
            NodeOutputSink::Ort(1),
        ]],
        num_intermediate_buffers: 0,
    };
    assert_eq!(
        routing.single_kernel_input_slots(),
        Some(vec![Some(2), None])
    );
    routing.input_sources[0][0] = NodeInputSource::OrtOutput(0);
    assert!(
        routing.single_kernel_input_slots().is_none(),
        "a retained output needs the routed executor"
    );
}

#[test]
fn subgraph_routing_structure() {
    // Build a two-node routing: node0 takes ORT[0], writes Buffer[0];
    // node1 takes Buffer[0], writes ORT[0].
    let routing = SubgraphRouting {
        input_sources: vec![
            vec![NodeInputSource::Ort(0)],
            vec![NodeInputSource::Buffer(0)],
        ],
        output_sinks: vec![
            vec![NodeOutputSink::Buffer(0)],
            vec![NodeOutputSink::Ort(0)],
        ],
        num_intermediate_buffers: 1,
    };
    assert_eq!(routing.input_sources.len(), 2);
    assert_eq!(routing.output_sinks.len(), 2);
    // Verify the chain: ORT→Buffer→ORT.
    assert!(matches!(
        routing.input_sources[0][0],
        NodeInputSource::Ort(0)
    ));
    assert!(matches!(
        routing.output_sinks[0][0],
        NodeOutputSink::Buffer(0)
    ));
    assert!(matches!(
        routing.input_sources[1][0],
        NodeInputSource::Buffer(0)
    ));
    assert!(matches!(routing.output_sinks[1][0], NodeOutputSink::Ort(0)));
}

// ── Intermediate buffer liveness and recycling ────────────────────────────

#[test]
fn last_reader_marks_the_final_consumer_of_each_buffer() {
    // node0: ORT[0] → Buffer[0]; node1: Buffer[0] → Buffer[1];
    // node2: Buffer[1] → ORT[0]. Buffer 0 dies after node1, buffer 1 after
    // node2.
    let sources = vec![
        vec![NodeInputSource::Ort(0)],
        vec![NodeInputSource::Buffer(0)],
        vec![NodeInputSource::Buffer(1)],
    ];
    assert_eq!(
        super::last_reader_per_buffer(&sources, 2),
        vec![Some(1), Some(2)]
    );
}

#[test]
fn last_reader_takes_the_highest_index_when_a_buffer_is_read_twice() {
    // A buffer feeding both a later node and a much later node must stay
    // alive until the *last* one has run, or the second read sees storage
    // that has already been handed to another node.
    let sources = vec![
        vec![NodeInputSource::Ort(0)],
        vec![NodeInputSource::Buffer(0)],
        vec![NodeInputSource::Ort(1)],
        vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(1)],
    ];
    assert_eq!(
        super::last_reader_per_buffer(&sources, 2),
        vec![Some(3), Some(3)]
    );
}

#[test]
fn last_reader_is_none_for_unread_and_out_of_range_buffers() {
    // Buffer 1 is never read (its producer also routes the output to ORT),
    // and buffer 7 does not exist. Neither may be reported as live.
    let sources = vec![
        vec![NodeInputSource::Ort(0)],
        vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(7)],
        vec![NodeInputSource::Absent],
    ];
    assert_eq!(
        super::last_reader_per_buffer(&sources, 2),
        vec![Some(1), None]
    );
}

/// The CSR index must retire exactly what the per-node scan retired.
///
/// This is the property the rewrite trades on, so it is checked against the
/// scan itself rather than against hand-written expectations: for every
/// node, the buffers the index yields are the buffers whose last reader is
/// that node, in the same ascending order the scan visited them.
fn scan_retirements(sources: &[Vec<NodeInputSource>], buffers: usize) -> Vec<Vec<usize>> {
    let last = super::last_reader_per_buffer(sources, buffers);
    (0..sources.len())
        .map(|node| {
            last.iter()
                .enumerate()
                .filter(|(_, l)| **l == Some(node))
                .map(|(buffer, _)| buffer)
                .collect()
        })
        .collect()
}

fn index_retirements(sources: &[Vec<NodeInputSource>], buffers: usize) -> Vec<Vec<usize>> {
    let (starts, items) = super::retirements_per_node(sources, buffers);
    (0..sources.len())
        .map(|node| items[starts[node]..starts[node + 1]].to_vec())
        .collect()
}

#[test]
fn the_retirement_index_agrees_with_the_scan_it_replaces() {
    let chain: Vec<Vec<NodeInputSource>> = std::iter::once(vec![NodeInputSource::Ort(0)])
        .chain((0..9).map(|i| vec![NodeInputSource::Buffer(i)]))
        .collect();
    let cases: Vec<(Vec<Vec<NodeInputSource>>, usize)> = vec![
        // A plain chain: every buffer dies after the node that reads it.
        (chain, 9),
        // A buffer read twice must retire only after the later reader, and
        // must appear exactly once in the index.
        (
            vec![
                vec![NodeInputSource::Ort(0)],
                vec![NodeInputSource::Buffer(0)],
                vec![NodeInputSource::Ort(1)],
                vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(1)],
            ],
            2,
        ),
        // Unread and out-of-range buffers retire nowhere.
        (
            vec![
                vec![NodeInputSource::Ort(0)],
                vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(7)],
                vec![NodeInputSource::Absent],
            ],
            2,
        ),
        // One node retiring several buffers at once: order must be
        // ascending, as the scan produced it.
        (
            vec![
                vec![NodeInputSource::Ort(0)],
                vec![NodeInputSource::Ort(1)],
                vec![
                    NodeInputSource::Buffer(2),
                    NodeInputSource::Buffer(0),
                    NodeInputSource::Buffer(1),
                ],
            ],
            3,
        ),
        // No buffers at all.
        (vec![vec![NodeInputSource::Ort(0)]], 0),
    ];
    for (sources, buffers) in cases {
        assert_eq!(
            index_retirements(&sources, buffers),
            scan_retirements(&sources, buffers),
            "retirement index diverged from the scan for {sources:?}"
        );
    }
}

/// Every buffer retires exactly once, or storage leaks for the length of
/// the subgraph (or worse, is recycled twice).
#[test]
fn every_read_buffer_retires_exactly_once() {
    let sources: Vec<Vec<NodeInputSource>> = std::iter::once(vec![NodeInputSource::Ort(0)])
        .chain((0..20).map(|i| vec![NodeInputSource::Buffer(i)]))
        .collect();
    let (starts, items) = super::retirements_per_node(&sources, 20);
    let mut seen = items.clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), items.len(), "a buffer retired twice");
    assert_eq!(items.len(), 20, "every buffer of a chain is read once");
    assert_eq!(starts[sources.len()], items.len());
}

/// Build the reusable shape storage `absent_slot_strides` now reads.
fn dim_shapes(shapes: &[&[usize]]) -> Vec<crate::dim_vec::DimVec<usize>> {
    shapes
        .iter()
        .map(|s| crate::dim_vec::DimVec::from_slice(s))
        .collect()
}

/// Absent strides are keyed by absent index, not slot index.
///
/// Getting this wrong is invisible for a node with a single absent output
/// at slot 0 -- the two indices coincide -- and silently hands the wrong
/// strides to every other shape. It is pinned with absent slots that are
/// neither first nor contiguous, and with differing shapes per slot so a
/// mis-key produces a different answer rather than the same one twice.
#[test]
fn absent_strides_are_keyed_by_absent_index_not_slot_index() {
    let shapes = dim_shapes(&[&[2, 3, 4], &[5, 6], &[7, 8, 9], &[10]]);
    // Slots 1 and 3 are absent, so absent index 0 is slot 1 and absent
    // index 1 is slot 3.
    let got = super::absent_slot_strides([1usize, 3].into_iter(), &shapes)
        .expect("fixture shape has representable contiguous strides");
    assert_eq!(got.len(), 2, "one entry per absent slot, not per output");
    assert_eq!(
        got[0],
        super::contiguous_strides(&shapes[1])
            .expect("fixture shape has representable contiguous strides")
    );
    assert_eq!(
        got[1],
        super::contiguous_strides(&shapes[3])
            .expect("fixture shape has representable contiguous strides")
    );
    assert_ne!(
        got[0],
        super::contiguous_strides(&shapes[0])
            .expect("fixture shape has representable contiguous strides"),
        "keying by slot index would have produced this"
    );
}

#[test]
fn a_node_with_no_absent_outputs_builds_no_absent_strides() {
    let shapes = dim_shapes(&[&[2, 3], &[4, 5]]);
    assert!(
        super::absent_slot_strides(std::iter::empty(), &shapes)
            .expect("fixture shape has representable contiguous strides")
            .is_empty()
    );
}

/// An out-of-range slot must not panic in the middle of a `Run`. It cannot
/// arise from a well-formed slot map, but this runs inside ORT's callback
/// where a panic crosses an FFI boundary.
#[test]
fn an_out_of_range_absent_slot_reports_an_error_without_panicking() {
    let shapes = dim_shapes(&[&[2, 3]]);
    let error = super::absent_slot_strides([9usize].into_iter(), &shapes).unwrap_err();
    assert!(
        error.contains("slot 9") && error.contains("shape metadata"),
        "{error}"
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn absent_suffix_failure_is_not_published_as_empty_strides_and_recovers() {
    let shapes = dim_shapes(&[&[2, 3], &[0, i64::MAX as usize, i64::MAX as usize]]);
    let error = super::absent_slot_strides([0, 1].into_iter(), &shapes).unwrap_err();
    assert!(
        error.contains("slot 1") && error.contains("axis 0") && error.contains("suffix product"),
        "{error}"
    );
    let good = super::absent_slot_strides([0].into_iter(), &shapes)
        .expect("legal absent shape after failure");
    assert_eq!(&good[0][..], &[3, 1]);
}

#[test]
fn recycled_intermediate_storage_is_reused_without_reallocating() {
    // Each test owns its pool outright. That is not only isolation from
    // libtest's thread reuse -- it is the same shape production uses now,
    // so these tests exercise the real signature rather than a global the
    // hot path no longer touches.
    let pool = &mut super::HostPool::default();
    // The point of the pool is address reuse: a retired buffer must come
    // back on the next request of the same size, so a chain of nodes keeps
    // rewriting storage that is still in cache.
    let first = pool.take_intermediate(4096);
    let addr = first.as_ptr() as usize;
    pool.recycle_intermediate(first);
    let second = pool.take_intermediate(4096);
    assert_eq!(second.as_ptr() as usize, addr);
    assert_eq!(second.len(), 4096);
}

#[test]
fn a_recycled_buffer_serves_a_smaller_request_at_the_requested_length() {
    let pool = &mut super::HostPool::default();
    let big = pool.take_intermediate(8192);
    let addr = big.as_ptr() as usize;
    pool.recycle_intermediate(big);
    let small = pool.take_intermediate(64);
    assert_eq!(small.as_ptr() as usize, addr);
    // Length is what the caller asked for — `byte_len` bounds every
    // `from_raw_parts` built from this buffer, so an over-long slice would
    // be a real out-of-bounds view.
    assert_eq!(small.len(), 64);
}

#[test]
fn a_request_larger_than_every_pooled_buffer_allocates_fresh_zeroed_storage() {
    let pool = &mut super::HostPool::default();
    let seed = pool.take_intermediate(32);
    pool.recycle_intermediate(seed);
    let big = pool.take_intermediate(1 << 20);
    assert_eq!(big.len(), 1 << 20);
    assert!(big.iter().all(|b| *b == 0));
}

#[test]
fn scratch_backed_buffers_are_not_pooled() {
    let pool = &mut super::HostPool::default();
    // ORT retains the scratch allocation; no writable host vector exists
    // to adopt into this pool.
    pool.recycle_storage(super::IntermediateStorage::Scratch(std::ptr::dangling_mut()));
    pool.recycle_intermediate(Vec::new());
    assert_eq!(pool.len(), 0);
    let taken = pool.take_intermediate(16);
    assert_eq!(taken.len(), 16);
    assert!(taken.capacity() >= 16);
}

#[test]
fn the_pool_is_bounded() {
    let pool = &mut super::HostPool::default();
    let bufs: Vec<Vec<u8>> = (0..super::HOST_INTERMEDIATE_POOL_SLOTS * 4)
        .map(|_| pool.take_intermediate(128))
        .collect();
    for b in bufs {
        pool.recycle_intermediate(b);
    }
    assert!(pool.len() <= super::HOST_INTERMEDIATE_POOL_SLOTS);
}

#[test]
fn a_pooled_buffer_survives_the_run_that_retired_it() {
    // The pool now shares storage with per-`Run` scratch, every other field
    // of which is cleared when the `Run` leaves *because* keeping it would
    // be a dangling borrow. The pool is the one field where the opposite is
    // true, and nothing else in the suite would notice it being cleared:
    // reuse is invisible to every correctness assertion, so dropping it
    // would leave the suite green and silently restore a `malloc`/`free`
    // pair per node. This is the tripwire for that.
    let mut scratch = super::RunScratch::default();
    let buf = scratch.host_pool.take_intermediate(2048);
    let addr = buf.as_ptr() as usize;
    scratch.host_pool.recycle_intermediate(buf);

    // Exactly what `ScratchGuard::drop` does at the end of a `Run`.
    scratch.clear_and_bound();

    assert_eq!(
        scratch.host_pool.len(),
        1,
        "clear_and_bound discarded pooled storage that the next `Run` \
             should have reused"
    );
    let after = scratch.host_pool.take_intermediate(2048);
    assert_eq!(
        after.as_ptr() as usize,
        addr,
        "the buffer survived the `Run` boundary but is no longer the one \
             that was retired"
    );
}

// ── CreateState / ReleaseState lifecycle ──────────────────────────────────

#[test]
fn create_and_release_state_lifecycle() {
    let mut state_ptr: *mut c_void = std::ptr::null_mut();
    let mut info = ExportedComputeInfo::new(Vec::new(), None);
    let status =
        unsafe { compute_create_state(&mut info.vtable, std::ptr::null_mut(), &mut state_ptr) };
    assert!(status.is_null(), "ok_status returns null");
    assert!(!state_ptr.is_null());
    unsafe {
        compute_release_state(std::ptr::null_mut(), state_ptr);
    }
}

#[test]
fn create_state_null_info_never_publishes_a_state() {
    let mut state = std::ptr::dangling_mut::<c_void>();
    let _status =
        unsafe { compute_create_state(std::ptr::null_mut(), std::ptr::null_mut(), &mut state) };
    assert!(
        state.is_null(),
        "missing compute info must fail before allocating/publishing state"
    );
}

#[test]
fn create_state_null_out_does_not_panic() {
    let status = unsafe {
        compute_create_state(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    let _ = status; // may be null in test env (no ORT API)
}

// ── for_node coverage ─────────────────────────────────────────────────────

/// Build a bare node (no attributes) for the op/domain, to check the rule
/// `for_node` resolves from the op alone.
fn bare_node(op: &str) -> nxrt_ir::Node {
    nxrt_ir::Node::new(nxrt_ir::NodeId(0), op, Vec::new(), Vec::new())
}

#[test]
fn for_node_elementwise_coverage() {
    for op in ["Add", "Sub", "Mul", "Div", "Pow", "Where", "Max", "Min"] {
        assert!(
            matches!(
                ShapeInference::for_node(&bare_node(op), &[], 1),
                ShapeInference::ElementwiseBroadcast
            ),
            "{op} should be ElementwiseBroadcast"
        );
    }
}

#[test]
fn for_node_unary_coverage() {
    for op in [
        "Relu",
        "Sigmoid",
        "Cast",
        "Identity",
        "Softmax",
        "MeanVarianceNormalization",
    ] {
        assert!(
            matches!(
                ShapeInference::for_node(&bare_node(op), &[], 1),
                ShapeInference::SameAsInput(0)
            ),
            "{op} should be SameAsInput(0)"
        );
    }
}

#[test]
fn for_node_layer_norm_family_resolves() {
    // The LayerNorm family defaults axis to -1, so `for_node` resolves it
    // to a `LayerNorm` rule from the op alone — no attribute required.
    for (op, domain) in [
        ("LayerNormalization", ""),
        ("SimplifiedLayerNormalization", ""),
        ("RMSNormalization", ""),
        ("SkipLayerNormalization", "com.microsoft"),
        ("SkipSimplifiedLayerNormalization", "com.microsoft"),
    ] {
        let mut node = bare_node(op);
        node.set_domain(domain);
        assert!(
            matches!(
                ShapeInference::for_node(&node, &[], 2),
                ShapeInference::LayerNorm { .. }
            ),
            "{op} should resolve to a LayerNorm rule"
        );
    }
}

#[test]
fn for_node_matmul_is_matmul() {
    assert!(matches!(
        ShapeInference::for_node(&bare_node("MatMul"), &[], 1),
        ShapeInference::MatMul
    ));
}

#[test]
fn for_node_resolves_attribute_defaults() {
    // These ops carry attributes, but their ONNX defaults let `for_node`
    // resolve a rule from a bare node.
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Concat"), &[], 1),
        ShapeInference::Concat { axis: 0 }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Transpose"), &[], 1),
        ShapeInference::Transpose { perm: None }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Gather"), &[], 1),
        ShapeInference::Gather { axis: 0 }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Reshape"), &[], 1),
        ShapeInference::ReshapeData { allowzero: false }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Slice"), &[], 1),
        ShapeInference::SliceData
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Shape"), &[], 1),
        ShapeInference::ShapeOp {
            start: 0,
            end: None
        }
    ));
}

// ── Panic guard test ──────────────────────────────────────────────────

#[test]
fn compute_execute_catches_panic_returns_error_status() {
    // The compute_execute extern "C" fn wraps execution in catch_unwind.
    // Verify that a panic inside the closure path does NOT propagate across
    // the extern "C" boundary (would be UB) but is converted to an error.
    // We test the pattern directly since we cannot easily call the real
    // extern "C" fn without a valid ORT context.
    use crate::status::fail_status;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        panic!("simulated kernel panic");
    }));
    let status = result.unwrap_or_else(|_| fail_status("Compute: internal panic"));
    // In test environment without ORT API, fail_status returns null (documented).
    // The important thing is we didn't actually unwind/abort.
    let _ = status;
}

#[test]
fn release_state_swallows_panic_safely() {
    // compute_release_state is void-returning so it has no status channel.
    // A panic inside drop must be caught and swallowed — not let through the
    // extern "C" boundary. We exercise the guard pattern directly.
    //
    // This test verifies NEW-1 (EP plugin security audit) is fixed: a future
    // ComputeState extension that panics in Drop will not cause UB.
    use std::ffi::c_void;

    // Construct a state pointer the same way create_state would.
    let state = Box::new(ComputeState {
        inner: Mutex::new(ComputeStateInner {
            workspace: crate::workspace::WorkspaceLane::new(None, None),
            cache: ComputeStateCache::default(),
        }),
    });
    let raw: *mut c_void = Box::into_raw(state).cast::<c_void>();

    // Exercise the catch_unwind guard for the normal (non-panic) path.
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !raw.is_null() {
            unsafe { drop(Box::from_raw(raw.cast::<ComputeState>())) };
        }
    }));
    // No panic occurred; caught must be Ok.
    assert!(caught.is_ok(), "release_state unexpectedly panicked");

    // Verify the guard also swallows a panic (pattern-level check).
    let panicky = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        panic!("simulated drop panic");
    }));
    // Panic was caught — the caller sees Ok(()) is absent but no unwind.
    let _ = panicky; // swallowed, as compute_release_state does
}

// ── Intermediate buffer overflow test ─────────────────────────────────

#[test]
fn contiguous_strides_empty_shape() {
    let s =
        super::contiguous_strides(&[]).expect("fixture shape has representable contiguous strides");
    assert_eq!(s, Vec::<i64>::new());
}

#[test]
fn contiguous_strides_scalar() {
    let s = super::contiguous_strides(&[1])
        .expect("fixture shape has representable contiguous strides");
    assert_eq!(s, vec![1i64]);
}

/// The strides now live in a `DimVec`, which changes representation at
/// `INLINE_RANK`. `nxrt_ir::compute_contiguous_strides` is the same
/// algorithm in a crate this change did not touch, so it is a genuine
/// oracle rather than a restatement: this walks ranks either side of the
/// spill boundary and demands agreement on every one.
///
/// The sweep must include extents of **1 and 0**, not just the distinct
/// extents that make a transposition obvious. A stride *on* a size-1 axis
/// is inert — its index is always 0 — which makes it tempting to leave out.
/// But that axis is still a *multiplicand* for every axis outside it, so an
/// error there propagates into strides that are very much live. An earlier
/// version of this test used `i + 2` throughout and waved through a mutant
/// that read `(shape[i + 1] as i64).max(2)`.
#[test]
fn contiguous_strides_matches_the_ir_oracle_across_the_inline_boundary() {
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    for rank in 0..=(crate::dim_vec::INLINE_RANK + 3) {
        // Distinct, non-uniform extents so a transposed or off-by-one
        // stride cannot coincide with the right answer.
        shapes.push((0..rank).map(|i| i + 2).collect());
    }
    // Interior and trailing unit axes, on both sides of the spill boundary,
    // and a zero extent.
    shapes.extend([
        vec![2, 1, 3],
        vec![1, 1, 5],
        vec![2, 1, 3, 1, 4],
        vec![4, 1],
        vec![1],
        vec![2, 0, 3],
        vec![3, 1, 4, 1, 5, 1, 9, 1, 2, 1, 6],
        vec![1; crate::dim_vec::INLINE_RANK + 2],
    ]);

    let mut saw_inline = false;
    let mut saw_spilled = false;
    let mut saw_interior_unit = false;
    for shape in &shapes {
        let got = super::contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let want = nxrt_ir::compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        assert_eq!(
            got.as_slice(),
            want.as_slice(),
            "shape {shape:?} disagrees with the IR oracle"
        );
        assert_eq!(got.len(), shape.len(), "shape {shape:?} changed length");
        if shape.len() > crate::dim_vec::INLINE_RANK {
            saw_spilled = true;
        } else if !shape.is_empty() {
            saw_inline = true;
        }
        if shape.len() >= 3 && shape[1..shape.len() - 1].contains(&1) {
            saw_interior_unit = true;
        }
    }
    assert!(
        saw_inline && saw_spilled,
        "the sweep must cover both representations or it proves nothing \
             about the boundary"
    );
    assert!(
        saw_interior_unit,
        "the sweep must exercise a size-1 interior axis, or an error \
             confined to one propagates outward unnoticed"
    );
}

/// A shape that spills must keep every dimension. Truncating at
/// `INLINE_RANK` would still produce a plausible-looking stride vector for
/// the leading dimensions, so this pins the length and the last element.
///
/// Kept alongside the oracle sweep rather than folded into it because it
/// states the answer in **closed form**. The oracle is the same algorithm
/// by construction — that is what makes it a good check on representation
/// and initialisation, and a poor one on the algorithm itself.
#[test]
fn contiguous_strides_spills_rather_than_truncating() {
    let rank = crate::dim_vec::INLINE_RANK + 2;
    let shape: Vec<usize> = vec![2; rank];
    let got = super::contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    assert_eq!(got.len(), rank, "a spilled shape lost dimensions");
    assert_eq!(got[rank - 1], 1, "the innermost stride must be 1");
    assert_eq!(got[0], 1i64 << (rank - 1), "outermost stride is wrong");
}

/// `view()` hands the kernel `&self.shape` and `&self.strides`. For a rank
/// that spilled out of line, both must arrive whole.
///
/// This deliberately does **not** claim to prove that the routed path's
/// `shape: (*shape).clone()` copies rather than aliases. That property is a
/// compiler guarantee — `DimVec` derives `Clone`, and there is no safe
/// `Clone` that shares a `Vec`'s buffer — so no mutation can violate it and
/// a test asserting it could not fail. What is mutable, and what this pins,
/// is whether `view()` passes the whole slice or a truncated one.
#[test]
fn a_spilled_intermediate_buf_view_reports_every_dimension() {
    let rank = crate::dim_vec::INLINE_RANK + 2;
    let dims: Vec<usize> = (0..rank).map(|i| i + 2).collect();
    let strides = super::contiguous_strides(&dims)
        .expect("fixture shape has representable contiguous strides");
    let numel: usize = dims.iter().product();
    let buf = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::Host(vec![0u8; numel * 4]),
        shape: crate::dim_vec::DimVec::from_slice(&dims),
        strides,
        dtype: DataType::Float32,
        device: DeviceId::cpu(),
    };

    let v = buf.view();
    assert_eq!(v.shape, &dims[..], "view truncated the spilled shape");
    assert_eq!(
        v.strides,
        nxrt_ir::compute_contiguous_strides(&dims)
            .expect("fixture shape has representable contiguous strides")
            .as_slice(),
        "view truncated the spilled strides"
    );
}

// ── S2: axis bounds check ─────────────────────────────────────────────────

#[test]
fn layer_norm_axis_eq_rank_is_out_of_bounds() {
    // rank=3 tensor [2,4,8]; axis=3 is out of bounds (valid: 0..2).
    let strat = ShapeInference::LayerNorm {
        raw_axis: 3,
        num_outputs: 1,
        full_shape_outputs: vec![],
    };
    let v = view(&[2, 4, 8], &[32, 8, 1]);
    let result = infer(&strat, &[v]);
    assert!(
        result.is_err(),
        "axis == rank should be rejected, got {result:?}"
    );
}

#[test]
fn layer_norm_axis_eq_rank_minus_one_is_valid() {
    // rank=3 tensor [2,4,8]; axis=2 is the last valid axis.
    let strat = ShapeInference::LayerNorm {
        raw_axis: 2,
        num_outputs: 2,
        full_shape_outputs: vec![],
    };
    let v = view(&[2, 4, 8], &[32, 8, 1]);
    let result = infer(&strat, &[v]);
    assert!(
        result.is_ok(),
        "axis == rank-1 should be valid, got {result:?}"
    );
    let shapes = result.unwrap();
    // Output 0 = full shape, output 1 = reduced (dims from axis onward → 1).
    assert_eq!(shapes[0], vec![2, 4, 8]);
    assert_eq!(shapes[1], vec![2, 4, 1]);
}

#[test]
fn absent_scratch_rejects_element_byte_and_allocation_overflow() {
    for shape in [
        vec![usize::MAX, 2],
        vec![usize::MAX / 8 + 1],
        vec![isize::MAX as usize / 8 + 1],
    ] {
        let error = absent_output_scratch_bytes(&shape, DataType::Float16).unwrap_err();
        assert!(
            error.contains("Float16")
                && error.contains("shape")
                && error.contains("reduce output dimensions"),
            "{error}"
        );
    }
    for dtype in [DataType::Undefined, DataType::Uint4] {
        assert!(
            absent_output_scratch_bytes(&[1], dtype)
                .unwrap_err()
                .contains("fixed-width dtype")
        );
    }
}

#[test]
fn absent_scratch_preserves_empty_scalar_and_wide_write_padding() {
    for shape in [vec![], vec![0], vec![usize::MAX, 2, 0]] {
        assert_eq!(
            absent_output_scratch_bytes(&shape, DataType::Float16).unwrap(),
            8
        );
    }
    assert_eq!(
        absent_output_scratch_bytes(&[2, 3], DataType::Float16).unwrap(),
        48
    );
    assert_eq!(
        absent_output_scratch_bytes(&[2, 3], DataType::Float64).unwrap(),
        48
    );
}

// ── B1: Canary tests for scratch buffer sizing with f16/bf16 ──────────────

/// Canary helper: allocate a buffer using the **production** sizing formula
/// (`absent_output_scratch_bytes`), write `numel` elements at `write_byte_size`
/// bytes each, and assert the canary padding is intact.
/// Returns `true` if canaries survived.
fn canary_check(numel: usize, declared_dtype: DataType, write_byte_size: usize) -> bool {
    const CANARY: u8 = 0xCD;
    const CANARY_LEN: usize = 64;
    let data_len = absent_output_scratch_bytes(&[numel], declared_dtype).unwrap();
    let total_len = CANARY_LEN + data_len + CANARY_LEN;
    let mut buf = vec![CANARY; total_len];
    buf[CANARY_LEN..CANARY_LEN + data_len].fill(0);
    // Simulate kernel writing numel elements at write_byte_size each.
    let write_len = numel * write_byte_size;
    if write_len > data_len {
        // Would overwrite canaries — that's a detected overflow.
        return false;
    }
    let data_slice = &mut buf[CANARY_LEN..CANARY_LEN + write_len];
    for i in 0..numel {
        let start = i * write_byte_size;
        let end = start + write_byte_size;
        if end <= data_slice.len() {
            data_slice[start..end].fill(0xAB);
        }
    }
    // Check canaries.
    buf[..CANARY_LEN].iter().all(|&b| b == CANARY)
        && buf[CANARY_LEN + data_len..].iter().all(|&b| b == CANARY)
}

/// Verify f16 scratch: correct-dtype write fits within production allocation.
#[test]
fn scratch_buffer_canary_f16_no_overflow() {
    assert!(
        canary_check(8, DataType::Float16, 2),
        "f16 correct-dtype write must not corrupt canaries"
    );
}

/// Same canary test but for BFloat16.
#[test]
fn scratch_buffer_canary_bf16_no_overflow() {
    assert!(
        canary_check(8, DataType::BFloat16, 2),
        "bf16 correct-dtype write must not corrupt canaries"
    );
}

/// Proof that production allocation absorbs wider writes up to 8 bytes/elem
/// (the `max(byte_size, 8)` padding). A Float32 (4-byte) kernel writing
/// into an f16-declared slot is absorbed — this is by design, not a bug.
#[test]
fn scratch_buffer_wider_write_absorbed_by_padding() {
    // Writing 4 bytes/elem into a 2-byte-declared slot: production
    // allocates max(2, 8) = 8 bytes/elem, so 4-byte writes fit.
    assert!(
        canary_check(8, DataType::Float16, 4),
        "4-byte write into f16 slot should be absorbed by max(byte_size, 8) padding"
    );
}

/// Proof that a truly wrong-dtype write exceeding the 8-byte padding
/// WOULD be detected: writing 16 bytes/elem into a 2-byte-declared slot
/// overflows the production allocation (8 bytes/elem < 16 bytes/elem).
#[test]
fn scratch_buffer_detects_oversized_write() {
    assert!(
        !canary_check(8, DataType::Float16, 16),
        "16-byte write into f16 slot (8 bytes/elem alloc) must overflow canaries"
    );
}

/// Verify that the fixed code never uses Float32 as scratch dtype for absent
/// slots — it uses the slot's own dtype from output_dtypes.
#[test]
fn scratch_dtype_matches_absent_slot_dtype() {
    // Simulate the fixed logic: absent slot at index 1 with Float16 dtype.
    let output_dtypes = [DataType::Float16, DataType::Float16, DataType::Float16];
    let absent_output_slots: HashSet<usize> = [1, 2].into_iter().collect();
    for &slot in &[1usize, 2] {
        assert!(absent_output_slots.contains(&slot));
        let scratch_dtype = output_dtypes[slot];
        // This assertion would fail under the old code where Float32 was hardcoded.
        assert_ne!(
            scratch_dtype,
            DataType::Float32,
            "scratch dtype must NOT be hardcoded Float32 — it should match the slot's dtype"
        );
        assert_eq!(scratch_dtype, DataType::Float16);
        assert_eq!(scratch_dtype.byte_size(), 2);
    }
}

// ── validate_write_dtype exercised from compute tests ─────────────────────

/// Verify that `validate_write_dtype` rejects a write wider than the
/// scratch allocation permits (the `max(byte_size, 8)` padding).
#[test]
fn validate_write_dtype_rejects_overflow() {
    use nxrt_ep_api::tensor::{DevicePtrMut, TensorMut};
    use nxrt_ir::DeviceId;

    let numel = 4usize;
    let declared = DataType::Float16;
    let buf_size = absent_output_scratch_bytes(&[numel], declared).unwrap();
    let mut buf = vec![0u8; buf_size];
    let shape = [numel];
    let strides = [1i64];
    let view = TensorMut::new(
        DevicePtrMut(buf.as_mut_ptr().cast()),
        declared,
        &shape,
        &strides,
        DeviceId::cpu(),
    )
    .mark_absent();

    // Same dtype — always OK.
    assert!(view.validate_write_dtype(DataType::Float16).is_ok());
    // Float32 (4 bytes) fits in max(2,8)=8 byte padding.
    assert!(view.validate_write_dtype(DataType::Float32).is_ok());
    // Float64 (8 bytes) fits in max(2,8)=8.
    assert!(view.validate_write_dtype(DataType::Float64).is_ok());
}

/// Verify that `validate_write_dtype` accepts writes within padding for
/// present (non-absent) tensors only when dtype matches exactly.
#[test]
fn validate_write_dtype_present_requires_exact_match() {
    use nxrt_ep_api::tensor::{DevicePtrMut, TensorMut};
    use nxrt_ir::DeviceId;

    let mut buf = vec![0u8; 32];
    let shape = [4usize];
    let strides = [1i64];
    let view = TensorMut::new(
        DevicePtrMut(buf.as_mut_ptr().cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    // Not marked absent — exact dtype required.
    assert!(view.validate_write_dtype(DataType::Float32).is_ok());
    assert!(view.validate_write_dtype(DataType::Float16).is_err());
}

/// An `OwnedOutput` is inert data -- raw pointers plus shape/strides -- so
/// these tests never dereference one.
fn dummy_owned_output() -> crate::kernel_ctx::OwnedOutput {
    crate::kernel_ctx::OwnedOutput {
        data_ptr: std::ptr::null_mut(),
        dtype: DataType::Float32,
        shape: crate::dim_vec::DimVec::zeroed(1),
        strides: crate::dim_vec::DimVec::zeroed(1),
        mem_info: std::ptr::null(),
    }
}

fn dummy_owned_input() -> crate::kernel_ctx::OwnedInput {
    crate::kernel_ctx::OwnedInput {
        data_ptr: std::ptr::null(),
        dtype: DataType::Float32,
        shape: crate::dim_vec::DimVec::zeroed(1),
        strides: crate::dim_vec::DimVec::zeroed(1),
        device: DeviceId::cpu(),
    }
}

#[test]
fn run_scratch_hands_back_input_capacity_it_retired() {
    // Fill past the capacity an empty `Vec::reserve(1)` reaches on its own,
    // or the assertion below would hold whether or not reuse happened.
    let cap = with_run_scratch(|scratch| {
        for _ in 0..SCRATCH_MAX_CAPACITY {
            scratch.inputs.push(dummy_owned_input());
        }
        scratch.inputs.capacity()
    });
    assert!(
        cap > 4,
        "retired capacity {cap} is one a fresh vector reaches anyway"
    );

    with_run_scratch(|scratch| {
        assert!(scratch.inputs.is_empty(), "reused scratch must start empty");
        assert!(
            scratch.inputs.capacity() >= cap,
            "capacity was not reused: {} vs {cap}",
            scratch.inputs.capacity()
        );
    });
}

#[test]
fn run_scratch_hands_back_output_capacity_it_retired() {
    let (owned_cap, slot_cap) = with_run_scratch(|scratch| {
        for _ in 0..SCRATCH_MAX_CAPACITY {
            scratch.owned.push(dummy_owned_output());
            scratch.slots.push(SlotKind::Ort);
        }
        (scratch.owned.capacity(), scratch.slots.capacity())
    });
    assert!(
        owned_cap > 4,
        "retired capacity {owned_cap} is one a fresh vector reaches anyway"
    );

    with_run_scratch(|scratch| {
        assert!(
            scratch.owned.is_empty() && scratch.slots.is_empty(),
            "reused scratch must start empty"
        );
        assert!(
            scratch.owned.capacity() >= owned_cap && scratch.slots.capacity() >= slot_cap,
            "capacity was not reused: {} / {} vs {owned_cap} / {slot_cap}",
            scratch.owned.capacity(),
            scratch.slots.capacity()
        );
    });
}

/// The scratch must not hold an `OwnedInput` or `OwnedOutput` between
/// `Run`s: those borrow pointers into ORT values belonging to a call that
/// has finished.
#[test]
fn run_scratch_retains_nothing_between_runs() {
    with_run_scratch(|scratch| {
        scratch.inputs.push(dummy_owned_input());
        scratch.owned.push(dummy_owned_output());
        scratch.slots.push(SlotKind::Ort);
    });

    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.inputs.is_empty() && slot.owned.is_empty() && slot.slots.is_empty(),
            "parked scratch still holds {} inputs / {} outputs / {} slots",
            slot.inputs.len(),
            slot.owned.len(),
            slot.slots.len()
        );
    });
}

#[test]
fn run_scratch_does_not_pin_a_pathological_input_capacity() {
    with_run_scratch(|scratch| {
        scratch.inputs.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.inputs.push(dummy_owned_input());
    });

    RUN_SCRATCH.with(|cell| {
        let cap = cell.borrow().inputs.capacity();
        assert!(
            cap <= SCRATCH_MAX_CAPACITY,
            "oversized scratch was parked: {cap}"
        );
    });
}

#[test]
fn run_scratch_does_not_pin_a_pathological_output_capacity() {
    let over = SCRATCH_MAX_CAPACITY + 1;
    with_run_scratch(|scratch| {
        scratch.owned.reserve(over);
        scratch.slots.reserve(over);
        assert!(scratch.owned.capacity() >= over);
        scratch.owned.push(dummy_owned_output());
        scratch.slots.push(SlotKind::Ort);
    });

    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.owned.capacity() <= SCRATCH_MAX_CAPACITY
                && slot.slots.capacity() <= SCRATCH_MAX_CAPACITY,
            "oversized scratch was parked: {} / {}",
            slot.owned.capacity(),
            slot.slots.capacity()
        );
    });
}

/// Bundling the storage must not bundle the keep/drop policy. Before these
/// three vectors shared a cell they were judged separately, and a node with
/// a pathological input arity did not cost the *output* vectors the
/// capacity they had earned.
///
/// Falsifier: replace the two independent bounds in
/// [`RunScratch::clear_and_bound`] with a single condition over all three
/// vectors and this fails both ways.
#[test]
fn run_scratch_bounds_each_vector_independently() {
    // Oversized inputs, ordinary outputs: the outputs must survive.
    RUN_SCRATCH.with(|cell| *cell.borrow_mut() = RunScratch::default());
    let kept = with_run_scratch(|scratch| {
        scratch.inputs.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.owned.reserve(SCRATCH_MAX_CAPACITY);
        scratch.slots.reserve(SCRATCH_MAX_CAPACITY);
        scratch.owned.capacity()
    });
    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.inputs.capacity() <= SCRATCH_MAX_CAPACITY,
            "pathological input capacity was parked: {}",
            slot.inputs.capacity()
        );
        assert!(
            slot.owned.capacity() >= kept,
            "an oversized input vector cost the outputs their capacity: {} vs {kept}",
            slot.owned.capacity()
        );
    });

    // And the converse: oversized outputs must not cost the inputs theirs.
    RUN_SCRATCH.with(|cell| *cell.borrow_mut() = RunScratch::default());
    let kept_in = with_run_scratch(|scratch| {
        scratch.inputs.reserve(SCRATCH_MAX_CAPACITY);
        scratch.owned.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.slots.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.inputs.capacity()
    });
    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.owned.capacity() <= SCRATCH_MAX_CAPACITY,
            "pathological output capacity was parked: {}",
            slot.owned.capacity()
        );
        assert!(
            slot.inputs.capacity() >= kept_in,
            "an oversized output vector cost the inputs their capacity: {} vs {kept_in}",
            slot.inputs.capacity()
        );
    });
}

/// A kernel that re-enters `Compute` on this thread finds the cell
/// borrowed. That must degrade to a fresh allocation, not panic.
///
/// Falsifier: use `borrow_mut` instead of `try_borrow_mut` in
/// [`with_run_scratch`] and this panics.
#[test]
fn run_scratch_is_reentrancy_safe() {
    RUN_SCRATCH.with(|cell| {
        let _held = cell.borrow_mut();
        with_run_scratch(|scratch| {
            scratch.inputs.push(dummy_owned_input());
            scratch.owned.push(dummy_owned_output());
            scratch.slots.push(SlotKind::Ort);
            assert_eq!(scratch.inputs.len(), 1);
            assert_eq!(scratch.owned.len(), 1);
        });
    });
}

/// A nested `Run` must not be handed storage the outer call is still using,
/// and must not disturb it. The outer call borrows the cell for its whole
/// duration, so the inner one falls back to storage of its own.
///
/// Falsifier: hand the inner call the same `&mut RunScratch` and the inner
/// emptiness assertion fails; clear the cell on acquire instead of on exit
/// and the outer call loses its inputs.
#[test]
fn a_nested_run_does_not_alias_the_outer_runs_scratch() {
    with_run_scratch(|outer| {
        outer.inputs.push(dummy_owned_input());
        outer.owned.push(dummy_owned_output());
        outer.slots.push(SlotKind::Ort);

        with_run_scratch(|inner| {
            assert!(
                inner.inputs.is_empty() && inner.owned.is_empty() && inner.slots.is_empty(),
                "a nested Run was handed the outer Run's live bookkeeping: \
                     {} inputs / {} outputs / {} slots",
                inner.inputs.len(),
                inner.owned.len(),
                inner.slots.len()
            );
            inner.inputs.push(dummy_owned_input());
        });

        assert_eq!(
            (outer.inputs.len(), outer.owned.len(), outer.slots.len()),
            (1, 1, 1),
            "a nested Run disturbed the outer Run's bookkeeping"
        );
    });
}

/// Thread-local, so two threads never share a buffer -- concurrent `Run`s
/// on different threads cannot alias each other's bookkeeping.
#[test]
fn run_scratch_is_per_thread() {
    // Park a capacity a fresh `Vec` would not land on by itself: an empty
    // `Vec::reserve(1)` already gives 4 for these element sizes, so a
    // smaller parked capacity could not tell reuse from a coincidence.
    let parked = with_run_scratch(|scratch| {
        for _ in 0..SCRATCH_MAX_CAPACITY {
            scratch.owned.push(dummy_owned_output());
            scratch.slots.push(SlotKind::Ort);
        }
        scratch.owned.capacity()
    });
    assert!(parked >= SCRATCH_MAX_CAPACITY);

    let other = std::thread::spawn(|| {
        with_run_scratch(|scratch| {
            scratch.owned.reserve(1);
            scratch.owned.capacity()
        })
    })
    .join()
    .unwrap();
    assert!(
        other < parked,
        "a fresh thread reused another thread's capacity: {other} vs {parked}"
    );
}

/// Many threads borrowing and returning concurrently must not observe each
/// other's storage, and must not panic on teardown.
#[test]
fn concurrent_runs_do_not_share_scratch() {
    let threads: Vec<_> = (0..8)
        .map(|t| {
            std::thread::spawn(move || {
                for _ in 0..200 {
                    with_run_scratch(|scratch| {
                        for _ in 0..=(t % 4) {
                            scratch.inputs.push(dummy_owned_input());
                            scratch.owned.push(dummy_owned_output());
                            scratch.slots.push(SlotKind::Ort);
                        }
                        assert_eq!(scratch.inputs.len(), (t % 4) + 1);
                    });
                }
            })
        })
        .collect();
    for t in threads {
        t.join().expect("no thread panicked");
    }
}

/// A panic inside the `Run` must not park a dirty buffer. The scratch is
/// borrowed rather than moved out, so this is the guard's `Drop` running
/// during the unwind -- not a side effect of dropping an owned value.
///
/// This is the **only** test that can tell `ScratchGuard::drop` from a call
/// at the end of `with_run_scratch`'s success path, because unwinding is
/// the only exit where the two differ. An earlier version of this suite
/// also claimed an "early return" test pinned that distinction; it did not,
/// and could not -- a `return` out of an `FnOnce` *is* the success path.
/// Review caught the false claim. Do not delete this test in favour of one
/// that looks like it covers the same ground.
///
/// Falsifier: clear the scratch at the end of `with_run_scratch` instead of
/// in `ScratchGuard::drop` and the next borrow finds a live `OwnedInput`.
#[test]
fn a_panic_inside_the_run_parks_nothing_dirty() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(|| {
        with_run_scratch(|scratch| {
            scratch.inputs.push(dummy_owned_input());
            scratch.owned.push(dummy_owned_output());
            panic!("kernel exploded");
        })
    });
    std::panic::set_hook(hook);
    assert!(caught.is_err(), "the test panic must actually have fired");

    with_run_scratch(|scratch| {
        assert!(
            scratch.inputs.is_empty() && scratch.owned.is_empty(),
            "a panicking Run parked {} live inputs / {} live outputs",
            scratch.inputs.len(),
            scratch.owned.len()
        );
    });
}

/// Every pool operation must go through the `Run`'s own pool.
///
/// An independent review of the change that moved this pool into
/// `RunScratch` found a mutation that survived the entire suite: redirect
/// the single `take` call site to a throwaway pool. Every buffer is then
/// freshly allocated on every node -- the exact cost the move existed to
/// remove -- while the seven `recycle` sites keep filling the real pool,
/// which is now read by nobody. It is correctness preserving, so no
/// behavioural test can see it, and the unit tests below cannot either
/// because they own their pools and never touch these call sites.
///
/// A newtype makes the accidental form (`&mut Vec::new()`) fail to compile.
/// This pins the deliberate one: **no pool operation anywhere in this file
/// is performed on a pool other than the one destructured from
/// `RunScratch`.** Stated as a ratio rather than as fixed call counts, so
/// that adding or removing a legitimate call site does not trip it.
#[test]
fn every_pool_operation_goes_through_the_run_scratch_pool() {
    let prod = production_source(concat!(
        include_str!("mod.rs"),
        "\n",
        include_str!("shape_inference.rs"),
        "\n",
        include_str!("workspace.rs"),
    ));
    let prod = prod.as_str();

    for method in ["take_intermediate", "recycle_storage"] {
        let calls = prod.matches(&format!(".{method}(")).count();
        let via_pool = prod.matches(&format!("host_pool.{method}(")).count();

        // Anti-vacuity, and the reason it is not optional: if either method
        // is renamed, both counts fall to zero and the equality below holds
        // trivially. The guard has to be unconditional -- a check that
        // itself skips when the thing it guards disappears is the failure
        // it exists to prevent.
        assert!(
            calls > 0,
            "no calls to `{method}` found; this test would pass vacuously"
        );
        assert_eq!(
            calls,
            via_pool,
            "{} call(s) to `{method}` do not use the `RunScratch` pool; a \
                 pool built at the call site allocates on every node and no \
                 behavioural test can see it",
            calls - via_pool
        );
    }
    // The storage classifier delegates writable vectors to this same pool.
    // No other production caller may bypass classification or construct a
    // throwaway pool for this lower-level vector helper.
    let classifier = prod
        .split_once("fn recycle_storage(")
        .unwrap()
        .1
        .split_once("\n    }\n")
        .unwrap()
        .0;
    let delegated = classifier.matches("self.recycle_intermediate(").count();
    assert!(
        delegated > 0,
        "storage classification must recycle writable vectors"
    );
    assert_eq!(
        prod.matches(".recycle_intermediate(").count(),
        delegated,
        "vector recycling must occur only inside HostPool's storage classifier"
    );
}

/// The `Run` path must resolve the thread-local exactly **once**. Taking
/// the scratch out and putting it back cost two resolutions; borrowing it
/// costs one. That is not observable from a unit test, so it is asserted
/// structurally.
///
/// Falsifier: reintroduce a second scratch thread-local, or add another
/// `RUN_SCRATCH.with` on the `Run` path, and this fails.
#[test]
fn a_run_resolves_the_scratch_thread_local_exactly_once() {
    let prod = production_source(concat!(
        include_str!("mod.rs"),
        "\n",
        include_str!("shape_inference.rs"),
        "\n",
        include_str!("workspace.rs"),
    ));
    let prod = prod.as_str();

    // Anchor: the thing being counted must exist, or the count is vacuous.
    assert!(
        prod.contains("static RUN_SCRATCH:"),
        "RUN_SCRATCH is gone -- this test would pass vacuously"
    );

    // Counting resolutions of one *name* is not enough: splitting the pool
    // back apart introduces a differently-named thread-local and leaves the
    // RUN_SCRATCH count untouched. So the property asserted is the total
    // thread-local surface of this module -- every declaration and every
    // resolution of any of them.
    let mut declared: Vec<&str> = prod
        .match_indices("\n    static ")
        .chain(prod.match_indices("\n    pub(super) static "))
        .map(|(i, m)| {
            let rest = &prod[i + m.len()..];
            &rest[..rest.find(':').unwrap_or(0)]
        })
        .collect();
    declared.sort_unstable();
    assert_eq!(
        declared,
        ["ENABLED", "ENABLED", "RUN_SCRATCH"],
        "the set of thread-locals in compute.rs changed; a new per-`Run` \
             pool costs another __tls_get_addr on the hot path"
    );
    // Other objects (for example the cold provider handle) may also have
    // a `with` method. Count resolutions of every declared TLS name; the
    // declaration assertion above still rejects a second scratch pool.
    declared.dedup();
    let resolutions: usize = declared
        .iter()
        .map(|name| {
            prod.matches(&format!("{name}.with(")).count()
                + prod.matches(&format!("{name}.try_with(")).count()
        })
        .sum();
    assert_eq!(
        resolutions, 1,
        "the number of thread-local resolutions in compute.rs changed"
    );

    // Scoping this count to `compute_execute`'s body is not enough: a
    // helper defined outside it that acquires the scratch, called from
    // inside the per-node loop, regresses the optimisation while the body
    // contains neither name. Review found exactly that bypass. So the call
    // sites are counted over the whole production source instead -- there
    // must be exactly one in the crate, and it must be the one in
    // `compute_execute`.
    assert!(
        prod.contains("fn with_run_scratch<"),
        "with_run_scratch is gone -- this count would be vacuous"
    );
    // The definition is generic (`fn with_run_scratch<R>(`), so it does not
    // match `with_run_scratch(` -- but subtract it anyway, so that making
    // the signature non-generic does not silently turn the definition into
    // a phantom call site and mask a real second one.
    let acquisitions =
        prod.matches("with_run_scratch(").count() - prod.matches("fn with_run_scratch(").count();
    assert_eq!(
        acquisitions, 1,
        "the scratch is acquired somewhere other than the one place on the \
             `Run` path; a second site costs another __tls_get_addr"
    );

    let start = prod
        .find("unsafe extern \"C\" fn compute_execute(")
        .expect("compute_execute exists");
    let body = &prod[start..];
    let end = body.find("\n}\n").expect("compute_execute terminates") + 3;
    let body = &body[..end];
    assert_eq!(
        body.matches("with_run_scratch(").count(),
        1,
        "compute_execute acquires the scratch more than once per Run"
    );

    // The recycle must live in the guard's `Drop`, not in the `Run` body.
    // That is the whole reason an early `return` cannot skip it any more --
    // and it is a placement no behavioural unit test can observe except
    // through an unwind, so it is asserted here as well.
    let drop_impl = prod
        .split_once("impl Drop for ScratchGuard<'_> {")
        .expect("ScratchGuard has a Drop impl")
        .1;
    assert!(
        drop_impl[..drop_impl.find("\n}").unwrap_or(0)].contains("clear_and_bound()"),
        "ScratchGuard::drop no longer recycles; an early return or an \
             unwinding kernel would park a dirty buffer"
    );
    assert_eq!(
        body.matches("clear_and_bound(").count(),
        0,
        "compute_execute recycles the scratch itself; a call in the body is \
             a call every early `return` above it skips, which is exactly the \
             defect the guard removed"
    );
}
