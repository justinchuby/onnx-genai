use super::*;
use crate::kernels::testutil::Owned;
use onnx_runtime_ir::storage_attention::{KV_COMPUTE_DTYPE, KvComputePrecision, OP, SOURCE_OPSET};
use onnx_runtime_ir::{Attribute, NodeId, ValueId};

fn execute_private(kernel: &dyn Kernel, inputs: &[TensorView], outputs: &mut [TensorMut]) {
    let metadata: Vec<_> = inputs
        .iter()
        .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
        .collect();
    let facts: Vec<_> = outputs.iter().map(OutputMetadata::from_view).collect();
    let request = kernel
        .workspace_requirement(&metadata, &facts)
        .unwrap()
        .require_ready()
        .unwrap();
    let bytes = request.capacity.minimum() as usize;
    let mut backing = vec![0u64; bytes.div_ceil(8)];
    let workspace = WorkspaceView::new(
        onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        bytes,
    );
    kernel
        .execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
}

fn stored(dtype: DataType, shape: &[usize], data: &[f32]) -> Owned {
    match dtype {
        DataType::Float32 => Owned::f32(shape, data),
        DataType::Float16 => Owned::f16(shape, data),
        DataType::BFloat16 => Owned::bf16(shape, data),
        _ => panic!("test fixture requested a non-cache dtype"),
    }
}

fn dense(tensor: &Owned) -> Vec<f32> {
    to_dense_f32_widen("independent test storage", &tensor.view())
        .unwrap()
        .into_owned()
}

fn compute_input(tensor: &Owned, precision: KvComputePrecision) -> Owned {
    let values = dense(tensor);
    let values = match precision {
        KvComputePrecision::Float16 => values
            .into_iter()
            .map(|value| half::f16::from_f32(value).to_f32())
            .collect(),
        KvComputePrecision::BFloat16 => values
            .into_iter()
            .map(|value| half::bf16::from_f32(value).to_f32())
            .collect(),
        _ => values,
    };
    Owned::f32(&tensor.shape, &values)
}

fn node(source_opset: u32, precision: KvComputePrecision) -> Node {
    let mut node = Node::new(
        NodeId(0),
        OP,
        (0..6).map(|id| Some(ValueId(id))).collect(),
        (6..10).map(ValueId).collect(),
    );
    node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
    node.version = Some(1);
    node.attributes
        .insert(SOURCE_OPSET.into(), Attribute::Int(i64::from(source_opset)));
    node.attributes
        .insert(KV_COMPUTE_DTYPE.into(), precision.attribute());
    node.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    node.attributes
        .insert("scale".into(), Attribute::Float(0.37));
    node.attributes
        .insert("softcap".into(), Attribute::Float(1.7));
    node
}

fn expected_present(past: &Owned, current: &Owned) -> Owned {
    let p = dense(past);
    let c = dense(current);
    let [batch, heads, past_seq, dim] = past.shape.as_slice() else {
        panic!("test cache must be rank four");
    };
    let current_seq = current.shape[2];
    let mut values = Vec::new();
    for b in 0..*batch {
        for h in 0..*heads {
            for s in 0..past_seq + current_seq {
                for d in 0..*dim {
                    let value = if s < *past_seq {
                        p[((b * heads + h) * past_seq + s) * dim + d]
                    } else {
                        c[((b * heads + h) * current_seq + s - past_seq) * dim + d]
                    };
                    values.push(value);
                }
            }
        }
    }
    stored(
        current.dtype,
        &[*batch, *heads, past_seq + current_seq, *dim],
        &values,
    )
}

fn compare_case(
    dtype: DataType,
    precision: KvComputePrecision,
    q_seq: usize,
    past_seq: usize,
    window: bool,
    capture: Option<i64>,
) {
    let (batch, q_heads, kv_heads, dim, v_dim) = (2, 6, 2, 13, 7);
    let total = past_seq + q_seq;
    let data = |len, shift: f32| -> Vec<f32> {
        (0..len)
            .map(|index| ((index as f32 + shift) * 0.173).sin() * 1.31)
            .collect()
    };
    let q = Owned::f32(
        &[batch, q_heads, q_seq, dim],
        &data(batch * q_heads * q_seq * dim, 0.),
    );
    let k = stored(
        dtype,
        &[batch, kv_heads, q_seq, dim],
        &data(batch * kv_heads * q_seq * dim, 1.),
    );
    let v = stored(
        dtype,
        &[batch, kv_heads, q_seq, v_dim],
        &data(batch * kv_heads * q_seq * v_dim, 2.),
    );
    let pk = stored(
        dtype,
        &[batch, kv_heads, past_seq, dim],
        &data(batch * kv_heads * past_seq * dim, 3.),
    );
    let pv = stored(
        dtype,
        &[batch, kv_heads, past_seq, v_dim],
        &data(batch * kv_heads * past_seq * v_dim, 4.),
    );
    let mask = Owned::bool_(
        &[1, 1, q_seq, total],
        &(0..q_seq * total)
            .map(|index| index / total != 0 && index % 3 != 1)
            .collect::<Vec<_>>(),
    );
    let source_opset = if window { 25 } else { 23 };
    let mut private = node(source_opset, precision);
    private.attributes.insert(
        "qk_matmul_output_mode".into(),
        Attribute::Int(capture.unwrap_or(0)),
    );
    if window {
        private
            .attributes
            .insert("left_window_size".into(), Attribute::Int(2));
        private
            .attributes
            .insert("right_window_size".into(), Attribute::Int(0));
    }
    let mut original = private.clone();
    original.op_type = "Attention".into();
    original.set_domain("");
    original.version = Some(i64::from(source_opset));
    original.attributes.remove(SOURCE_OPSET);
    original.attributes.remove(KV_COMPUTE_DTYPE);
    if capture.is_none() {
        let trimmed = private.outputs()[..3].to_vec();
        private.set_outputs(trimmed);
    }
    let ck = compute_input(&k, precision);
    let cv = compute_input(&v, precision);
    let cpk = compute_input(&pk, precision);
    let cpv = compute_input(&pv, precision);
    let inputs = [
        q.view(),
        k.view(),
        v.view(),
        mask.view(),
        pk.view(),
        pv.view(),
    ];
    let expected_inputs = [
        q.view(),
        ck.view(),
        cv.view(),
        mask.view(),
        cpk.view(),
        cpv.view(),
    ];
    let shapes: Vec<_> = inputs.iter().map(|input| input.shape.to_vec()).collect();
    let k_expected = expected_present(&pk, &k);
    let v_expected = expected_present(&pv, &v);
    let output_y = || Owned::zeros_f32(&[batch, q_heads, q_seq, v_dim]);
    let output_qk = || Owned::zeros_f32(&[batch, q_heads, q_seq, total]);
    let mut actual = vec![
        output_y(),
        Owned::zeros(dtype, &k_expected.shape),
        Owned::zeros(dtype, &v_expected.shape),
    ];
    if capture.is_some() {
        actual.push(output_qk());
    }
    let mut expected = [
        output_y(),
        Owned::zeros_f32(&k_expected.shape),
        Owned::zeros_f32(&v_expected.shape),
        output_qk(),
    ];
    let retained_inputs: Vec<_> = [&k, &v, &pk, &pv]
        .into_iter()
        .map(|input| input.bytes.clone())
        .collect();
    let kernel = StorageAttentionFactory.create(&private, &shapes).unwrap();
    execute_private(
        kernel.as_ref(),
        &inputs,
        &mut actual.iter_mut().map(Owned::view_mut).collect::<Vec<_>>(),
    );
    AttentionFactory {
        since_version: source_opset,
    }
    .create(&original, &shapes)
    .unwrap()
    .execute(
        &expected_inputs,
        &mut expected.iter_mut().map(Owned::view_mut).collect::<Vec<_>>(),
    )
    .unwrap();
    for (got, want) in actual[0].to_f32().iter().zip(expected[0].to_f32()) {
        assert!(
            (got - want).abs() <= 2e-6,
            "{dtype:?}/{precision:?}: {got} != {want}"
        );
    }
    assert_eq!(
        actual[1].bytes, k_expected.bytes,
        "retained K must keep storage precision"
    );
    assert_eq!(
        actual[2].bytes, v_expected.bytes,
        "retained V must keep storage precision"
    );
    if capture.is_some() {
        assert_eq!(
            actual[3].bytes, expected[3].bytes,
            "all live QK stages must survive lowering"
        );
    }
    for (input, retained) in [&k, &v, &pk, &pv].into_iter().zip(retained_inputs) {
        assert_eq!(
            input.bytes, retained,
            "temporary arithmetic must not mutate input history"
        );
    }
}

#[test]
fn storage_attention_preserves_gqa_masks_windows_and_live_qk_outputs() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for window in [false, true] {
            for capture in [None, Some(0), Some(1), Some(2), Some(3)] {
                compare_case(dtype, KvComputePrecision::Storage, 3, 2, window, capture);
            }
        }
    }
}

#[test]
fn temporary_audio_kv_rounding_keeps_persistent_float32_history() {
    for precision in [KvComputePrecision::Float16, KvComputePrecision::BFloat16] {
        for capture in [None, Some(3)] {
            compare_case(DataType::Float32, precision, 2, 600, false, capture);
        }
    }
}

#[test]
fn storage_attention_keeps_float32_queries_and_split_sqrt_before_dot() {
    let q = Owned::f32(&[1, 2, 1, 2], &[1e20, 1e20, -1e20, -1e20]);
    let k = Owned::bf16(&[1, 1, 2, 2], &[1e20, 0., 0., -1e20]);
    let v = Owned::bf16(&[1, 1, 2, 2], &[7., 11., 13., 17.]);
    let mut private = node(23, KvComputePrecision::Storage);
    let ins = private.inputs()[..3].to_vec();
    let outs = private.outputs()[..1].to_vec();
    private.set_inputs(ins);
    private.set_outputs(outs);
    private
        .attributes
        .insert("scale".into(), Attribute::Float(1e-20));
    private
        .attributes
        .insert("is_causal".into(), Attribute::Int(0));
    private.attributes.remove("softcap");
    let mut out = Owned::zeros_f32(&[1, 2, 1, 2]);
    let kernel = StorageAttentionFactory
        .create(
            &private,
            &[q.shape.clone(), k.shape.clone(), v.shape.clone()],
        )
        .unwrap();
    execute_private(
        kernel.as_ref(),
        &[q.view(), k.view(), v.view()],
        &mut [out.view_mut()],
    );
    assert_eq!(out.to_f32(), [7., 11., 13., 17.]);
}

#[test]
fn storage_attention_claim_checks_precision_and_paired_history_contracts() {
    let mut private = node(25, KvComputePrecision::Storage);
    let shapes = vec![onnx_runtime_ir::static_shape([1, 1, 1, 2]); 6];
    let mut dtypes = [
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Bool,
        DataType::Float16,
        DataType::BFloat16,
    ];
    let reason = |node: &Node, dtypes: &[DataType]| {
        StorageAttentionFactory.unsupported_reason(node, 1, &shapes, dtypes)
    };
    assert!(reason(&private, &dtypes).is_none());
    dtypes[0] = DataType::Float16;
    assert!(reason(&private, &dtypes).unwrap().contains("input 0"));
    dtypes[0] = DataType::Float32;
    private.set_input(5, None);
    assert!(reason(&private, &dtypes).unwrap().contains("paired"));
    private.set_input(5, Some(ValueId(5)));
    private
        .attributes
        .insert("softmax_precision".into(), Attribute::Int(16));
    assert!(
        reason(&private, &dtypes)
            .unwrap()
            .contains("softmax_precision")
    );
    private.attributes.remove("softmax_precision");
    private
        .attributes
        .insert(KV_COMPUTE_DTYPE.into(), Attribute::String("auto".into()));
    assert!(
        reason(&private, &dtypes)
            .unwrap()
            .contains("kv_compute_dtype")
    );
}

#[test]
fn storage_attention_governed_high_water_refreshes_and_preserves_distinct_live_loans() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_ep_api::{CapacityRange, DevicePtrMut, ExecutionProvider};
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;

    let case = |past: usize, shift: f32| {
        let data = |len: usize, phase: f32| -> Vec<f32> {
            (0..len)
                .map(|i| (i as f32 * 0.19 + shift + phase).sin())
                .collect()
        };
        [
            Owned::f32(&[1, 4, 2, 7], &data(56, 0.)),
            Owned::f16(&[1, 1, 2, 7], &data(14, 1.)),
            Owned::bf16(&[1, 1, 2, 5], &data(10, 2.)),
            Owned::bool_(&[], &[true]),
            Owned::f16(&[1, 1, past, 7], &data(past * 7, 3.)),
            Owned::bf16(&[1, 1, past, 5], &data(past * 5, 4.)),
        ]
    };
    let cases = [case(37, 0.), case(1, 1.2), case(11, -0.7), case(37, 2.4)];
    let mut private = node(23, KvComputePrecision::Storage);
    let outs = private.outputs()[..3].to_vec();
    private.set_outputs(outs);
    let kernel = StorageAttentionFactory.create(&private, &[]).unwrap();
    let outputs = |past| {
        vec![
            Owned::zeros_f32(&[1, 4, 2, 5]),
            Owned::zeros(DataType::Float16, &[1, 1, past + 2, 7]),
            Owned::zeros(DataType::BFloat16, &[1, 1, past + 2, 5]),
        ]
    };
    let prepare = |inputs: &[Owned; 6], outputs: &[Owned]| {
        let meta: Vec<_> = inputs
            .iter()
            .map(|x| TensorMetadata::new(x.dtype, &x.shape, true))
            .collect();
        let facts: Vec<_> = outputs
            .iter()
            .map(|x| OutputMetadata::tensor(x.dtype, &x.shape))
            .collect();
        kernel
            .workspace_requirement(&meta, &facts)
            .unwrap()
            .require_ready()
            .unwrap()
    };
    let high = prepare(&cases[0], &outputs(37));
    let bytes = high.capacity.minimum();
    assert!(bytes > 0);
    let books = Arc::new(RecordingGovernor::new_host(bytes * 2));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources =
        crate::CpuMemoryResources::new(books.weight_memory(HolderId::new(41)), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let allocate = || {
        provider
            .allocate_workspace(CapacityRange::exact(bytes), high.alignment, high.role())
            .unwrap()
    };
    let mut first = allocate();
    let mut second = allocate();
    // SAFETY: both live Host loans are exclusive and no kernel borrows them.
    unsafe {
        std::ptr::write_bytes(first.as_mut_ptr().cast::<u8>(), 0xa5, first.len());
        std::ptr::write_bytes(second.as_mut_ptr().cast::<u8>(), 0x5a, second.len());
    }
    let owners = [
        first.managed_owner().unwrap().identity(),
        second.managed_owner().unwrap().identity(),
    ];
    assert_ne!(owners[0], owners[1]);
    assert!(
        provider
            .allocate_workspace(CapacityRange::exact(bytes), high.alignment, high.role(),)
            .is_err(),
        "two live governed loans consume the exact admitted budget"
    );
    let run = |input: &[Owned; 6], out: &mut [Owned], workspace| {
        let views: Vec<_> = input.iter().map(Owned::view).collect();
        let mut output: Vec<_> = out.iter_mut().map(Owned::view_mut).collect();
        kernel
            .execute_in_context(
                &views,
                &mut output,
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
            )
            .unwrap();
    };
    let mut retained = outputs(37);
    run(
        &cases[0],
        &mut retained,
        WorkspaceView::new(DevicePtrMut(first.as_mut_ptr()), first.len()),
    );
    // SAFETY: this live exclusive Host allocation has completed its kernel borrow.
    let first_bytes = unsafe {
        std::slice::from_raw_parts(first.as_mut_ptr().cast::<u8>(), first.len()).to_vec()
    };
    run(
        &cases[3],
        &mut outputs(37),
        WorkspaceView::new(DevicePtrMut(second.as_mut_ptr()), second.len()),
    );
    // SAFETY: the distinct second loan has returned; first remains exclusively owned.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(first.as_mut_ptr().cast::<u8>(), first.len()) },
        first_bytes
    );
    let retained_bytes: Vec<_> = retained.iter().map(|x| x.bytes.clone()).collect();
    provider.deallocate_workspace(first).unwrap();
    provider.deallocate_workspace(second).unwrap();
    let issuer_calls = (books.claims(), books.releases());
    for (index, input) in cases.iter().enumerate() {
        let past = input[4].shape[2];
        let mut actual = outputs(past);
        let request = prepare(input, &actual);
        let mut loan = provider
            .allocate_workspace(request.capacity, request.alignment, request.role())
            .unwrap();
        assert!(owners.contains(&loan.managed_owner().unwrap().identity()));
        // Poison reused bytes so stale queries, probabilities or accumulators are observable.
        // SAFETY: this live Host loan is exclusive and no kernel currently borrows it.
        unsafe {
            std::ptr::write_bytes(loan.as_mut_ptr().cast::<u8>(), 0xff, loan.len());
        }
        let snapshots: Vec<_> = input.iter().map(|x| x.bytes.clone()).collect();
        run(
            input,
            &mut actual,
            WorkspaceView::new(DevicePtrMut(loan.as_mut_ptr()), loan.len()),
        );
        provider.deallocate_workspace(loan).unwrap();

        let mut standard = private.clone();
        standard.op_type = "Attention".into();
        standard.set_domain("");
        standard.version = Some(23);
        standard.attributes.remove(SOURCE_OPSET);
        standard.attributes.remove(KV_COMPUTE_DTYPE);
        standard.push_output(Some(ValueId(100)));
        let widened: Vec<_> = input
            .iter()
            .map(|x| {
                if x.dtype == DataType::Bool {
                    Owned::bool_(&[], &[true])
                } else {
                    Owned::f32(&x.shape, &dense(x))
                }
            })
            .collect();
        let mut expected = [
            Owned::zeros_f32(&[1, 4, 2, 5]),
            Owned::zeros_f32(&[1, 1, past + 2, 7]),
            Owned::zeros_f32(&[1, 1, past + 2, 5]),
            Owned::zeros_f32(&[1, 4, 2, past + 2]),
        ];
        AttentionFactory { since_version: 23 }
            .create(&standard, &[])
            .unwrap()
            .execute(
                &widened.iter().map(Owned::view).collect::<Vec<_>>(),
                &mut expected.iter_mut().map(Owned::view_mut).collect::<Vec<_>>(),
            )
            .unwrap();
        for (got, want) in actual[0].to_f32().iter().zip(expected[0].to_f32()) {
            assert!((got - want).abs() <= 2e-6, "case{index}: {got} != {want}");
        }
        assert_eq!(
            actual[1].bytes,
            expected_present(&input[4], &input[1]).bytes
        );
        assert_eq!(
            actual[2].bytes,
            expected_present(&input[5], &input[2]).bytes
        );
        for (tensor, snapshot) in input.iter().zip(snapshots) {
            assert_eq!(tensor.bytes, snapshot);
        }
        for (tensor, snapshot) in retained.iter().zip(&retained_bytes) {
            assert_eq!(&tensor.bytes, snapshot);
        }
    }
    assert_eq!((books.claims(), books.releases()), issuer_calls);
    assert_eq!(books.used(Tier::Host), bytes * 2);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn storage_attention_missing_short_or_misaligned_workspace_refuses_without_output_commit() {
    use onnx_runtime_ep_api::DevicePtrMut;
    let q = Owned::f32(&[1, 4, 1, 3], &[0.5; 12]);
    let k = Owned::f16(&[1, 1, 3, 3], &[0.25; 9]);
    let v = Owned::bf16(&[1, 1, 3, 2], &[0.75; 6]);
    let mut private = node(23, KvComputePrecision::Storage);
    let ins = private.inputs()[..3].to_vec();
    let outs = private.outputs()[..1].to_vec();
    private.set_inputs(ins);
    private.set_outputs(outs);
    let kernel = StorageAttentionFactory.create(&private, &[]).unwrap();
    let inputs = [q.view(), k.view(), v.view()];
    let meta: Vec<_> = inputs
        .iter()
        .map(|x| TensorMetadata::new(x.dtype, x.shape, true))
        .collect();
    let facts = [OutputMetadata::tensor(DataType::Float32, &[1, 4, 1, 2])];
    let request = kernel
        .workspace_requirement(&meta, &facts)
        .unwrap()
        .require_ready()
        .unwrap();
    let bytes = request.capacity.minimum() as usize;
    let mut backing = vec![0xabab_abab_abab_ababu64; (bytes + 1).div_ceil(8)];
    let mut out = Owned::f32(&[1, 4, 1, 2], &[91.; 8]);
    let before = out.bytes.clone();
    for workspace in [
        None,
        Some(WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            bytes - 1,
        )),
        Some(WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast::<u8>().wrapping_add(1).cast()),
            bytes,
        )),
    ] {
        let error = kernel
            .execute_in_context(
                &inputs,
                &mut [out.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(workspace, None),
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("StorageAttention") && error.contains("workspace"),
            "{error}"
        );
        assert_eq!(out.bytes, before);
        assert!(backing.iter().all(|&x| x == 0xabab_abab_abab_abab));
    }
    execute_private(kernel.as_ref(), &inputs, &mut [out.view_mut()]);
    assert!(out.to_f32().iter().all(|x| x.is_finite() && *x != 91.));
}

#[test]
fn rank3_storage_attention_matches_rank4_on_prefill_and_decode() {
    for &dim in &[64usize, 128usize] {
        for &(q_seq, past_seq) in &[(1usize, 40usize), (19usize, 60usize)] {
            let (batch, q_heads, kv_heads) = (1usize, 8usize, 2usize);
            let q_vals: Vec<f32> = (0..batch * q_seq * q_heads * dim)
                .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.005)
                .collect();
            let mut q4_vals = vec![0.0f32; q_vals.len()];
            for s in 0..q_seq {
                for h in 0..q_heads {
                    let src = (s * q_heads + h) * dim;
                    let dst = (h * q_seq + s) * dim;
                    q4_vals[dst..dst + dim].copy_from_slice(&q_vals[src..src + dim]);
                }
            }
            let k_cur: Vec<f32> = (0..batch * q_seq * kv_heads * dim)
                .map(|i| (((i * 29 + 7) % 241) as f32 - 120.0) * 0.005)
                .collect();
            let v_cur: Vec<f32> = (0..batch * q_seq * kv_heads * dim)
                .map(|i| (((i * 43 + 3) % 239) as f32 - 119.0) * 0.005)
                .collect();
            let k_past: Vec<f32> = (0..batch * kv_heads * past_seq * dim)
                .map(|i| (((i * 19 + 5) % 233) as f32 - 116.0) * 0.005)
                .collect();
            let v_past: Vec<f32> = (0..batch * kv_heads * past_seq * dim)
                .map(|i| (((i * 31 + 13) % 229) as f32 - 114.0) * 0.005)
                .collect();
            let mut k4_cur = vec![0.0f32; k_cur.len()];
            let mut v4_cur = vec![0.0f32; v_cur.len()];
            for s in 0..q_seq {
                for h in 0..kv_heads {
                    let src = (s * kv_heads + h) * dim;
                    let dst = (h * q_seq + s) * dim;
                    k4_cur[dst..dst + dim].copy_from_slice(&k_cur[src..src + dim]);
                    v4_cur[dst..dst + dim].copy_from_slice(&v_cur[src..src + dim]);
                }
            }

            let mut private = node(23, KvComputePrecision::Storage);
            private
                .attributes
                .insert("is_causal".into(), Attribute::Int(1));
            private
                .attributes
                .insert("q_num_heads".into(), Attribute::Int(q_heads as i64));
            private
                .attributes
                .insert("kv_num_heads".into(), Attribute::Int(kv_heads as i64));
            let kernel = StorageAttentionFactory.create(&private, &[]).unwrap();

            let q3 = Owned::f32(&[batch, q_seq, q_heads * dim], &q_vals);
            let k3 = Owned::f16(&[batch, q_seq, kv_heads * dim], &k_cur);
            let v3 = Owned::f16(&[batch, q_seq, kv_heads * dim], &v_cur);
            let kp = Owned::f16(&[batch, kv_heads, past_seq, dim], &k_past);
            let vp = Owned::f16(&[batch, kv_heads, past_seq, dim], &v_past);
            let absent = TensorView::absent(DataType::Float32);
            let total = past_seq + q_seq;
            let mut y3 = Owned::zeros_f32(&[batch, q_seq, q_heads * dim]);
            let mut pk3 = Owned::zeros(DataType::Float16, &[batch, kv_heads, total, dim]);
            let mut pv3 = Owned::zeros(DataType::Float16, &[batch, kv_heads, total, dim]);
            execute_private(
                kernel.as_ref(),
                &[
                    q3.view(),
                    k3.view(),
                    v3.view(),
                    absent,
                    kp.view(),
                    vp.view(),
                ],
                &mut [y3.view_mut(), pk3.view_mut(), pv3.view_mut()],
            );

            let q4 = Owned::f32(&[batch, q_heads, q_seq, dim], &q4_vals);
            let k4 = Owned::f16(&[batch, kv_heads, q_seq, dim], &k4_cur);
            let v4 = Owned::f16(&[batch, kv_heads, q_seq, dim], &v4_cur);
            let mut y4 = Owned::zeros_f32(&[batch, q_heads, q_seq, dim]);
            let mut pk4 = Owned::zeros(DataType::Float16, &[batch, kv_heads, total, dim]);
            let mut pv4 = Owned::zeros(DataType::Float16, &[batch, kv_heads, total, dim]);
            execute_private(
                kernel.as_ref(),
                &[
                    q4.view(),
                    k4.view(),
                    v4.view(),
                    absent,
                    kp.view(),
                    vp.view(),
                ],
                &mut [y4.view_mut(), pk4.view_mut(), pv4.view_mut()],
            );

            let got3 = y3.to_f32();
            let got4 = y4.to_f32();
            for s in 0..q_seq {
                for h in 0..q_heads {
                    for d in 0..dim {
                        let a = got3[(s * q_heads + h) * dim + d];
                        let b = got4[(h * q_seq + s) * dim + d];
                        assert!(
                            (a - b).abs() <= 1e-5,
                            "rank-3 vs rank-4 mismatch (dim={dim}, q_seq={q_seq}, s={s}, h={h}, d={d}): {a} vs {b}"
                        );
                    }
                }
            }
        }
    }
}
