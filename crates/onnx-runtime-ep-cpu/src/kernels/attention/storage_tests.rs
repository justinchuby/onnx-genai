use super::*;
use crate::kernels::testutil::Owned;
use onnx_runtime_ir::storage_attention::{KV_COMPUTE_DTYPE, KvComputePrecision, OP, SOURCE_OPSET};
use onnx_runtime_ir::{Attribute, NodeId, ValueId};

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
    node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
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
    original.domain.clear();
    original.version = Some(i64::from(source_opset));
    original.attributes.remove(SOURCE_OPSET);
    original.attributes.remove(KV_COMPUTE_DTYPE);
    if capture.is_none() {
        private.outputs.truncate(3);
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
    let mut expected = vec![
        output_y(),
        Owned::zeros_f32(&k_expected.shape),
        Owned::zeros_f32(&v_expected.shape),
        output_qk(),
    ];
    let retained_inputs: Vec<_> = [&k, &v, &pk, &pv]
        .into_iter()
        .map(|input| input.bytes.clone())
        .collect();
    StorageAttentionFactory
        .create(&private, &shapes)
        .unwrap()
        .execute(
            &inputs,
            &mut actual.iter_mut().map(Owned::view_mut).collect::<Vec<_>>(),
        )
        .unwrap();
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
    private.inputs.truncate(3);
    private.outputs.truncate(1);
    private
        .attributes
        .insert("scale".into(), Attribute::Float(1e-20));
    private
        .attributes
        .insert("is_causal".into(), Attribute::Int(0));
    private.attributes.remove("softcap");
    let mut out = Owned::zeros_f32(&[1, 2, 1, 2]);
    StorageAttentionFactory
        .create(
            &private,
            &[q.shape.clone(), k.shape.clone(), v.shape.clone()],
        )
        .unwrap()
        .execute(&[q.view(), k.view(), v.view()], &mut [out.view_mut()])
        .unwrap();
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
    private.inputs[5] = None;
    assert!(reason(&private, &dtypes).unwrap().contains("paired"));
    private.inputs[5] = Some(ValueId(5));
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
