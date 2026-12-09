use onnx_runtime_loader::{GgufMetadataValue, gguf_views};
mod wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
    ));
}
fn facts() -> Vec<wire::Fact> {
    vec![
        ("general.type".into(), 8, wire::string("adapter")),
        ("adapter.type".into(), 8, wire::string("lora")),
        ("adapter.lora.alpha".into(), 6, 4f32.to_le_bytes().to_vec()),
        ("general.architecture".into(), 8, wire::string("llama")),
    ]
}
fn tensor() -> wire::Tensor {
    (
        "explicit.lora_a".into(),
        0,
        vec![2, 3],
        [1f32, 2., 3., 4., 5., 6.]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
    )
}
#[test]
fn gguf_views_preserve_typed_facts_canonical_rectangular_shape_and_borrowed_payload() {
    let mut facts = facts();
    facts.push((
        "general.author".into(),
        8,
        wire::string("harmless provenance"),
    ));
    let bytes = wire::container(&facts, &[tensor()]);
    let views = gguf_views(&bytes).unwrap();
    assert!(
        matches!(views.metadata["adapter.lora.alpha"],GgufMetadataValue::Float32(value) if value==4.0)
    );
    assert!(matches!(
        views.metadata["general.type"],
        GgufMetadataValue::String("adapter")
    ));
    assert!(matches!(
        views.metadata["general.author"],
        GgufMetadataValue::String("harmless provenance")
    ));
    let view = &views.tensors["explicit.lora_a"];
    assert_eq!(view.shape, [2, 3]);
    assert!(view.packed_format.is_none());
    assert_eq!(view.data.len(), 24);
    assert_eq!(view.data.as_ptr(), bytes[bytes.len() - 24..].as_ptr());
}

#[test]
fn gguf_e4m3fn_keeps_scalar_geometry_and_borrows_the_encoded_bytes() {
    let payload = [0x00, 0x01, 0x7e, 0x7f, 0x80, 0xff];
    let mut bytes = wire::container(
        &facts(),
        &[("fp8".into(), 43, vec![2, 3], payload.to_vec())],
    );
    let views = gguf_views(&bytes).unwrap();
    let view = &views.tensors["fp8"];
    assert_eq!(view.dtype, onnx_runtime_ir::DataType::Float8E4M3FN);
    assert_eq!(view.shape, [2, 3]);
    assert!(view.decoded_shape.is_none() && view.packed_format.is_none());
    assert_eq!(view.data, payload);
    assert_eq!(
        view.data.as_ptr(),
        bytes[bytes.len() - payload.len()..].as_ptr()
    );
    bytes.pop();
    assert!(gguf_views(&bytes).is_err());
}
#[test]
fn gguf_views_distinguish_missing_and_wrong_type_and_reject_duplicates_and_truncation() {
    let mut facts = facts();
    facts.remove(2);
    let bytes = wire::container(&facts, &[tensor()]);
    assert!(
        !gguf_views(&bytes)
            .unwrap()
            .metadata
            .contains_key("adapter.lora.alpha")
    );
    facts.push(("adapter.lora.alpha".into(), 4, 4u32.to_le_bytes().to_vec()));
    let bytes = wire::container(&facts, &[tensor()]);
    assert!(matches!(
        gguf_views(&bytes).unwrap().metadata["adapter.lora.alpha"],
        GgufMetadataValue::Uint32(4)
    ));
    let mut truncated = bytes;
    truncated.pop();
    assert!(gguf_views(&truncated).is_err());
    facts.push(("adapter.lora.alpha".into(), 6, 4f32.to_le_bytes().to_vec()));
    let error = gguf_views(&wire::container(&facts, &[tensor()]))
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("repeated GGUF metadata key") && error.contains("adapter.lora.alpha"),
        "{error}"
    );
}

#[test]
fn gguf_packed_views_keep_original_decoded_matrix_geometry_and_physical_byte_shape() {
    let mut f = facts();
    f.push((
        "general.quantization_version".into(),
        4,
        2u32.to_le_bytes().to_vec(),
    ));
    let a = ("encoded.lora_a".into(), 8, vec![2, 32], vec![0; 68]);
    let bytes = wire::container(&f, &[a]);
    let views = gguf_views(&bytes).unwrap();
    let a = &views.tensors["encoded.lora_a"];
    assert_eq!(a.dtype, onnx_runtime_ir::DataType::Uint8);
    assert_eq!(a.shape, [68]);
    assert_eq!(a.decoded_shape.as_deref(), Some(&[2, 32][..]));
    assert_eq!(a.packed_format, Some("gguf:q8_0"));
    let start = bytes.as_ptr() as usize;
    assert!((start..start + bytes.len()).contains(&(a.data.as_ptr() as usize)));
    assert!((a.data.as_ptr() as usize) + a.data.len() <= start + bytes.len());
    let wrong = ("encoded.lora_a".into(), 8, vec![1, 64], vec![0; 68]);
    let wrong_bytes = wire::container(&f, &[wrong]);
    let changed = gguf_views(&wrong_bytes).unwrap();
    assert_eq!(changed.tensors["encoded.lora_a"].shape, [68]);
    assert_eq!(
        changed.tensors["encoded.lora_a"].decoded_shape.as_deref(),
        Some(&[1, 64][..])
    );
    assert!(
        gguf_views(&wire::container(
            &facts(),
            &[("encoded".into(), 8, vec![2, 32], vec![0; 68])]
        ))
        .is_err()
    );
    assert!(
        gguf_views(&wire::container(
            &f,
            &[("encoded".into(), 8, vec![2, 31], vec![0; 68])]
        ))
        .is_err()
    );
    assert!(
        gguf_views(&wire::container(
            &f,
            &[("encoded".into(), 8, vec![2, 32], vec![0; 67])]
        ))
        .is_err()
    );
}
