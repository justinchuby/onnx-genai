use onnx_runtime_loader::{GgufMetadataValue as V, GgufScalarType, gguf_index, gguf_views};
mod wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
    ));
}
fn header(facts: &[wire::Fact]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend((facts.len() as u64).to_le_bytes());
    for (key, kind, value) in facts {
        bytes.extend(wire::string(key));
        bytes.extend(kind.to_le_bytes());
        bytes.extend(value);
    }
    bytes
}
fn scalar_vectors() -> Vec<(u32, Vec<u8>)> {
    vec![
        (0, vec![u8::MAX]),
        (1, (-17i8).to_le_bytes().to_vec()),
        (2, 0xfedcu16.to_le_bytes().to_vec()),
        (3, (-12345i16).to_le_bytes().to_vec()),
        (4, 0xfedc_ba98u32.to_le_bytes().to_vec()),
        (5, (-123_456i32).to_le_bytes().to_vec()),
        (6, 0x8000_0000u32.to_le_bytes().to_vec()),
        (7, vec![1]),
        (8, wire::string("borrowed α💡")),
        (10, u64::MAX.to_le_bytes().to_vec()),
        (11, i64::MIN.to_le_bytes().to_vec()),
        (12, 0x7ff8_dead_beef_1234u64.to_le_bytes().to_vec()),
    ]
}
fn wire_value(v: V<'_>) -> Vec<u8> {
    match v {
        V::Uint8(v) => v.to_le_bytes().to_vec(),
        V::Int8(v) => v.to_le_bytes().to_vec(),
        V::Uint16(v) => v.to_le_bytes().to_vec(),
        V::Int16(v) => v.to_le_bytes().to_vec(),
        V::Uint32(v) => v.to_le_bytes().to_vec(),
        V::Int32(v) => v.to_le_bytes().to_vec(),
        V::Float32(v) => v.to_bits().to_le_bytes().to_vec(),
        V::Bool(v) => vec![u8::from(v)],
        V::String(v) => wire::string(v),
        V::Uint64(v) => v.to_le_bytes().to_vec(),
        V::Int64(v) => v.to_le_bytes().to_vec(),
        V::Float64(v) => v.to_bits().to_le_bytes().to_vec(),
        V::Array(_) => panic!("expected scalar"),
    }
}
#[test]
fn gguf_metadata_retains_all_scalar_wire_types_and_source_borrowing() {
    let vectors = scalar_vectors();
    let mut facts: Vec<_> = vectors
        .iter()
        .map(|(kind, data)| (format!("fact.{kind}"), *kind, data.clone()))
        .collect();
    facts.extend([
        (
            "general.architecture".into(),
            8,
            wire::string("registry-defined"),
        ),
        (
            "tokenizer.ggml.model".into(),
            8,
            wire::string("test-tokenizer"),
        ),
        ("fact.false".into(), 7, vec![0]),
    ]);
    let bytes = header(&facts);
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let views = gguf_views(&bytes).unwrap();
    assert_eq!(index.metadata.len(), facts.len());
    assert_eq!(views.metadata.len(), facts.len());
    for (key, kind, expected) in &facts {
        for value in [index.metadata[key.as_str()], views.metadata[key.as_str()]] {
            assert_eq!(value.wire_type(), *kind, "{key}");
            assert_eq!(wire_value(value), *expected, "{key}");
            if let V::String(text) = value {
                assert!(bytes.as_ptr_range().contains(&text.as_ptr()));
            }
        }
    }
    assert!(matches!(index.metadata["fact.false"], V::Bool(false)));
}
#[test]
fn gguf_metadata_arrays_retain_types_order_empty_arrays_and_borrowed_strings() {
    for (kind, data) in scalar_vectors() {
        let mut encoded = kind.to_le_bytes().to_vec();
        encoded.extend(2u64.to_le_bytes());
        encoded.extend(&data);
        encoded.extend(&data);
        let mut empty = kind.to_le_bytes().to_vec();
        empty.extend(0u64.to_le_bytes());
        let bytes = header(&[("items".into(), 9, encoded), ("empty".into(), 9, empty)]);
        for metadata in [
            gguf_index(&bytes, bytes.len() as u64).unwrap().metadata,
            gguf_views(&bytes).unwrap().metadata,
        ] {
            let V::Array(array) = metadata["items"] else {
                panic!("array")
            };
            assert_eq!(array.len(), 2);
            assert!(!array.is_empty());
            assert_eq!(array.element_type().wire_type(), kind);
            let elements: Vec<_> = array.iter().map(Result::unwrap).collect();
            assert_eq!(elements.len(), 2);
            for value in elements {
                assert_eq!(wire_value(value), data);
                if let V::String(text) = value {
                    assert!(bytes.as_ptr_range().contains(&text.as_ptr()));
                }
            }
            let V::Array(empty) = metadata["empty"] else {
                panic!("empty array")
            };
            assert_eq!(empty.len(), 0);
            assert!(empty.is_empty());
            assert_eq!(empty.element_type(), array.element_type());
            assert!(empty.iter().next().is_none());
            assert!(!format!("{array:?}").contains("borrowed α💡"));
        }
    }
    let mut strings = 8u32.to_le_bytes().to_vec();
    strings.extend(3u64.to_le_bytes());
    for text in ["", "é", "𐐷"] {
        strings.extend(wire::string(text));
    }
    let bytes = header(&[("tokenizer.ggml.tokens".into(), 9, strings)]);
    let views = gguf_views(&bytes).unwrap();
    let V::Array(tokens) = views.metadata["tokenizer.ggml.tokens"] else {
        panic!("tokens")
    };
    assert_eq!(tokens.element_type(), GgufScalarType::String);
    let tokens: Vec<_> = tokens
        .iter()
        .map(|v| match v.unwrap() {
            V::String(v) => v,
            _ => panic!("string"),
        })
        .collect();
    assert_eq!(tokens, ["", "é", "𐐷"]);
}
#[test]
fn gguf_metadata_rejects_invalid_types_booleans_utf8_counts_and_truncation() {
    let array = |kind: u32, count: u64, payload: &[u8]| {
        let mut value = kind.to_le_bytes().to_vec();
        value.extend(count.to_le_bytes());
        value.extend(payload);
        value
    };
    let mut invalid_utf8 = 1u64.to_le_bytes().to_vec();
    invalid_utf8.push(0xff);
    for (kind, value, expected) in [
        (7, vec![2], "BOOL"),
        (9, array(7, 3, &[0, 1, 2]), "array element 2"),
        (13, vec![], "type 13"),
        (9, array(9, 0, &[]), "nested arrays"),
        (9, array(13, 0, &[]), "type 13"),
        (8, invalid_utf8.clone(), "UTF-8"),
        (9, array(8, 1, &invalid_utf8), "UTF-8"),
        (
            9,
            array(10, u64::MAX, &[]),
            if usize::try_from(u64::MAX).is_ok() {
                "overflows"
            } else {
                "host address space"
            },
        ),
    ] {
        let bytes = header(&[("model.fact".into(), kind, value)]);
        for error in [
            gguf_views(&bytes).err().unwrap().to_string(),
            gguf_index(&bytes, bytes.len() as u64)
                .err()
                .unwrap()
                .to_string(),
        ] {
            assert!(
                error.contains("model.fact") && error.contains(expected),
                "{error}"
            );
        }
    }
    let bytes = header(&[(
        "model.fact".into(),
        9,
        array(
            8,
            3,
            &[
                wire::string("first"),
                wire::string(""),
                wire::string("last"),
            ]
            .concat(),
        ),
    )]);
    for end in 0..bytes.len() {
        assert!(
            gguf_views(&bytes[..end]).is_err(),
            "views accepted truncated {end}"
        );
        assert!(
            gguf_index(&bytes[..end], bytes.len() as u64).is_err(),
            "index accepted truncated {end}"
        );
    }
    assert!(gguf_views(&bytes).is_ok());
    let duplicate = header(&[
        ("same".into(), 0, vec![1]),
        ("same".into(), 8, wire::string("later")),
    ]);
    let error = gguf_views(&duplicate).err().unwrap().to_string();
    assert!(
        error.contains("same") && error.contains("repeated"),
        "{error}"
    );
}
#[test]
fn gguf_metadata_preserves_alignment_and_quantization_facts_alongside_tensor_ranges() {
    let facts = vec![
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
        (
            "general.quantization_version".into(),
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        ("model.layers".into(), 4, 17u32.to_le_bytes().to_vec()),
    ];
    let bytes = wire::container(
        &facts,
        &[("tensor".into(), 0, vec![1], 7f32.to_le_bytes().to_vec())],
    );
    let views = gguf_views(&bytes).unwrap();
    assert!(matches!(views.metadata["general.alignment"], V::Uint32(32)));
    assert!(matches!(
        views.metadata["general.quantization_version"],
        V::Uint32(2)
    ));
    assert!(matches!(views.metadata["model.layers"], V::Uint32(17)));
    assert_eq!(views.tensors["tensor"].data, &7f32.to_le_bytes());
    for (name, value) in [
        ("general.alignment", 8u32),
        ("general.quantization_version", 8),
    ] {
        let bytes = header(&[(name.into(), value, wire::string("wrong type"))]);
        let error = gguf_views(&bytes).err().unwrap().to_string();
        assert!(
            error.contains(name) && error.contains("must be UINT32"),
            "{error}"
        );
    }
}

#[test]
fn gguf_rejects_nul_in_identifiers_but_preserves_string_values() {
    for name in ["bad\0name", "\0"] {
        let metadata = header(&[(name.into(), 8, wire::string("value"))]);
        let tensor = wire::container(
            &[],
            &[(name.into(), 0, vec![1], 1f32.to_le_bytes().to_vec())],
        );
        for (bytes, role) in [(&metadata, "metadata key"), (&tensor, "tensor name")] {
            for error in [
                gguf_index(bytes, bytes.len() as u64)
                    .err()
                    .unwrap()
                    .to_string(),
                gguf_views(bytes).err().unwrap().to_string(),
            ] {
                assert!(error.contains("NUL") && error.contains(role), "{error}");
            }
        }
    }
    let bytes = header(&[("value.nul".into(), 8, wire::string("left\0right"))]);
    assert!(matches!(
        gguf_index(&bytes, bytes.len() as u64).unwrap().metadata["value.nul"],
        V::String("left\0right")
    ));
    assert!(matches!(
        gguf_views(&bytes).unwrap().metadata["value.nul"],
        V::String("left\0right")
    ));
}
