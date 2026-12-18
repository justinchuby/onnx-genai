//! The borrowed inspection API must retain the canonical keyed-loader validation.
use nxrt_loader::{safetensors_header_end, safetensors_views};
fn container(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(payload);
    bytes
}
#[test]
fn validated_views_borrow_the_original_payload_and_preserve_shape_dtype() {
    let header = r#"{"factor":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#;
    let values = [1_f32.to_le_bytes(), 2_f32.to_le_bytes()].concat();
    let bytes = container(header, &values);
    let views = safetensors_views(&bytes).unwrap();
    let view = &views["factor"];
    assert_eq!(view.dtype, nxrt_ir::DataType::Float32);
    assert_eq!(view.shape, [1, 2]);
    assert_eq!(view.data, values);
    assert_eq!(view.data.as_ptr(), bytes[8 + header.len()..].as_ptr());
}
#[test]
fn inspection_rejects_duplicate_names_ranges_and_unindexed_payload() {
    for (header, payload) in [
        (
            r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
            &[][..],
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
            &[0_u8; 5][..],
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
            &[0_u8; 4][..],
        ),
    ] {
        assert!(
            safetensors_views(&container(header, payload)).is_err(),
            "{header}"
        );
    }
}

#[test]
fn header_only_index_matches_real_views_without_requiring_or_allocating_payload() {
    use nxrt_loader::safetensors_index;
    let header = r#"{"a":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},"empty":{"dtype":"F32","shape":[0],"data_offsets":[8,8]}}"#;
    let values = [1_f32.to_le_bytes(), 2_f32.to_le_bytes()].concat();
    let complete = container(header, &values);
    let prefix_and_header = &complete[..8 + header.len()];
    assert_eq!(
        safetensors_header_end(&complete[..8]).unwrap(),
        prefix_and_header.len()
    );
    let index = safetensors_index(prefix_and_header, complete.len() as u64).unwrap();
    let views = safetensors_views(&complete).unwrap();
    for (name, metadata) in &index {
        let view = &views[name];
        assert_eq!(metadata.dtype, view.dtype);
        assert_eq!(metadata.shape, view.shape);
        assert_eq!(metadata.bytes, view.data.len());
        assert_eq!(
            &complete[metadata.offset..metadata.offset + metadata.bytes],
            view.data
        );
    }
    // A real large tensor can be inventoried from a tiny header. This function
    // sees no payload allocation, rather than constructing fake zero data.
    let large = r#"{"factor":{"dtype":"F32","shape":[1073741824],"data_offsets":[0,4294967296]}}"#;
    let prefix = container(large, &[]);
    let index = safetensors_index(&prefix, prefix.len() as u64 + 4294967296);
    if usize::BITS >= 64 {
        assert_eq!(
            u64::try_from(index.unwrap()["factor"].bytes).unwrap(),
            4294967296
        );
    } else {
        assert!(
            index.is_err(),
            "a 32-bit Host must refuse unaddressable file offsets"
        );
    }
    assert_eq!(prefix.len(), large.len() + 8);
}

#[test]
fn header_only_index_reuses_strict_duplicate_range_dtype_and_length_validation() {
    use nxrt_loader::safetensors_index;
    for (header, payload_len) in [
        (
            r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
            0_u64,
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
            5,
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}"#,
            8,
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            3,
        ),
        (
            r#"{"a":{"dtype":"made-up","shape":[1],"data_offsets":[0,4]}}"#,
            4,
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
            4,
        ),
    ] {
        let prefix = container(header, &[]);
        assert!(
            safetensors_index(&prefix, prefix.len() as u64 + payload_len).is_err(),
            "{header}"
        );
    }
    let valid = container(r#"{}"#, &[]);
    assert!(safetensors_index(&valid, (valid.len() - 1) as u64).is_err());
    assert!(safetensors_index(&valid[..valid.len() - 1], valid.len() as u64).is_err());
    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(safetensors_index(&trailing, trailing.len() as u64).is_err());
    let excessive = 100_000_001_u64.to_le_bytes();
    assert!(
        safetensors_header_end(&excessive)
            .unwrap_err()
            .to_string()
            .contains("100 MB format limit")
    );
    assert!(
        safetensors_index(&excessive, u64::MAX)
            .unwrap_err()
            .to_string()
            .contains("100 MB format limit")
    );
}
