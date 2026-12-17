//! Shared test data loader; every original reference record is retained.
pub fn load() -> serde_json::Value {
    let mut reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/byte-bpe-token-events-reference.json"
    ))
    .unwrap();
    let parts = [
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-00.json"),
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-01.json"),
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-02.json"),
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-03.json"),
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-04.json"),
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-05.json"),
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-06.json"),
        include_str!("../../tests/fixtures/byte-bpe-token-events-part-07.json"),
    ];
    assert_eq!(
        reference["reference_part_count"].as_u64().unwrap() as usize,
        parts.len()
    );
    for source in parts {
        let mut part: serde_json::Value = serde_json::from_str(source).unwrap();
        for key in ["attributes", "encode", "decode"] {
            reference[key]
                .as_array_mut()
                .unwrap()
                .append(part[key].as_array_mut().unwrap());
        }
    }
    for key in ["attributes", "encode", "decode"] {
        assert_eq!(
            reference[key].as_array().unwrap().len(),
            reference["counts"][key].as_u64().unwrap() as usize
        );
    }
    reference
}
