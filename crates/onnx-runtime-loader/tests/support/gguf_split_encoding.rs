// Independent test-only GGUF wire emitter with actual shared data alignment.
pub type Fact = (String, u32, Vec<u8>);
pub type Tensor = (String, u32, Vec<u64>, Vec<u8>);
pub fn string(value: &str) -> Vec<u8> {
    let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
    bytes.extend(value.as_bytes());
    bytes
}
pub fn container(facts: &[Fact], tensors: &[Tensor], alignment: usize) -> Vec<u8> {
    assert!(alignment.is_power_of_two());
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend((facts.len() as u64).to_le_bytes());
    for (key, kind, value) in facts {
        bytes.extend(string(key));
        bytes.extend(kind.to_le_bytes());
        bytes.extend(value);
    }
    let mut payload = Vec::new();
    for (name, kind, shape, data) in tensors {
        payload.resize(payload.len().next_multiple_of(alignment), 0);
        bytes.extend(string(name));
        bytes.extend((shape.len() as u32).to_le_bytes());
        for dim in shape.iter().rev() {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend((payload.len() as u64).to_le_bytes());
        payload.extend(data);
    }
    bytes.resize(bytes.len().next_multiple_of(alignment), 0);
    bytes.extend(payload);
    bytes
}
pub fn split(number: u16, count: u16, total: i32) -> Vec<Fact> {
    vec![
        ("split.no".into(), 2, number.to_le_bytes().to_vec()),
        ("split.count".into(), 2, count.to_le_bytes().to_vec()),
        (
            "split.tensors.count".into(),
            5,
            total.to_le_bytes().to_vec(),
        ),
    ]
}
pub fn payload(no: u16) -> Vec<u8> {
    let mut bytes = vec![0x00, 0x3c]; // actual finite f16 scale1, then32 signed Q8_0 lanes
    bytes.extend((0..32).map(|i| ((i as i16 * 7 + no as i16 * 3) % 31 - 15) as i8 as u8));
    bytes
}
pub fn member(
    no: u16,
    count: u16,
    total: i32,
    name: Option<&str>,
    version: Option<u32>,
    alignment: Option<u32>,
    physical_alignment: usize,
) -> Vec<u8> {
    let mut facts = split(no, count, total);
    if let Some(v) = version {
        facts.push((
            "general.quantization_version".into(),
            4,
            v.to_le_bytes().to_vec(),
        ));
    }
    if let Some(v) = alignment {
        facts.push(("general.alignment".into(), 4, v.to_le_bytes().to_vec()));
    }
    let tensors = name
        .map(|name| (name.into(), 8, vec![1, 32], payload(no)))
        .into_iter()
        .collect::<Vec<_>>();
    container(&facts, &tensors, physical_alignment)
}
pub fn group(alignment: usize) -> [Vec<u8>; 3] {
    [
        member(0, 3, 2, None, Some(2), Some(alignment as u32), alignment),
        member(1, 3, 2, Some("a"), None, None, alignment),
        member(2, 3, 2, Some("b"), None, None, alignment),
    ]
}
