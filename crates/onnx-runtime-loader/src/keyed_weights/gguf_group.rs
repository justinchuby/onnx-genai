//! One complete GGUF backbone, preserving per-container tensor offsets.
use super::{GgufIndex, GgufMetadataValue as V, gguf};
use crate::LoaderError;
use std::collections::BTreeMap;

fn invalid(detail: impl std::fmt::Display) -> LoaderError {
    LoaderError::GraphBuild(format!(
        "GGUF source group: {detail}; supply one complete split set from the same model export, including split.no=0"
    ))
}
fn integer(value: Option<&V<'_>>, key: &str) -> Result<u64, LoaderError> {
    let n = match value {
        Some(V::Uint8(n)) => u64::from(*n),
        Some(V::Uint16(n)) => u64::from(*n),
        Some(V::Uint32(n)) => u64::from(*n),
        Some(V::Uint64(n)) => *n,
        Some(V::Int8(n)) if *n >= 0 => *n as u64,
        Some(V::Int16(n)) if *n >= 0 => *n as u64,
        Some(V::Int32(n)) if *n >= 0 => *n as u64,
        Some(V::Int64(n)) if *n >= 0 => *n as u64,
        _ => {
            return Err(invalid(format!(
                "{key} is missing or is not a nonnegative GGUF integer"
            )));
        }
    };
    Ok(n)
}
/// Canonical split declarations, independent of their legal integer wire widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufSplitInfo {
    pub number: usize,
    pub count: usize,
    pub tensors: u64,
}
pub fn gguf_split_info(index: &GgufIndex<'_>) -> Result<Option<GgufSplitInfo>, LoaderError> {
    split_metadata(&index.metadata)
}
pub(super) fn split_metadata(
    metadata: &BTreeMap<&str, V<'_>>,
) -> Result<Option<GgufSplitInfo>, LoaderError> {
    if !metadata.keys().any(|key| key.starts_with("split.")) {
        return Ok(None);
    }
    let number = usize::try_from(integer(metadata.get("split.no"), "split.no")?)
        .map_err(|_| invalid("split.no exceeds this host's index range"))?;
    let count = usize::try_from(integer(metadata.get("split.count"), "split.count")?)
        .map_err(|_| invalid("split.count exceeds this host's index range"))?;
    let tensors = integer(metadata.get("split.tensors.count"), "split.tensors.count")?;
    if count == 0 || number >= count {
        return Err(invalid(format!(
            "split.no={number} must be below nonzero split.count={count}"
        )));
    }
    Ok(Some(GgufSplitInfo {
        number,
        count,
        tensors,
    }))
}
/// Parse only the canonical five-digit GGUF split suffix. Result number is
/// zero-based, matching split.no; this never discovers or opens a pathname.
pub fn gguf_split_filename(name: &str) -> Option<(&str, usize, usize)> {
    let name = name.strip_suffix(".gguf")?;
    let (left, count) = name.rsplit_once("-of-")?;
    let (prefix, number) = left.rsplit_once('-')?;
    if prefix.is_empty()
        || number.len() != 5
        || count.len() != 5
        || !number
            .bytes()
            .chain(count.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let number: usize = number.parse().ok()?;
    let count: usize = count.parse().ok()?;
    if number == 0 || number > count {
        return None;
    }
    Some((prefix, number - 1, count))
}
fn same(a: V<'_>, b: V<'_>) -> Result<bool, LoaderError> {
    Ok(match (a, b) {
        (V::Uint8(a), V::Uint8(b)) => a == b,
        (V::Int8(a), V::Int8(b)) => a == b,
        (V::Uint16(a), V::Uint16(b)) => a == b,
        (V::Int16(a), V::Int16(b)) => a == b,
        (V::Uint32(a), V::Uint32(b)) => a == b,
        (V::Int32(a), V::Int32(b)) => a == b,
        (V::Uint64(a), V::Uint64(b)) => a == b,
        (V::Int64(a), V::Int64(b)) => a == b,
        (V::Float32(a), V::Float32(b)) => a.to_bits() == b.to_bits(),
        (V::Float64(a), V::Float64(b)) => a.to_bits() == b.to_bits(),
        (V::Bool(a), V::Bool(b)) => a == b,
        (V::String(a), V::String(b)) => a == b,
        (V::Array(a), V::Array(b)) => {
            if a.element_type() != b.element_type() || a.len() != b.len() {
                return Ok(false);
            }
            for (a, b) in a.iter().zip(b.iter()) {
                if !same(a?, b?)? {
                    return Ok(false);
                }
            }
            true
        }
        _ => false,
    })
}
/// Complete header prefix and actual opened-file length for one original
/// member. Header inspection alone never grants access to a tensor payload.
#[derive(Clone, Copy)]
pub struct GgufMemberHeader<'a> {
    pub prefix: &'a [u8],
    pub file_len: u64,
}
/// Header facts for a complete source group. Tensor offsets remain relative to
/// `tensor_sources[name]` (the caller's original member ordinal), never a
/// synthetic concatenated file. Metadata is exclusively split zero's facts.
pub struct GgufGroupIndex<'a> {
    pub index: GgufIndex<'a>,
    pub tensor_sources: BTreeMap<String, usize>,
    /// Original member ordinals in canonical split-number order.
    pub source_order: Vec<usize>,
    encoding: gguf::EncodingContext,
}
impl GgufGroupIndex<'_> {
    pub(crate) fn encoding_context(&self) -> gguf::EncodingContext {
        self.encoding
    }
}
/// Validate one complete source set. Relative member layouts are interpreted
/// only after canonical split-zero metadata resolves encoding and alignment.
pub fn gguf_group_index<'a>(
    members: Vec<GgufMemberHeader<'a>>,
) -> Result<GgufGroupIndex<'a>, LoaderError> {
    let layouts = members
        .into_iter()
        .enumerate()
        .map(|(ordinal, member)| {
            gguf::parse_member_layout(member.prefix, member.file_len)
                .map_err(|e| invalid(format!("member {ordinal} header: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    merge_members(layouts)
}
fn merge_members<'a>(
    members: Vec<gguf::ParsedMember<'a>>,
) -> Result<GgufGroupIndex<'a>, LoaderError> {
    if members.is_empty() {
        return Err(invalid("source set is empty"));
    }
    let split = members
        .iter()
        .any(|m| m.metadata.keys().any(|k| k.starts_with("split.")));
    if !split {
        if members.len() != 1 {
            return Err(invalid(
                "multiple unnumbered containers cannot define a backbone; declare split metadata instead of selecting the first file",
            ));
        }
        let member = members.into_iter().next().expect("nonempty checked");
        let encoding = member.own_encoding();
        let (entries, metadata) = gguf::finalize_member(member, encoding).map_err(invalid)?;
        let index = super::index_from_parts(entries, metadata);
        let tensor_sources = index.tensors.keys().map(|n| (n.clone(), 0)).collect();
        return Ok(GgufGroupIndex {
            index,
            tensor_sources,
            source_order: vec![0],
            encoding,
        });
    }
    let count = members.len();
    let mut sorted = BTreeMap::new();
    let mut total = None;
    for (ordinal, index) in members.into_iter().enumerate() {
        let info = split_metadata(&index.metadata)?.ok_or_else(|| {
            invalid(format!(
                "member {ordinal} lacks the group's split declarations"
            ))
        })?;
        let no = info.number;
        let declared = info.count;
        let tensors = info.tensors;
        if declared != count {
            return Err(invalid(format!(
                "member {ordinal} declares split.count={declared}, but {count} members were supplied"
            )));
        }
        if total.is_some_and(|n| n != tensors) {
            return Err(invalid("split.tensors.count differs between members"));
        }
        total = Some(tensors);
        if sorted.insert(no, (ordinal, index)).is_some() {
            return Err(invalid(format!("duplicate split.no={no}")));
        }
    }
    let (_, (zero_ordinal, zero)) = sorted.pop_first().expect("nonempty checked");
    let encoding = zero.own_encoding();
    let (entries, metadata) = gguf::finalize_member(zero, encoding).map_err(invalid)?;
    let mut index = super::index_from_parts(entries, metadata);
    // Unique in-range indices and count equality imply exactly 0..count-1.
    let mut source_order = vec![zero_ordinal];
    let mut tensor_sources = index
        .tensors
        .keys()
        .map(|n| (n.clone(), zero_ordinal))
        .collect::<BTreeMap<_, _>>();
    for (_, (ordinal, member)) in sorted {
        source_order.push(ordinal);
        for (&key, &value) in &member.metadata {
            if key.starts_with("split.") {
                continue;
            }
            let Some(authority) = index.metadata.get(key) else {
                return Err(invalid(format!(
                    "member {ordinal} introduces metadata {key:?} absent from split zero"
                )));
            };
            if !same(*authority, value)? {
                return Err(invalid(format!(
                    "member {ordinal} contradicts split-zero metadata {key:?}"
                )));
            }
        }
        let (entries, metadata) = gguf::finalize_member(member, encoding)
            .map_err(|e| invalid(format!("member {ordinal}: {e}")))?;
        let member = super::index_from_parts(entries, metadata);
        for (name, tensor) in member.tensors {
            if index.tensors.insert(name.clone(), tensor).is_some() {
                return Err(invalid(format!(
                    "tensor {name:?} occurs in more than one member"
                )));
            }
            tensor_sources.insert(name, ordinal);
        }
    }
    if Some(index.tensors.len() as u64) != total {
        return Err(invalid(format!(
            "actual unique tensor count {} differs from declared split.tensors.count={}",
            index.tensors.len(),
            total.unwrap_or(0)
        )));
    }
    Ok(GgufGroupIndex {
        index,
        tensor_sources,
        source_order,
        encoding,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    // Independent wire emitter: real v3 GGUF headers, aligned scalar payloads.
    pub(super) fn fixture(
        no: u16,
        count: u16,
        total: i32,
        tensor: Option<&str>,
        architecture: Option<&str>,
    ) -> Vec<u8> {
        fn string(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes())
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(u64::from(tensor.is_some()).to_le_bytes());
        b.extend((3u64 + u64::from(architecture.is_some())).to_le_bytes());
        for (key, kind, value) in [
            ("split.no", 2, no.to_le_bytes().to_vec()),
            ("split.count", 2, count.to_le_bytes().to_vec()),
            ("split.tensors.count", 5, total.to_le_bytes().to_vec()),
        ] {
            string(&mut b, key);
            b.extend((kind as u32).to_le_bytes());
            b.extend(value)
        }
        if let Some(architecture) = architecture {
            string(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            string(&mut b, architecture)
        }
        if let Some(name) = tensor {
            string(&mut b, name);
            b.extend(1u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(0u32.to_le_bytes());
            b.extend(0u64.to_le_bytes())
        }
        b.resize(b.len().next_multiple_of(32), 0);
        if tensor.is_some() {
            b.extend(2.5f32.to_le_bytes())
        }
        b
    }
    fn parse(bytes: &[Vec<u8>]) -> Result<GgufGroupIndex<'_>, LoaderError> {
        gguf_group_index(
            bytes
                .iter()
                .map(|b| GgufMemberHeader {
                    prefix: b,
                    file_len: b.len() as u64,
                })
                .collect(),
        )
    }
    #[test]
    fn gguf_group_metadata_only_zero_and_reordered_members_preserve_real_offsets() {
        let bytes = vec![
            fixture(2, 3, 2, Some("b"), None),
            fixture(0, 3, 2, None, Some("llama")),
            fixture(1, 3, 2, Some("a"), None),
        ];
        let group = parse(&bytes).unwrap();
        assert_eq!(group.source_order, [1, 2, 0]);
        assert_eq!(group.tensor_sources["a"], 2);
        assert_eq!(group.tensor_sources["b"], 0);
        assert_eq!(group.index.tensors.len(), 2);
        for name in ["a", "b"] {
            let t = &group.index.tensors[name].storage;
            let b = &bytes[group.tensor_sources[name]];
            assert_eq!(&b[t.offset..t.offset + t.bytes], &2.5f32.to_le_bytes())
        }
        assert!(matches!(
            group.index.metadata["general.architecture"],
            V::String("llama")
        ));
    }
    #[test]
    fn gguf_group_missing_duplicate_number_and_declared_total_reject_then_healthy() {
        for bytes in [
            vec![
                fixture(0, 3, 2, None, None),
                fixture(1, 3, 2, Some("a"), None),
            ],
            vec![
                fixture(0, 2, 1, None, None),
                fixture(0, 2, 1, Some("a"), None),
            ],
            vec![
                fixture(0, 2, 9, None, None),
                fixture(1, 2, 9, Some("a"), None),
            ],
            vec![
                fixture(0, 2, 1, None, None),
                fixture(1, 2, 2, Some("a"), None),
            ],
        ] {
            assert!(parse(&bytes).is_err())
        }
        assert!(
            parse(&[
                fixture(0, 2, 1, None, None),
                fixture(1, 2, 1, Some("a"), None)
            ])
            .is_ok()
        );
    }
    #[test]
    fn gguf_group_duplicate_tensor_and_conflicting_metadata_reject() {
        assert!(
            parse(&[
                fixture(0, 2, 2, Some("same"), None),
                fixture(1, 2, 2, Some("same"), None)
            ])
            .err()
            .unwrap()
            .to_string()
            .contains("same")
        );
        assert!(
            parse(&[
                fixture(0, 2, 1, None, Some("llama")),
                fixture(1, 2, 1, Some("a"), Some("other"))
            ])
            .is_err()
        );
        assert!(
            parse(&[
                fixture(0, 2, 1, None, None),
                fixture(1, 2, 1, Some("a"), Some("llama"))
            ])
            .is_err()
        );
        assert!(
            parse(&[
                fixture(0, 2, 1, None, Some("llama")),
                fixture(1, 2, 1, Some("a"), Some("llama"))
            ])
            .is_ok()
        );
    }
    #[test]
    fn gguf_group_integer_fields_accept_safe_wire_types_reject_bool_float_negative() {
        for v in [
            V::Uint8(3),
            V::Uint16(3),
            V::Uint32(3),
            V::Uint64(3),
            V::Int8(3),
            V::Int16(3),
            V::Int32(3),
            V::Int64(3),
        ] {
            assert_eq!(integer(Some(&v), "split.count").unwrap(), 3)
        }
        for v in [V::Bool(true), V::Float32(3.), V::Float64(3.), V::Int64(-1)] {
            assert!(integer(Some(&v), "split.count").is_err())
        }
        assert!(integer(None, "split.count").is_err());
        assert!(parse(&[fixture(0, 1, -1, None, None)]).is_err());
    }
}

#[cfg(test)]
mod split_name_tests {
    use super::*;
    #[test]
    fn gguf_split_filename_is_canonical_five_digit_not_tensor_file_guess() {
        assert_eq!(
            gguf_split_filename("model-Q4_K_M-00002-of-00003.gguf"),
            Some(("model-Q4_K_M", 1, 3))
        );
        for name in [
            "model.gguf",
            "model-2-of-3.gguf",
            "model-00000-of-00003.gguf",
            "model-00000-of-00000.gguf",
            "model-00001-of-00000.gguf",
            "model-00004-of-00003.gguf",
            "model-00001-of-00003.bin",
        ] {
            assert!(gguf_split_filename(name).is_none(), "{name}")
        }
    }
}

#[cfg(test)]
mod encoding_tests {
    use super::*;
    #[allow(dead_code)]
    mod wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/gguf_split_encoding.rs"
        ));
    }
    fn parse(bytes: &[Vec<u8>]) -> Result<GgufGroupIndex<'_>, LoaderError> {
        gguf_group_index(
            bytes
                .iter()
                .map(|b| GgufMemberHeader {
                    prefix: b,
                    file_len: b.len() as u64,
                })
                .collect(),
        )
    }
    #[test]
    fn quantized_split_metadata_zero_resolves_version_and_real_alignment_before_absolute_offsets() {
        for alignment in [32usize, 64, 128] {
            let bytes = wire::group(alignment);
            let order = [2usize, 0, 1];
            let group = gguf_group_index(
                order
                    .iter()
                    .map(|&i| GgufMemberHeader {
                        prefix: &bytes[i],
                        file_len: bytes[i].len() as u64,
                    })
                    .collect(),
            )
            .unwrap();
            assert_eq!(group.source_order, [1, 2, 0]);
            assert_eq!(group.index.tensors.len(), 2);
            for (name, no) in [("a", 1usize), ("b", 2)] {
                assert!(
                    crate::gguf_index(&bytes[no], bytes[no].len() as u64).is_err(),
                    "standalone missingversion remains refused"
                );
                assert!(crate::gguf_views(&bytes[no]).is_err());
                let t = &group.index.tensors[name];
                assert_eq!(t.packed_format, Some("gguf:q8_0"));
                assert_eq!(t.decoded_shape.as_deref(), Some(&[1, 32][..]));
                assert_eq!(t.storage.offset % alignment, 0);
                assert_eq!(t.storage.bytes, 34);
                assert_eq!(
                    &bytes[no][t.storage.offset..t.storage.offset + t.storage.bytes],
                    wire::payload(no as u16)
                );
                // This independently authored header is147bytes:32 and64
                // would produce160/192 bases. Context must use the actual one.
                if alignment == 64 {
                    assert_eq!(t.storage.offset, 192);
                    assert_ne!(t.storage.offset, 160);
                }
            }
            assert_eq!(group.tensor_sources["a"], 2);
            assert_eq!(group.tensor_sources["b"], 0);
            assert!(matches!(
                group.index.metadata.get("general.quantization_version"),
                Some(V::Uint32(2))
            ));
            assert!(
                !crate::gguf_index(&bytes[0], bytes[0].len() as u64)
                    .unwrap()
                    .tensors
                    .contains_key("a")
            );
        }
    }
    #[test]
    fn quantized_group_requires_actual_zero_authority_and_rejects_member_contradictions_then_retries()
     {
        let good = wire::group(64);
        let mut invalid = Vec::new();
        invalid.push(vec![good[1].clone(), good[2].clone()]);
        invalid.push(vec![good[0].clone(), good[1].clone()]);
        invalid.push(vec![good[0].clone(), good[1].clone(), good[1].clone()]);
        for version in [None, Some(1)] {
            invalid.push(vec![
                wire::member(0, 3, 2, None, version, Some(64), 64),
                good[1].clone(),
                good[2].clone(),
            ]);
        }
        invalid.push(vec![
            good[0].clone(),
            wire::member(1, 3, 2, Some("a"), Some(1), None, 64),
            good[2].clone(),
        ]);
        invalid.push(vec![
            good[0].clone(),
            wire::member(1, 3, 2, Some("a"), None, Some(32), 64),
            good[2].clone(),
        ]);
        invalid.push(vec![
            good[0].clone(),
            good[1].clone(),
            wire::member(2, 3, 2, Some("a"), None, None, 64),
        ]);
        invalid.push(vec![
            good[0].clone(),
            good[1].clone(),
            wire::member(2, 3, 3, Some("b"), None, None, 64),
        ]);
        for bytes in invalid {
            assert!(parse(&bytes).is_err());
            assert!(parse(&good).is_ok());
        }
        let mut short = good.clone();
        short[1].pop();
        assert!(parse(&short).is_err());
        assert!(parse(&good).is_ok());
        for version in [None, Some(1)] {
            let bytes = wire::member(0, 1, 1, Some("w"), version, None, 32);
            assert!(crate::gguf_index(&bytes, bytes.len() as u64).is_err());
            assert!(crate::gguf_views(&bytes).is_err());
            assert!(
                parse(&[bytes]).is_err(),
                "singleton cannot mint missingversion group authority"
            );
        }
    }
    #[test]
    fn group_quantization_and_alignment_metadata_require_original_uint32_wire_types() {
        for key in ["general.quantization_version", "general.alignment"] {
            let mut facts = wire::split(0, 1, 0);
            facts.push((key.into(), 10, 2u64.to_le_bytes().to_vec()));
            let bytes = wire::container(&facts, &[], 32);
            let error = parse(&[bytes]).err().unwrap();
            assert!(error.to_string().contains("must be UINT32"), "{error}");
        }
    }
}
