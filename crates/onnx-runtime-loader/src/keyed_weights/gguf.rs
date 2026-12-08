use super::{Entries, Entry, GgufMetadataValue, byte_len};
use onnx_runtime_ir::DataType;
use std::collections::BTreeMap;
pub(super) mod header;
pub(super) mod metadata;

/// Resolved wire interpretation, not authority to map any external source.
/// Only an admitted complete group can turn it into a keyed-source proof.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EncodingContext {
    alignment: usize,
    quantization_version: Option<u32>,
}
pub(super) struct ParsedMember<'a> {
    pub(super) metadata: BTreeMap<&'a str, GgufMetadataValue<'a>>,
    entries: Entries,
    header_bytes: usize,
    file_len: usize,
    declared_alignment: Option<usize>,
    own_encoding: EncodingContext,
}
impl ParsedMember<'_> {
    pub(super) fn own_encoding(&self) -> EncodingContext {
        self.own_encoding
    }
}

struct Reader<'a> {
    rest: &'a [u8],
    length: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, rest) = self
            .rest
            .split_at_checked(n)
            .ok_or("truncated GGUF header")?;
        self.rest = rest;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, String> {
        header::u32(self).map_err(|error| error.to_string())
    }
    fn size(&mut self) -> Result<usize, String> {
        header::size(self).map_err(|error| error.to_string())
    }
    fn string(&mut self) -> Result<&'a str, String> {
        let length = self.size()?;
        header::string(self.take(length)?)
    }
}
impl header::GgufHeaderSource for Reader<'_> {
    fn read_exact_bytes(&mut self, length: usize) -> std::io::Result<&[u8]> {
        self.take(length)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    }
    fn position(&self) -> usize {
        self.length - self.rest.len()
    }
}

pub(super) fn parse(data: &[u8]) -> Result<Entries, String> {
    parse_with_metadata(data).map(|(entries, _)| entries)
}
pub(super) fn parse_with_metadata(
    data: &[u8],
) -> Result<(Entries, BTreeMap<&str, GgufMetadataValue<'_>>), String> {
    index_with_metadata(data, data.len() as u64)
}

/// The caller supplies a complete header and the actual opened-file length.
/// Header parsing and payload-range validation are shared with full views;
/// source length never authorizes a payload allocation or an unchecked read.
pub(super) fn index_with_metadata(
    data: &[u8],
    file_len: u64,
) -> Result<(Entries, BTreeMap<&str, GgufMetadataValue<'_>>), String> {
    let member = parse_member_layout(data, file_len)?;
    let encoding = member.own_encoding();
    finalize_member(member, encoding)
}
/// Private relative layout. No standalone encoding or absolute-offset
/// capability is returned before complete group metadata authority is known.
pub(super) fn parse_member_layout(data: &[u8], file_len: u64) -> Result<ParsedMember<'_>, String> {
    let file_len = usize::try_from(file_len)
        .map_err(|_| "GGUF source length exceeds the host address space")?;
    if data.len() > file_len {
        return Err("GGUF supplied header exceeds the actual opened-file length".into());
    }
    let mut facts = BTreeMap::new();
    let mut reader = Reader {
        rest: data,
        length: data.len(),
    };
    let (tensors, metadata) = header::prefix(&mut reader).map_err(|error| error.to_string())?;
    let mut alignment = None;
    let mut quantization_version = None;
    for _ in 0..metadata {
        let key = reader.string()?;
        reject_nul_name(key, "metadata key")?;
        if key.is_empty() || facts.contains_key(key) {
            return Err(format!("empty or repeated GGUF metadata key {key:?}"));
        }
        let kind = reader.u32()?;
        if matches!(key, "general.alignment" | "general.quantization_version") && kind != 4 {
            return Err(format!("GGUF {key} must be UINT32"));
        }
        let value = reader
            .value(kind)
            .map_err(|error| format!("GGUF metadata {key:?} (wire type {kind}): {error}"))?;
        if let GgufMetadataValue::Uint32(value) = value {
            if key == "general.alignment" {
                let value = value as usize;
                if !value.is_power_of_two() {
                    return Err(format!(
                        "GGUF general.alignment {value} is not a power of two"
                    ));
                }
                alignment = Some(value);
            } else if key == "general.quantization_version" {
                quantization_version = Some(value);
            }
        }
        facts.insert(key, value);
    }
    let mut entries = Entries::new();
    for _ in 0..tensors {
        let key = reader.string()?;
        let rank = reader.u32()?;
        header::validate_rank(rank)
            .map_err(|_| format!("GGUF tensor {key:?} has invalid rank {rank}"))?;
        let mut dims = (0..rank)
            .map(|_| reader.size())
            .collect::<Result<Vec<_>, _>>()?;
        dims.reverse(); // GGML's first dimension is the contiguous axis.
        let encoding = reader.u32()?;
        let offset = reader.size()?;
        let (dtype, packed_format, len, decoded_dims) = if let Some((
            format,
            block_elements,
            block_bytes,
        )) = packed_layout(encoding)
        {
            let (&row, outer) = dims.split_last().unwrap();
            if row % block_elements != 0 {
                return Err(format!(
                    "GGUF tensor {key:?}: contiguous dimension {row} is not divisible by the {format} block size {block_elements}"
                ));
            }
            let len = if dims.contains(&0) {
                0
            } else {
                outer
                    .iter()
                    .try_fold(block_bytes, |bytes, &dim| bytes.checked_mul(dim))
                    .and_then(|bytes| bytes.checked_mul(row / block_elements))
                    .ok_or_else(|| format!("GGUF tensor {key:?}: packed tensor size overflows"))?
            };
            let decoded_dims = std::mem::replace(&mut dims, vec![len]);
            (DataType::Uint8, Some(format), len, Some(decoded_dims))
        } else {
            let dtype = match encoding {
                0 => DataType::Float32,
                1 => DataType::Float16,
                24 => DataType::Int8,
                25 => DataType::Int16,
                26 => DataType::Int32,
                27 => DataType::Int64,
                28 => DataType::Float64,
                30 => DataType::BFloat16,
                43 => DataType::Float8E4M3FN,
                _ => {
                    return Err(format!(
                        "GGUF tensor {key:?} uses unsupported GGML type {encoding}"
                    ));
                }
            };
            let len = byte_len(dtype, &dims).map_err(|e| format!("GGUF tensor {key:?}: {e}"))?;
            (dtype, None, len, None)
        };
        insert(
            &mut entries,
            key,
            Entry {
                dtype,
                packed_format,
                decoded_dims,
                dims,
                offset,
                len,
            },
        )?;
    }
    let header_bytes = data.len() - reader.rest.len();

    // GGML type IDs and the ONNX DequantizePacked opset-29 (elements, bytes)
    // contract. The importer takes the exact span and never decodes these blocks.
    fn packed_layout(kind: u32) -> Option<(&'static str, usize, usize)> {
        Some(match kind {
            2 => ("gguf:q4_0", 32, 18),
            3 => ("gguf:q4_1", 32, 20),
            6 => ("gguf:q5_0", 32, 22),
            7 => ("gguf:q5_1", 32, 24),
            8 => ("gguf:q8_0", 32, 34),
            9 => ("gguf:q8_1", 32, 36),
            10 => ("gguf:q2_k", 256, 84),
            11 => ("gguf:q3_k", 256, 110),
            12 => ("gguf:q4_k", 256, 144),
            13 => ("gguf:q5_k", 256, 176),
            14 => ("gguf:q6_k", 256, 210),
            15 => ("gguf:q8_k", 256, 292),
            16 => ("gguf:iq2_xxs", 256, 66),
            17 => ("gguf:iq2_xs", 256, 74),
            18 => ("gguf:iq3_xxs", 256, 98),
            19 => ("gguf:iq1_s", 256, 50),
            20 => ("gguf:iq4_nl", 32, 18),
            21 => ("gguf:iq3_s", 256, 110),
            22 => ("gguf:iq2_s", 256, 82),
            23 => ("gguf:iq4_xs", 256, 136),
            29 => ("gguf:iq1_m", 256, 56),
            34 => ("gguf:tq1_0", 256, 54),
            35 => ("gguf:tq2_0", 256, 66),
            39 => ("gguf:mxfp4", 32, 17),
            40 => ("gguf:nvfp4", 64, 36),
            41 => ("gguf:q1_0", 128, 18),
            42 => ("gguf:q2_0", 64, 18),
            _ => return None,
        })
    }
    Ok(ParsedMember {
        metadata: facts,
        entries,
        header_bytes,
        file_len,
        declared_alignment: alignment,
        own_encoding: EncodingContext {
            alignment: alignment.unwrap_or(32),
            quantization_version,
        },
    })
}
/// Resolve absolute extents once using the actual local/group encoding. No
/// bytes or metadata entries are modified to invent a per-member declaration.
pub(super) fn finalize_member<'a>(
    mut member: ParsedMember<'a>,
    encoding: EncodingContext,
) -> Result<(Entries, BTreeMap<&'a str, GgufMetadataValue<'a>>), String> {
    if member
        .declared_alignment
        .is_some_and(|n| n != encoding.alignment)
    {
        return Err(format!(
            "GGUF member general.alignment {:?} contradicts complete-group alignment {}; restore the same original export",
            member.declared_alignment, encoding.alignment
        ));
    }
    if member.own_encoding.quantization_version.is_some()
        && member.own_encoding.quantization_version != encoding.quantization_version
    {
        return Err(format!(
            "GGUF member general.quantization_version {:?} contradicts complete-group version {:?}; restore the same original export",
            member.own_encoding.quantization_version, encoding.quantization_version
        ));
    }
    for (key, entry) in &member.entries {
        if let Some(format) = entry.packed_format
            && encoding.quantization_version != Some(2)
        {
            return Err(format!(
                "GGUF tensor {key:?} uses {format} but general.quantization_version is {:?}; supply a version-2 quantized GGUF",
                encoding.quantization_version
            ));
        }
    }
    if !member.entries.is_empty() {
        let base = member
            .header_bytes
            .checked_next_multiple_of(encoding.alignment)
            .ok_or("GGUF data alignment overflows")?;
        let mut ordered: Vec<_> = member.entries.iter_mut().collect();
        ordered.sort_unstable_by_key(|(_, entry)| entry.offset);
        let mut end = base;
        for (key, entry) in ordered {
            if entry.offset % encoding.alignment != 0 {
                return Err(format!(
                    "GGUF tensor {key:?} offset {} is not aligned to {}",
                    entry.offset, encoding.alignment
                ));
            }
            entry.offset = base
                .checked_add(entry.offset)
                .ok_or("GGUF tensor offset overflows")?;
            if (entry.len != 0 && entry.offset < end)
                || entry
                    .offset
                    .checked_add(entry.len)
                    .is_none_or(|n| n > member.file_len)
            {
                return Err(format!(
                    "GGUF tensor {key:?} overlaps or extends beyond the file"
                ));
            }
            if entry.len != 0 {
                end = entry.offset + entry.len;
            }
        }
    }
    Ok((member.entries, member.metadata))
}
pub(super) fn parse_group_member(
    data: &[u8],
    encoding: EncodingContext,
) -> Result<Entries, String> {
    finalize_member(parse_member_layout(data, data.len() as u64)?, encoding)
        .map(|(entries, _)| entries)
}

fn reject_nul_name(name: &str, role: &str) -> Result<(), String> {
    if name.as_bytes().contains(&0) {
        return Err(format!(
            "GGUF {role} {name:?} contains a NUL byte; remove embedded NUL bytes from container identifiers"
        ));
    }
    Ok(())
}

fn insert(entries: &mut Entries, key: &str, entry: Entry) -> Result<(), String> {
    reject_nul_name(key, "tensor name")?;
    if key.is_empty() || entries.insert(key.to_owned(), entry).is_some() {
        return Err(format!("empty or repeated GGUF tensor name {key:?}"));
    }
    Ok(())
}
