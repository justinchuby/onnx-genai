//! One GGUF header wire grammar shared by framing and canonical indexing.
use std::io::{self, Read};

const MAGIC: &[u8; 4] = b"GGUF";
const REVERSED_MAGIC: &[u8; 4] = b"FUGG";

/// An exact, forward-only header source. Implementations admit/own storage
/// before reading, reject demands beyond the actual source length, and retain
/// the accumulated bytes for the subsequent canonical `gguf_index` call.
/// Framing never requests tensor payloads or alignment padding. An I/O error
/// preserves its source (including an embedded admission error).
pub trait GgufHeaderSource {
    fn read_exact_bytes(&mut self, length: usize) -> io::Result<&[u8]>;
    fn position(&self) -> usize;
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn exact<const N: usize>(source: &mut impl GgufHeaderSource) -> io::Result<[u8; N]> {
    let bytes = source.read_exact_bytes(N)?;
    bytes.try_into().map_err(|_| {
        invalid(format!(
            "GGUF header source returned {} bytes for a {N}-byte field; provide an exact reader",
            bytes.len()
        ))
    })
}
pub(super) fn u32(source: &mut impl GgufHeaderSource) -> io::Result<u32> {
    Ok(u32::from_le_bytes(exact(source)?))
}
pub(super) fn size(source: &mut impl GgufHeaderSource) -> io::Result<usize> {
    usize::try_from(u64::from_le_bytes(exact(source)?))
        .map_err(|_| invalid("GGUF size exceeds the host address space"))
}
pub(super) fn string(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in GGUF string".into())
}
fn skip_string(source: &mut impl GgufHeaderSource) -> io::Result<()> {
    let length = size(source)?;
    string(source.read_exact_bytes(length)?).map_err(invalid)?;
    Ok(())
}

/// Probe only the signature of a possibly unrelated file. Return the consumed
/// bytes for replay into the canonical scanner. A recognized signature,
/// including big-endian GGUF, does not imply a supported container.
pub fn read_gguf_signature(reader: &mut impl Read) -> io::Result<Option<[u8; 4]>> {
    let mut magic = [0; 4];
    match reader.read_exact(&mut magic) {
        Ok(()) => Ok(matches!(&magic, MAGIC | REVERSED_MAGIC).then_some(magic)),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn prefix(source: &mut impl GgufHeaderSource) -> io::Result<(usize, usize)> {
    match &exact::<4>(source)? {
        MAGIC => {}
        REVERSED_MAGIC => {
            return Err(invalid(
                "big-endian GGUF is unsupported; convert to little-endian first",
            ));
        }
        _ => return Err(invalid("invalid GGUF magic")),
    }
    let version = u32(source)?;
    if matches!(version.swap_bytes(), 2 | 3) {
        return Err(invalid(
            "big-endian GGUF is unsupported; convert to little-endian first",
        ));
    }
    if !matches!(version, 2 | 3) {
        return Err(invalid(format!(
            "unsupported GGUF version {version}; use little-endian v2 or v3"
        )));
    }
    Ok((size(source)?, size(source)?))
}
pub(super) fn validate_rank(rank: u32) -> io::Result<()> {
    if !(1..=4).contains(&rank) {
        return Err(invalid(format!(
            "invalid rank {rank}; GGUF tensor rank must be 1..=4"
        )));
    }
    Ok(())
}
pub(super) fn metadata(
    source: &mut impl GgufHeaderSource,
    kind: u32,
    allow_array: bool,
) -> io::Result<()> {
    if let Some(width) = scalar_width(kind) {
        source.read_exact_bytes(width)?;
    } else {
        match kind {
            8 => skip_string(source)?,
            9 if allow_array => {
                let element = u32(source)?;
                let count = size(source)?;
                if let Some(width) = scalar_width(element) {
                    source.read_exact_bytes(
                        count
                            .checked_mul(width)
                            .ok_or_else(|| invalid("GGUF metadata array size overflows"))?,
                    )?;
                } else if element == 8 {
                    for _ in 0..count {
                        metadata(source, element, false)?;
                    }
                } else {
                    return Err(invalid(format!(
                        "invalid GGUF array element type {element}"
                    )));
                }
            }
            _ => return Err(invalid(format!("invalid GGUF metadata type {kind}"))),
        }
    }
    Ok(())
}
pub(super) fn scalar_width(kind: u32) -> Option<usize> {
    Some(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// Collect one header in forward order. This is wire framing, not semantic
/// admission: pass the retained bytes and actual file length to `gguf_index`
/// to validate names, encodings, dimensions, alignment, ranges and overlaps.
pub fn scan_gguf_header(source: &mut impl GgufHeaderSource) -> io::Result<usize> {
    if source.position() != 0 {
        return Err(invalid(
            "GGUF header reader must begin at byte zero; reset the opened source before scanning",
        ));
    }
    let (tensors, properties) = prefix(source)?;
    for _ in 0..properties {
        skip_string(source)?;
        let kind = u32(source)?;
        metadata(source, kind, true)?;
    }
    for _ in 0..tensors {
        skip_string(source)?;
        let rank = u32(source)?;
        validate_rank(rank)?;
        for _ in 0..rank {
            size(source)?;
        }
        u32(source)?; // encoding: canonical indexing resolves its semantics.
        size(source)?; // relative data offset, never a payload read demand.
    }
    Ok(source.position())
}
