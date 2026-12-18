//! Header-only inspection of a declared GGUF source group, without path access.
use crate::{ModelIoError, Result};
use nxrt_loader::{
    GgufHeaderSource, GgufMemberHeader, gguf_group_index, gguf_split_filename, gguf_split_info,
    read_gguf_signature, scan_gguf_header,
};
use std::{
    io::{self, Read},
    num::NonZeroUsize,
};

/// Default maximum bytes read from each GGUF member's header.
pub const DEFAULT_GGUF_HEADER_BYTES: NonZeroUsize = NonZeroUsize::new(64 * 1024 * 1024).unwrap();
/// Default maximum number of members inspected in one GGUF role.
pub const DEFAULT_GGUF_MAX_SHARDS: NonZeroUsize = NonZeroUsize::new(256).unwrap();

/// Validate a complete GGUF group and return its member names in header split order.
/// `open_member` supplies a reader at byte zero and its actual opened length;
/// it retains responsibility for path confinement and file type. This only
/// reads bounded header prefixes, never padding or payload.
pub fn inspect_gguf_group<R: Read>(
    names: &[String],
    max_shards: usize,
    max_header_bytes: usize,
    open_member: impl FnMut(&str) -> io::Result<(R, u64)>,
) -> Result<Vec<String>> {
    inspect_group(names, max_shards, max_header_bytes, open_member, None)
}

/// Like [`inspect_gguf_group`], but a short or unrecognized first signature
/// means the source is not GGUF. Recognized but invalid GGUF is still an error.
pub fn probe_gguf_group<R: Read>(
    names: &[String],
    max_shards: usize,
    max_header_bytes: usize,
    mut open_member: impl FnMut(&str) -> io::Result<(R, u64)>,
) -> Result<Option<Vec<String>>> {
    let name = names
        .first()
        .ok_or_else(|| invalid_group_size(0, max_shards))?;
    if max_header_bytes < 4 {
        return Err(ModelIoError::InvalidArgument(format!(
            "GGUF header limit {max_header_bytes} is below the four-byte signature; raise the header byte limit"
        )));
    }
    let (mut reader, file_len) = open_member(name).map_err(|source| open_error(name, source))?;
    let Some(signature) =
        read_gguf_signature(&mut reader).map_err(|source| ModelIoError::BackendExecution {
            backend: "GGUF",
            operation: format!(
                "read member {name:?} format prefix; restore the complete original artifact"
            ),
            source: Box::new(source),
        })?
    else {
        return Ok(None);
    };
    inspect_group(
        names,
        max_shards,
        max_header_bytes,
        open_member,
        Some((signature, reader, file_len)),
    )
    .map(Some)
}

fn invalid_group_size(count: usize, max_shards: usize) -> ModelIoError {
    ModelIoError::InvalidArgument(format!(
        "GGUF role contains {count} members outside 1..={max_shards}; supply one complete bounded role"
    ))
}

fn open_error(name: &str, source: io::Error) -> ModelIoError {
    ModelIoError::BackendExecution {
        backend: "GGUF",
        operation: format!(
            "open member {name:?} for header inspection; restore the complete original artifact"
        ),
        source: Box::new(source),
    }
}

fn inspect_group<R: Read>(
    names: &[String],
    max_shards: usize,
    max_header_bytes: usize,
    mut open_member: impl FnMut(&str) -> io::Result<(R, u64)>,
    mut probed: Option<([u8; 4], R, u64)>,
) -> Result<Vec<String>> {
    if names.is_empty() || names.len() > max_shards {
        return Err(invalid_group_size(names.len(), max_shards));
    }
    let mut headers = Vec::with_capacity(names.len());
    for name in names {
        let (signature, reader, file_len) = match probed.take() {
            Some((signature, reader, file_len)) => (Some(signature), reader, file_len),
            None => {
                let (reader, file_len) =
                    open_member(name).map_err(|source| open_error(name, source))?;
                (None, reader, file_len)
            }
        };
        let reader = signature.as_slice().as_flattened().chain(reader);
        let header = read_header(reader, file_len, max_header_bytes).map_err(|source| {
            ModelIoError::BackendExecution {
                backend: "GGUF",
                operation: format!(
                    "invalid header for member {name:?}; restore the complete original little-endian source group"
                ),
                source: Box::new(source),
            }
        })?;
        headers.push((header, file_len));
    }

    let members = headers
        .iter()
        .map(|(prefix, file_len)| GgufMemberHeader {
            prefix,
            file_len: *file_len,
        })
        .collect();
    let invalid_group = |source| ModelIoError::BackendExecution {
        backend: "GGUF",
        operation: format!(
            "role {names:?} is inconsistent with its actual headers; restore the declared complete original role"
        ),
        source: Box::new(source),
    };
    let group = gguf_group_index(members).map_err(invalid_group)?;
    let split = gguf_split_info(&group.index).map_err(invalid_group)?;
    for (ordinal, name) in names.iter().enumerate() {
        let extensionless;
        let filename = if name.ends_with(".gguf") {
            name
        } else {
            extensionless = format!("{name}.gguf");
            &extensionless
        };
        if let Some((_, number, count)) = gguf_split_filename(filename)
            && !(split.is_some_and(|info| info.count == count)
                && group.source_order.get(number) == Some(&ordinal))
        {
            return Err(ModelIoError::InvalidArgument(format!(
                "GGUF member {name:?} has split filename index/count {number}/{count} inconsistent with its actual header; restore the declared complete original role"
            )));
        }
    }
    Ok(group
        .source_order
        .iter()
        .map(|&ordinal| names[ordinal].clone())
        .collect())
}

pub(crate) fn read_header(
    reader: impl Read,
    file_len: u64,
    max_header_bytes: usize,
) -> io::Result<Vec<u8>> {
    let mut header = Header {
        reader,
        file_len,
        max_header_bytes,
        bytes: Vec::new(),
    };
    scan_gguf_header(&mut header)?;
    Ok(header.bytes)
}

struct Header<R> {
    reader: R,
    file_len: u64,
    max_header_bytes: usize,
    bytes: Vec<u8>,
}

impl<R: Read> GgufHeaderSource for Header<R> {
    fn read_exact_bytes(&mut self, length: usize) -> io::Result<&[u8]> {
        let start = self.bytes.len();
        let end = start
            .checked_add(length)
            .filter(|&end| end <= self.max_header_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!(
                "GGUF header exceeds the bounded {}-byte limit; select a smaller supported header",
                self.max_header_bytes
            )))?;
        if u64::try_from(end).map_err(io::Error::other)? > self.file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "GGUF header requests byte {end} beyond opened file length {}; restore a complete container",
                    self.file_len
                ),
            ));
        }
        self.bytes.try_reserve(length).map_err(|error| io::Error::other(format!(
            "allocate GGUF header through byte {end}: {error}; release Host memory or use a smaller header"
        )))?;
        self.bytes.resize(end, 0);
        self.reader.read_exact(&mut self.bytes[start..end])?;
        Ok(&self.bytes[start..end])
    }

    fn position(&self) -> usize {
        self.bytes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &[u8] = include_bytes!("../../nxrt-mobius/tests/fixtures/python_llama_f32.gguf");

    #[test]
    fn group_inspection_stops_at_bounded_header_without_payload_access() {
        let file_len = MODEL.len() as u64;
        let length = read_header(MODEL, file_len, MODEL.len()).unwrap().len();
        assert!(length < MODEL.len());
        let names = ["decoder".to_owned()];
        let header_only = &MODEL[..length];
        let mut opens = 0;
        assert_eq!(
            probe_gguf_group(&names, 1, length, |_| {
                opens += 1;
                Ok((header_only, file_len))
            })
            .unwrap(),
            Some(names.to_vec())
        );
        assert_eq!(opens, 1, "classification and framing use one opened member");
        let error = inspect_gguf_group(&names, 1, length - 1, |_| Ok((MODEL, file_len)))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("decoder") && error.contains("bounded"),
            "{error}"
        );
        let error = inspect_gguf_group(&names, 1, length, |_| Ok((header_only, length as u64)))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("decoder") && error.contains("inconsistent"),
            "{error}"
        );
    }

    #[test]
    fn group_inspection_rejects_limits_that_cannot_admit_the_input_before_open() {
        let names = ["first".into(), "second".into()];
        let open = |_: &str| -> io::Result<(&[u8], u64)> {
            panic!("inspection must not open a member that cannot be admitted");
        };
        let error = inspect_gguf_group(&names, 1, 1024, open)
            .unwrap_err()
            .to_string();
        assert!(error.contains("2 members outside 1..=1"), "{error}");
        let error = probe_gguf_group(&names, 2, 3, open)
            .unwrap_err()
            .to_string();
        assert!(error.contains("below the four-byte signature"), "{error}");
    }
}
