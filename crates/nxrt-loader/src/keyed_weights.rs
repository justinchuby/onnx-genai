use crate::{LoaderError, WeightStore};
use nxrt_ir::{DataType, TensorData, WeightRef};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub(crate) mod gguf;
mod gguf_group;
pub use gguf::header::{GgufHeaderSource, read_gguf_signature, scan_gguf_header};
pub use gguf_group::{
    GgufGroupIndex, GgufMemberHeader, GgufSplitInfo, gguf_group_index, gguf_split_filename,
    gguf_split_info,
};
mod safetensors;

#[derive(Clone, Copy, Debug)]
enum Format {
    Gguf,
    SafeTensors,
}

/// One keyed weight container. Paths are caller-supplied, relative to the
/// working directory unless absolute. Mappings run from file key to ONNX
/// initializer name; unmapped keys retain their original names.
#[derive(Clone, Debug)]
pub struct KeyedWeightFile {
    path: PathBuf,
    source: Option<crate::AdmittedWeightSource>,
    format: Format,
    renames: Vec<(String, String)>,
    group_encoding: Option<crate::opened_source::gguf_group::AdmittedGroupEncoding>,
}

impl KeyedWeightFile {
    pub fn gguf(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            source: None,
            format: Format::Gguf,
            renames: Vec::new(),
            group_encoding: None,
        }
    }

    pub fn safetensors(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            source: None,
            format: Format::SafeTensors,
            renames: Vec::new(),
            group_encoding: None,
        }
    }

    /// Bind the exact original admitted GGUF map used during preparation.
    /// Root/member authority and content digest travel with this source.
    pub fn gguf_source(source: crate::AdmittedWeightSource) -> Self {
        Self {
            path: source.source().path().to_path_buf(),
            source: Some(source),
            format: Format::Gguf,
            renames: Vec::new(),
            group_encoding: None,
        }
    }
    pub(crate) fn gguf_group_source(
        source: crate::AdmittedWeightSource,
        encoding: crate::opened_source::gguf_group::AdmittedGroupEncoding,
    ) -> Self {
        let mut file = Self::gguf_source(source);
        file.group_encoding = Some(encoding);
        file
    }
    pub fn admitted_source(&self) -> Option<&crate::AdmittedWeightSource> {
        self.source.as_ref()
    }

    /// Rename this file's tensor `key` to `initializer`. Repeated source keys
    /// or destinations are rejected at load time.
    #[must_use]
    pub fn rename(mut self, key: impl Into<String>, initializer: impl Into<String>) -> Self {
        self.renames.push((key.into(), initializer.into()));
        self
    }
}

/// One borrowed tensor from a fully validated keyed weight container.
/// Offsets, shapes, keys and dtypes pass the canonical initializer-binding parser.
pub struct KeyedTensorView<'a> {
    pub dtype: DataType,
    pub shape: Vec<usize>,
    /// GGML block encoding when the bytes are packed rather than native scalars.
    pub packed_format: Option<&'static str>,
    /// Original canonical row-major logical dimensions for packed GGML data.
    /// `shape` remains the physical UINT8 initializer shape; no decoding occurs.
    pub decoded_shape: Option<Vec<usize>>,
    pub data: &'a [u8],
}

/// Validated metadata for one SafeTensors tensor. It owns no payload bytes and
/// does not authorize a future read from a different or changed source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyedTensorMetadata {
    pub dtype: DataType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub bytes: usize,
}

/// Return the end of the SafeTensors framing prefix and header. Only the
/// first eight bytes are needed; validate the header and actual ranges separately.
pub fn safetensors_header_end(bytes: &[u8]) -> Result<usize, LoaderError> {
    safetensors::header_end(bytes).map_err(|detail| {
        LoaderError::GraphBuild(format!(
            "{detail}; restore a complete container with a valid SafeTensors header length"
        ))
    })
}

/// Inspect only a SafeTensors length prefix and complete JSON header, checking
/// all ranges against the opened source's actual total length. The caller owns
/// and admits header parsing storage; no tensor payload is read or allocated.
pub fn safetensors_index(
    prefix_and_header: &[u8],
    file_len: u64,
) -> Result<BTreeMap<String, KeyedTensorMetadata>, LoaderError> {
    let entries = safetensors::index(prefix_and_header, file_len).map_err(|detail| {
        LoaderError::GraphBuild(format!(
            "SafeTensors: {detail}; provide the complete header and actual opened-file length"
        ))
    })?;
    Ok(entries
        .into_iter()
        .map(|(name, entry)| {
            (
                name,
                KeyedTensorMetadata {
                    dtype: entry.dtype,
                    shape: entry.dims,
                    offset: entry.offset,
                    bytes: entry.len,
                },
            )
        })
        .collect())
}

/// Inspect caller-owned SafeTensors bytes without mapping or copying payloads.
/// The caller remains responsible for its allocation and dtype capabilities.
pub fn safetensors_views(
    data: &[u8],
) -> Result<BTreeMap<String, KeyedTensorView<'_>>, LoaderError> {
    let entries = safetensors::parse(data).map_err(|detail| {
        LoaderError::GraphBuild(format!(
            "SafeTensors: {detail}; provide a complete valid tensor container"
        ))
    })?;
    Ok(entries
        .into_iter()
        .map(|(name, entry)| {
            (
                name,
                KeyedTensorView {
                    dtype: entry.dtype,
                    shape: entry.dims,
                    packed_format: entry.packed_format,
                    decoded_shape: entry.decoded_dims,
                    data: &data[entry.offset..entry.offset + entry.len],
                },
            )
        })
        .collect())
}

pub use gguf::metadata::{GgufMetadataArray, GgufMetadataValue, GgufScalarType};

/// A validated container with complete borrowed metadata. Metadata describes
/// source facts; it is not automatically interpreted as executable topology.
pub struct GgufViews<'a> {
    pub tensors: BTreeMap<String, KeyedTensorView<'a>>,
    pub metadata: BTreeMap<&'a str, GgufMetadataValue<'a>>,
    header_prefix: &'a [u8],
}
impl<'a> GgufViews<'a> {
    /// The exact framing bytes used to index the container, without alignment padding.
    pub fn header_prefix(&self) -> &'a [u8] {
        self.header_prefix
    }
}

/// Header-only GGUF tensor metadata. Packed storage and logical dimensions
/// remain distinct, using the same canonical GGML interpretation as full views.
pub struct GgufTensorMetadata {
    pub storage: KeyedTensorMetadata,
    pub packed_format: Option<&'static str>,
    pub decoded_shape: Option<Vec<usize>>,
}
pub struct GgufIndex<'a> {
    pub tensors: BTreeMap<String, GgufTensorMetadata>,
    pub metadata: BTreeMap<&'a str, GgufMetadataValue<'a>>,
}

/// Validate a complete caller-admitted GGUF header against the actual source
/// length without reading, mapping, allocating or decoding any tensor payload.
/// Borrowed metadata retains the header owner; offsets describe only this
/// inspected source snapshot and are not future file-read permission.
pub fn gguf_index(header: &[u8], file_len: u64) -> Result<GgufIndex<'_>, LoaderError> {
    let (entries, metadata, _) = gguf::index_with_metadata(header, file_len).map_err(|detail| {
        LoaderError::GraphBuild(format!(
            "GGUF: {detail}; supply the complete header and actual opened-file length"
        ))
    })?;
    Ok(index_from_parts(entries, metadata))
}
fn index_from_parts<'a>(
    entries: Entries,
    metadata: BTreeMap<&'a str, GgufMetadataValue<'a>>,
) -> GgufIndex<'a> {
    GgufIndex {
        tensors: entries
            .into_iter()
            .map(|(name, entry)| {
                (
                    name,
                    GgufTensorMetadata {
                        storage: KeyedTensorMetadata {
                            dtype: entry.dtype,
                            shape: entry.dims,
                            offset: entry.offset,
                            bytes: entry.len,
                        },
                        packed_format: entry.packed_format,
                        decoded_shape: entry.decoded_dims,
                    },
                )
            })
            .collect(),
        metadata,
    }
}

pub(crate) fn gguf_member_split_info(
    prefix: &[u8],
    file_len: u64,
) -> Result<Option<GgufSplitInfo>, LoaderError> {
    let member = gguf::parse_member_layout(prefix, file_len).map_err(|detail| {
        LoaderError::GraphBuild(format!(
            "GGUF split probe: {detail}; restore the complete original source header"
        ))
    })?;
    gguf_group::split_metadata(&member.metadata)
}

pub fn gguf_views(data: &[u8]) -> Result<GgufViews<'_>, LoaderError> {
    let (entries, metadata, header_bytes) = gguf::index_with_metadata(data, data.len() as u64)
        .map_err(|detail| {
            LoaderError::GraphBuild(format!(
                "GGUF: {detail}; provide a complete valid tensor container"
            ))
        })?;
    let tensors = entries
        .into_iter()
        .map(|(name, entry)| {
            (
                name,
                KeyedTensorView {
                    dtype: entry.dtype,
                    shape: entry.dims,
                    packed_format: entry.packed_format,
                    decoded_shape: entry.decoded_dims,
                    data: &data[entry.offset..entry.offset + entry.len],
                },
            )
        })
        .collect();
    Ok(GgufViews {
        tensors,
        metadata,
        header_prefix: &data[..header_bytes],
    })
}

struct Entry {
    dtype: DataType,
    packed_format: Option<&'static str>,
    decoded_dims: Option<Vec<usize>>,
    dims: Vec<usize>,
    offset: usize,
    len: usize,
}

type Entries = BTreeMap<String, Entry>;

struct Candidate {
    path: PathBuf,
    key: String,
    entry: Entry,
}

#[derive(Default)]
pub(crate) struct KeyedWeights {
    explicit: BTreeMap<String, Candidate>,
    implicit: HashMap<String, Vec<Candidate>>,
}

fn file_error(path: &Path, detail: impl std::fmt::Display) -> LoaderError {
    LoaderError::GraphBuild(format!(
        "keyed weights {}: {detail}; check the container format and weight mapping",
        path.display()
    ))
}

impl KeyedWeights {
    pub(crate) fn load(
        files: &[KeyedWeightFile],
        store: &mut WeightStore,
    ) -> Result<Self, LoaderError> {
        let mut index = Self::default();
        for file in files {
            let path = &file.path;
            match &file.source {
                Some(source) => store.map_admitted_source(source)?,
                None => store.map_external(path)?,
            }
            let data = store
                .mapped_file_bytes(path)
                .ok_or_else(|| file_error(path, "mapped payload is unavailable"))?;
            let mut entries = match file.format {
                Format::Gguf => match file.group_encoding {
                    Some(proof) => gguf::parse_group_member(data, proof.context()),
                    None => gguf::parse(data),
                },
                Format::SafeTensors => safetensors::parse(data),
            }
            .map_err(|detail| file_error(path, detail))?;
            for (key, name) in &file.renames {
                if name.is_empty() {
                    return Err(file_error(
                        path,
                        format!("mapping for key {key:?} has an empty ONNX name"),
                    ));
                }
                let entry = entries.remove(key).ok_or_else(|| {
                    file_error(path, format!("mapping key {key:?} is absent or repeated"))
                })?;
                let candidate = Candidate {
                    path: path.clone(),
                    key: key.clone(),
                    entry,
                };
                if let Some(other) = index.explicit.insert(name.clone(), candidate) {
                    return Err(file_error(
                        path,
                        format!(
                            "ONNX initializer {name:?} is mapped more than once (also key {:?} in {})",
                            other.key,
                            other.path.display()
                        ),
                    ));
                }
            }
            for (key, entry) in entries {
                index
                    .implicit
                    .entry(key.clone())
                    .or_default()
                    .push(Candidate {
                        path: path.clone(),
                        key,
                        entry,
                    });
            }
        }
        Ok(index)
    }

    pub(crate) fn resolve(
        &mut self,
        name: &str,
        dtype: DataType,
        dims: Vec<usize>,
    ) -> Result<WeightRef, LoaderError> {
        let candidate = if let Some(explicit) = self.explicit.remove(name) {
            explicit
        } else {
            match self.implicit.remove(name) {
                None => {
                    return Err(LoaderError::GraphBuild(format!(
                        "external initializer {name:?} has no keyed weight; supply a matching file key or map a key to this ONNX name",
                    )));
                }
                Some(mut matches) if matches.len() == 1 => matches.remove(0),
                Some(_) => {
                    return Err(LoaderError::GraphBuild(format!(
                        "external initializer {name:?} matches more than one file key; explicitly map the desired file's key to this ONNX name",
                    )));
                }
            }
        };
        let Entry {
            dtype: file_dtype,
            packed_format,
            decoded_dims: _,
            dims: file_dims,
            offset,
            len,
        } = candidate.entry;
        if file_dtype != dtype || file_dims != dims {
            let encoding = packed_format.map_or_else(
                || format!("{file_dtype:?}"),
                |format| format!("{format} packed payload as UINT8"),
            );
            return Err(file_error(
                &candidate.path,
                format!(
                    "key {:?} is {encoding} {file_dims:?}, but ONNX initializer {name:?} requires {dtype:?} {dims:?}; use exactly matching dtype and shape (no casting, transposing or dequantization)",
                    candidate.key
                ),
            ));
        }
        Ok(WeightRef::External {
            path: candidate.path,
            offset,
            length: len,
            dtype,
            dims,
        })
    }

    pub(crate) fn finish(self) -> Result<(), LoaderError> {
        if let Some((name, candidate)) = self.explicit.into_iter().next() {
            return Err(file_error(
                &candidate.path,
                format!(
                    "key {:?} maps to {name:?}, which is not an external initializer with an empty or omitted location in the top-level ONNX graph",
                    candidate.key
                ),
            ));
        }
        Ok(())
    }
}

fn byte_len(dtype: DataType, dims: &[usize]) -> Result<usize, String> {
    TensorData::from_raw(dtype, dims.to_vec(), Vec::new())
        .checked_expected_bytes()
        .ok_or_else(|| format!("{dtype:?} shape {dims:?} overflows the tensor byte count"))
}
