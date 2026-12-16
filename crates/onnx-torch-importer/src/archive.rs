//! Stage 1: PT2 Archive (`.pt2`) ZIP32/ZIP64 reader, metadata inspection, and raw tensor loader.
//!
//! Parses standard ZIP32 and ZIP64 containers directly (supporting both `STORED` and `DEFLATE`
//! entries) so archives written by PyTorch's `PyTorchFileWriter` (which uses `version_needed = 0`,
//! data-descriptor flags on stored records, and `'FB'` 64-byte alignment extra fields) as well as
//! standard `zipfile` / `zip` tools open cleanly without third-party ZIP header rejections.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use flate2::read::DeflateDecoder;
use onnx_runtime_ir::{DataType, TensorData};

use crate::error::{ImportError, Result};
use crate::schema::{ExportedProgram, Layout, PayloadConfig, PayloadMeta, TensorMeta};

/// Endianness recorded in the PT2 archive's `byteorder` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    Little,
    Big,
}

/// Metadata summary of a PT2 archive container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveInfo {
    /// Detected root prefix inside the ZIP (e.g. `"package/"`, `"archive/"`, or `""`).
    pub root_prefix: String,
    /// PT2 archive spec version from `archive_version` (defaults to `"0"`).
    pub archive_version: String,
    /// PyTorch ZIP serialization format version from `.data/version`, if present.
    pub data_version: Option<String>,
    /// Payload endianness from `byteorder` (defaults to [`ByteOrder::Little`]).
    pub byte_order: ByteOrder,
    /// Sorted list of model names discovered under `models/<name>.json`.
    pub model_names: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
struct ZipEntry {
    compression_method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
}

/// Byte span of an uncompressed (`STORED`), little-endian, contiguous, zero-offset tensor
/// entry inside an on-disk `.pt2` archive that can be memory-mapped directly without copying.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroCopyPayloadSpan {
    /// Path to the backing `.pt2` archive file on disk.
    pub path: PathBuf,
    /// Exact byte offset where the entry's raw tensor payload begins in the `.pt2` file.
    pub data_offset: u64,
    /// Exact byte length of the tensor payload (`numel * elem_bytes`).
    pub tensor_length: u64,
    /// Full uncompressed ZIP entry byte length (covered by `crc32`).
    pub entry_length: u64,
    /// Storage ONNX dtype (unpacked real component dtype for complex tensors).
    pub dtype: DataType,
    /// Output tensor dimensions (trailing `2` appended for complex tensors).
    pub dims: Vec<usize>,
    /// Expected ZIP IEEE CRC32 checksum (`0` when not recorded).
    pub crc32: u32,
}

/// Parsed reader over a `.pt2` ZIP archive.
pub struct Pt2Archive<R: Read + Seek> {
    reader: R,
    source_path: Option<PathBuf>,
    file_len: u64,
    info: ArchiveInfo,
    /// Canonical normalized archive path -> Central Directory entry metadata.
    entries: BTreeMap<String, ZipEntry>,
}

impl Pt2Archive<File> {
    /// Open a `.pt2` archive from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|source| ImportError::Io {
            path: Some(path_ref.to_path_buf()),
            source,
        })?;
        let mut archive = Self::new(file)?;
        archive.source_path = Some(path_ref.to_path_buf());
        Ok(archive)
    }
}

impl<'a> Pt2Archive<Cursor<&'a [u8]>> {
    /// Open a `.pt2` archive from an in-memory byte slice.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        Self::new(Cursor::new(bytes))
    }
}

impl<R: Read + Seek> Pt2Archive<R> {
    /// Wrap any seekable reader containing a `.pt2` ZIP archive.
    pub fn new(mut reader: R) -> Result<Self> {
        let (entries, file_len) = parse_zip_directory(&mut reader)?;

        // Locate `<root_prefix>archive_format` (either `archive_format` at bare root or `<dir>/archive_format`).
        let format_entry = entries
            .keys()
            .find(|k| *k == "archive_format" || k.ends_with("/archive_format"))
            .cloned()
            .ok_or_else(|| ImportError::InvalidArchive {
                reason: "missing `archive_format` record in ZIP container".to_string(),
                suggestion: "Verify this file is a PT2 archive (produced by PyTorch 2.5+ `torch.export.save()` / `package_pt2()`) rather than a legacy `.pt`/`.pth` checkpoint.".to_string(),
            })?;

        let root_prefix = format_entry
            .strip_suffix("archive_format")
            .unwrap_or("")
            .to_string();

        let format_value = read_entry_string(&mut reader, file_len, &entries, &format_entry)?;
        if format_value.trim() != "pt2" {
            return Err(ImportError::InvalidArchive {
                reason: format!(
                    "expected `archive_format` to be \"pt2\", found {:?}",
                    format_value.trim()
                ),
                suggestion: "Only PyTorch PT2 archives (`archive_format == \"pt2\"`) are supported by `onnx-torch-importer`.".to_string(),
            });
        }

        let version_key = format!("{root_prefix}archive_version");
        let archive_version = if entries.contains_key(&version_key) {
            read_entry_string(&mut reader, file_len, &entries, &version_key)?
                .trim()
                .to_string()
        } else {
            "0".to_string()
        };
        if archive_version != "0" {
            return Err(ImportError::UnsupportedArchiveVersion {
                found: archive_version,
                supported: "0",
            });
        }

        let data_version_key = format!("{root_prefix}.data/version");
        let data_version = if entries.contains_key(&data_version_key) {
            Some(
                read_entry_string(&mut reader, file_len, &entries, &data_version_key)?
                    .trim()
                    .to_string(),
            )
        } else {
            None
        };

        let byteorder_key = format!("{root_prefix}byteorder");
        let byte_order = if entries.contains_key(&byteorder_key) {
            let raw = read_entry_string(&mut reader, file_len, &entries, &byteorder_key)?;
            match raw.trim() {
                "little" => ByteOrder::Little,
                "big" => ByteOrder::Big,
                other => {
                    return Err(ImportError::InvalidArchive {
                        reason: format!("unrecognized `byteorder` value {other:?}"),
                        suggestion: "Expected `byteorder` to contain \"little\" or \"big\"."
                            .to_string(),
                    });
                }
            }
        } else {
            ByteOrder::Little
        };

        let models_prefix = format!("{root_prefix}models/");
        let mut model_names = Vec::new();
        for key in entries.keys() {
            if let Some(rest) = key.strip_prefix(&models_prefix)
                && let Some(stem) = rest.strip_suffix(".json")
                && !stem.is_empty()
                && !stem.contains('/')
            {
                model_names.push(stem.to_string());
            }
        }
        model_names.sort();

        Ok(Self {
            reader,
            source_path: None,
            file_len,
            info: ArchiveInfo {
                root_prefix,
                archive_version,
                data_version,
                byte_order,
                model_names,
            },
            entries,
        })
    }

    /// Disk path backing this archive when opened via [`Pt2Archive::open`].
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    /// Container metadata discovered from the archive.
    pub fn info(&self) -> &ArchiveInfo {
        &self.info
    }

    /// List all model names present in `models/<name>.json`.
    pub fn model_names(&self) -> &[String] {
        &self.info.model_names
    }

    /// Resolve which model name to import when `requested` may be `None`.
    pub fn resolve_model_name(&self, requested: Option<&str>) -> Result<String> {
        if let Some(name) = requested {
            if self.info.model_names.iter().any(|m| m == name) {
                return Ok(name.to_string());
            }
            return Err(ImportError::ModelNotFound {
                requested: name.to_string(),
                available: self.info.model_names.clone(),
            });
        }
        match self.info.model_names.as_slice() {
            [] => Err(ImportError::InvalidArchive {
                reason: "PT2 archive contains no ExportedProgram definitions under `models/*.json`"
                    .to_string(),
                suggestion: "Ensure the `.pt2` archive was packaged with `exported_programs` (for example via `torch.export.save()` or `package_pt2(exported_programs=...)`). AOTInductor-only archives without `models/*.json` cannot be imported to ONNX IR.".to_string(),
            }),
            [sole] => Ok(sole.clone()),
            many => {
                if many.iter().any(|m| m == "model") {
                    Ok("model".to_string())
                } else {
                    Err(ImportError::AmbiguousModelSelection {
                        available: many.to_vec(),
                    })
                }
            }
        }
    }

    /// Parse `models/<model_name>.json` into an [`ExportedProgram`].
    pub fn load_exported_program(&mut self, model_name: &str) -> Result<ExportedProgram> {
        let rel = format!("models/{model_name}.json");
        let key = format!("{}{rel}", self.info.root_prefix);
        let bytes = read_entry_bytes(&mut self.reader, self.file_len, &self.entries, &key)?;
        serde_json::from_slice(&bytes).map_err(|source| ImportError::SchemaParse {
            model_name: model_name.to_string(),
            path: rel,
            source,
        })
    }

    /// Parse `data/weights/<model_name>_weights_config.json` (empty config if absent).
    pub fn load_weights_config(&mut self, model_name: &str) -> Result<PayloadConfig> {
        let rel = format!("data/weights/{model_name}_weights_config.json");
        let key = format!("{}{rel}", self.info.root_prefix);
        if !self.entries.contains_key(&key) {
            return Ok(PayloadConfig::default());
        }
        let bytes = read_entry_bytes(&mut self.reader, self.file_len, &self.entries, &key)?;
        serde_json::from_slice(&bytes).map_err(|source| ImportError::SchemaParse {
            model_name: model_name.to_string(),
            path: rel,
            source,
        })
    }

    /// Parse `data/constants/<model_name>_constants_config.json` (empty config if absent).
    pub fn load_constants_config(&mut self, model_name: &str) -> Result<PayloadConfig> {
        let rel = format!("data/constants/{model_name}_constants_config.json");
        let key = format!("{}{rel}", self.info.root_prefix);
        if !self.entries.contains_key(&key) {
            return Ok(PayloadConfig::default());
        }
        let bytes = read_entry_bytes(&mut self.reader, self.file_len, &self.entries, &key)?;
        serde_json::from_slice(&bytes).map_err(|source| ImportError::SchemaParse {
            model_name: model_name.to_string(),
            path: rel,
            source,
        })
    }

    /// Load a single weight or tensor constant described by `meta` into dense little-endian
    /// [`TensorData`], unpacking complex tensors to `[..., 2]` real representation.
    pub fn load_payload_tensor(
        &mut self,
        base_dir: &str,
        fqn: &str,
        meta: &PayloadMeta,
    ) -> Result<TensorData> {
        let rel_path = format!("{base_dir}{}", meta.path_name);
        if meta.use_pickle
            || meta.path_name.starts_with("custom_obj_")
            || meta.path_name.starts_with("opaque_obj_")
        {
            return Err(ImportError::UnsupportedPayload {
                fqn: fqn.to_string(),
                path: rel_path,
                reason: "payload is serialized with Python pickle / custom or opaque object format"
                    .to_string(),
                suggestion: "Pure-Rust `onnx-torch-importer` refuses pickle execution for safety and portability. Convert custom tensor subclasses to standard dense `torch.Tensor` weights/buffers and remove ScriptObject/opaque constants before exporting.".to_string(),
            });
        }

        let tensor_meta =
            meta.tensor_meta
                .as_ref()
                .ok_or_else(|| ImportError::UnsupportedPayload {
                    fqn: fqn.to_string(),
                    path: rel_path.clone(),
                    reason: "payload metadata has no `tensor_meta`".to_string(),
                    suggestion:
                        "Only dense tensor payloads with complete `TensorMeta` are supported."
                            .to_string(),
                })?;

        let key = format!("{}{rel_path}", self.info.root_prefix);
        let raw_bytes = read_entry_bytes(&mut self.reader, self.file_len, &self.entries, &key)?;
        decode_raw_tensor(fqn, tensor_meta, &raw_bytes, self.info.byte_order)
    }

    /// Inspect a weight or tensor constant entry to determine whether it can be memory-mapped
    /// directly from the backing `.pt2` file without copying into heap memory.
    ///
    /// Returns `Ok(Some(span))` only when the archive was opened from disk, uses little-endian
    /// byte order, stores the entry uncompressed (`STORED`, method 0), and the tensor metadata
    /// describes a non-empty, row-major contiguous layout with `storage_offset == 0`.
    /// Returns `Ok(None)` when inline decoding via [`Self::load_payload_tensor`] should be used.
    pub fn try_locate_zero_copy_payload(
        &mut self,
        base_dir: &str,
        fqn: &str,
        meta: &PayloadMeta,
    ) -> Result<Option<ZeroCopyPayloadSpan>> {
        let rel_path = format!("{base_dir}{}", meta.path_name);
        if meta.use_pickle
            || meta.path_name.starts_with("custom_obj_")
            || meta.path_name.starts_with("opaque_obj_")
        {
            return Err(ImportError::UnsupportedPayload {
                fqn: fqn.to_string(),
                path: rel_path,
                reason: "payload is serialized with Python pickle / custom or opaque object format"
                    .to_string(),
                suggestion: "Pure-Rust `onnx-torch-importer` refuses pickle execution for safety and portability. Convert custom tensor subclasses to standard dense `torch.Tensor` weights/buffers and remove ScriptObject/opaque constants before exporting.".to_string(),
            });
        }

        let Some(source_path) = self.source_path.clone() else {
            return Ok(None);
        };
        if self.info.byte_order != ByteOrder::Little {
            return Ok(None);
        }

        let tensor_meta =
            meta.tensor_meta
                .as_ref()
                .ok_or_else(|| ImportError::UnsupportedPayload {
                    fqn: fqn.to_string(),
                    path: rel_path.clone(),
                    reason: "payload metadata has no `tensor_meta`".to_string(),
                    suggestion:
                        "Only dense tensor payloads with complete `TensorMeta` are supported."
                            .to_string(),
                })?;

        if !matches!(tensor_meta.layout, Layout::Strided | Layout::Unknown) {
            return Err(ImportError::UnsupportedPayload {
                fqn: fqn.to_string(),
                path: rel_path,
                reason: format!(
                    "unsupported sparse/non-strided tensor layout {:?}",
                    tensor_meta.layout
                ),
                suggestion: "Convert sparse or MKLDNN weights/buffers to dense strided tensors (`.to_dense()`) before exporting.".to_string(),
            });
        }

        let elem_bytes =
            tensor_meta
                .dtype
                .element_byte_size()
                .ok_or_else(|| ImportError::UnsupportedDtype {
                    context: format!("tensor payload '{fqn}'"),
                    scalar_type: tensor_meta.dtype.as_i32(),
                })?;
        let onnx_dtype = tensor_meta
            .dtype
            .to_onnx_storage_dtype(&format!("tensor payload '{fqn}'"))?;

        let sizes: Vec<usize> = tensor_meta
            .sizes
            .iter()
            .enumerate()
            .map(|(axis, s)| {
                let v = s.as_concrete().ok_or_else(|| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: format!("weight/constant axis {axis} has symbolic size {s:?}; payloads must have concrete static shapes"),
                })?;
                usize::try_from(v).map_err(|_| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: format!("negative size {v} on axis {axis}"),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let numel = onnx_runtime_ir::checked_numel(&sizes).ok_or_else(|| {
            ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!("element count overflows usize for shape {sizes:?}"),
            }
        })?;
        if numel == 0 {
            return Ok(None);
        }

        let storage_offset_i64 = tensor_meta.storage_offset.as_concrete().ok_or_else(|| {
            ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!(
                    "symbolic storage_offset {:?} is not supported",
                    tensor_meta.storage_offset
                ),
            }
        })?;
        let storage_offset =
            usize::try_from(storage_offset_i64).map_err(|_| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!("negative storage_offset {storage_offset_i64}"),
            })?;
        if storage_offset != 0 {
            return Ok(None);
        }

        let strides: Vec<isize> = if tensor_meta.strides.is_empty() {
            contiguous_strides(&sizes)
        } else {
            if tensor_meta.strides.len() != sizes.len() {
                return Err(ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: format!(
                        "strides rank ({}) does not match sizes rank ({})",
                        tensor_meta.strides.len(),
                        sizes.len()
                    ),
                });
            }
            tensor_meta
                .strides
                .iter()
                .enumerate()
                .map(|(axis, s)| {
                    let v = s
                        .as_concrete()
                        .ok_or_else(|| ImportError::InvalidTensorData {
                            fqn: fqn.to_string(),
                            detail: format!("axis {axis} has symbolic stride {s:?}"),
                        })?;
                    isize::try_from(v).map_err(|_| ImportError::InvalidTensorData {
                        fqn: fqn.to_string(),
                        detail: format!("stride {v} on axis {axis} overflows isize"),
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        if !is_row_major_contiguous(&sizes, &strides) {
            return Ok(None);
        }

        let out_bytes_len =
            numel
                .checked_mul(elem_bytes)
                .ok_or_else(|| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: format!("byte length overflows usize for shape {sizes:?}"),
                })?;

        let key = format!("{}{rel_path}", self.info.root_prefix);
        let (entry, data_offset) =
            resolve_entry_data_offset(&mut self.reader, self.file_len, &self.entries, &key)?;
        if entry.compression_method != 0 {
            return Ok(None);
        }
        if entry.compressed_size != entry.uncompressed_size {
            return Err(ImportError::InvalidArchive {
                reason: format!(
                    "STORED entry '{key}' has mismatched compressed ({}) and uncompressed ({}) sizes",
                    entry.compressed_size, entry.uncompressed_size
                ),
                suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
            });
        }
        if (out_bytes_len as u64) > entry.uncompressed_size {
            return Err(ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!(
                    "tensor requires {out_bytes_len} bytes, exceeding STORED entry size {}",
                    entry.uncompressed_size
                ),
            });
        }

        let mut out_dims = sizes;
        if tensor_meta.dtype.is_complex() {
            out_dims.push(2);
        }

        Ok(Some(ZeroCopyPayloadSpan {
            path: source_path,
            data_offset,
            tensor_length: out_bytes_len as u64,
            entry_length: entry.uncompressed_size,
            dtype: onnx_dtype,
            dims: out_dims,
            crc32: entry.crc32,
        }))
    }
}

/// Verify an expected IEEE CRC32 checksum directly against an already-mapped byte slice.
pub(crate) fn verify_crc32_slice(label: &str, expected_crc32: u32, bytes: &[u8]) -> Result<()> {
    if expected_crc32 != 0 {
        let actual_crc = crc32_ieee(bytes);
        if actual_crc != expected_crc32 {
            return Err(ImportError::InvalidArchive {
                reason: format!(
                    "CRC32 checksum mismatch for entry '{label}': expected 0x{expected_crc32:08x}, computed 0x{actual_crc:08x}"
                ),
                suggestion:
                    "The `.pt2` archive payload is corrupted; re-export or re-download the archive."
                        .to_string(),
            });
        }
    }
    Ok(())
}

/// Decode raw untyped storage bytes according to `TensorMeta` (`dtype`, `sizes`, `strides`,
/// `storage_offset`, `layout`) and archive `byte_order`.
///
/// Complex tensors (`ComplexHalf`, `ComplexFloat`, `ComplexDouble`) are unpacked to their
/// real-component `[..., 2]` representation so they match the ONNX IR lowering convention.
pub fn decode_raw_tensor(
    fqn: &str,
    meta: &TensorMeta,
    raw_bytes: &[u8],
    byte_order: ByteOrder,
) -> Result<TensorData> {
    if !matches!(meta.layout, Layout::Strided | Layout::Unknown) {
        return Err(ImportError::UnsupportedPayload {
            fqn: fqn.to_string(),
            path: fqn.to_string(),
            reason: format!("unsupported sparse/non-strided tensor layout {:?}", meta.layout),
            suggestion: "Convert sparse or MKLDNN weights/buffers to dense strided tensors (`.to_dense()`) before exporting.".to_string(),
        });
    }

    let elem_bytes =
        meta.dtype
            .element_byte_size()
            .ok_or_else(|| ImportError::UnsupportedDtype {
                context: format!("tensor payload '{fqn}'"),
                scalar_type: meta.dtype.as_i32(),
            })?;
    let onnx_dtype = meta
        .dtype
        .to_onnx_storage_dtype(&format!("tensor payload '{fqn}'"))?;

    let sizes: Vec<usize> = meta
        .sizes
        .iter()
        .enumerate()
        .map(|(axis, s)| {
            let v = s.as_concrete().ok_or_else(|| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!("weight/constant axis {axis} has symbolic size {s:?}; payloads must have concrete static shapes"),
            })?;
            usize::try_from(v).map_err(|_| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!("negative size {v} on axis {axis}"),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut out_dims = sizes.clone();
    if meta.dtype.is_complex() {
        out_dims.push(2);
    }

    let numel =
        onnx_runtime_ir::checked_numel(&sizes).ok_or_else(|| ImportError::InvalidTensorData {
            fqn: fqn.to_string(),
            detail: format!("element count overflows usize for shape {sizes:?}"),
        })?;

    if numel == 0 {
        let mut td = TensorData::from_raw(onnx_dtype, out_dims, Vec::new());
        td.name = Some(fqn.to_string());
        return Ok(td);
    }

    let storage_offset_i64 =
        meta.storage_offset
            .as_concrete()
            .ok_or_else(|| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!(
                    "symbolic storage_offset {:?} is not supported",
                    meta.storage_offset
                ),
            })?;
    let storage_offset =
        usize::try_from(storage_offset_i64).map_err(|_| ImportError::InvalidTensorData {
            fqn: fqn.to_string(),
            detail: format!("negative storage_offset {storage_offset_i64}"),
        })?;

    let strides: Vec<isize> = if meta.strides.is_empty() {
        contiguous_strides(&sizes)
    } else {
        if meta.strides.len() != sizes.len() {
            return Err(ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!(
                    "strides rank ({}) does not match sizes rank ({})",
                    meta.strides.len(),
                    sizes.len()
                ),
            });
        }
        meta.strides
            .iter()
            .enumerate()
            .map(|(axis, s)| {
                let v = s
                    .as_concrete()
                    .ok_or_else(|| ImportError::InvalidTensorData {
                        fqn: fqn.to_string(),
                        detail: format!("axis {axis} has symbolic stride {s:?}"),
                    })?;
                isize::try_from(v).map_err(|_| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: format!("stride {v} on axis {axis} overflows isize"),
                })
            })
            .collect::<Result<Vec<_>>>()?
    };

    let out_bytes_len =
        numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!("byte length overflows usize for shape {sizes:?}"),
            })?;

    // PyTorch stores `b""` for FakeTensor or empty storage; if raw_bytes is empty for a
    // non-empty tensor, mirror PyTorch `_build_file_map`'s zero-fill behavior only when
    // raw_bytes is strictly empty AND the caller explicitly had an empty record; otherwise
    // validate exact bounds.
    let mut dense = if raw_bytes.is_empty() {
        return Err(ImportError::InvalidTensorData {
            fqn: fqn.to_string(),
            detail: format!(
                "raw payload is 0 bytes, expected at least {out_bytes_len} bytes for shape {sizes:?} and dtype {:?}",
                meta.dtype
            ),
        });
    } else if is_row_major_contiguous(&sizes, &strides) {
        let byte_start = storage_offset.checked_mul(elem_bytes).ok_or_else(|| {
            ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: "storage_offset * elem_bytes overflow".to_string(),
            }
        })?;
        let byte_end = byte_start.checked_add(out_bytes_len).ok_or_else(|| {
            ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: "tensor byte end overflow".to_string(),
            }
        })?;
        if byte_end > raw_bytes.len() {
            return Err(ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!(
                    "tensor slice [{byte_start}..{byte_end}) exceeds raw storage length {}",
                    raw_bytes.len()
                ),
            });
        }
        raw_bytes[byte_start..byte_end].to_vec()
    } else {
        materialize_strided(
            fqn,
            raw_bytes,
            &sizes,
            &strides,
            storage_offset,
            elem_bytes,
            numel,
        )?
    };

    if byte_order == ByteOrder::Big {
        let lane = meta.dtype.swap_lane_bytes();
        if lane > 1 {
            for chunk in dense.chunks_exact_mut(lane) {
                chunk.reverse();
            }
        }
    }

    let mut td = TensorData::from_raw(onnx_dtype, out_dims, dense);
    td.name = Some(fqn.to_string());
    Ok(td)
}

fn contiguous_strides(sizes: &[usize]) -> Vec<isize> {
    let mut strides = vec![1isize; sizes.len()];
    let mut acc = 1isize;
    for i in (0..sizes.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(sizes[i] as isize);
    }
    strides
}

fn is_row_major_contiguous(sizes: &[usize], strides: &[isize]) -> bool {
    let mut expected = 1isize;
    for (&dim, &stride) in sizes.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 {
            if stride != expected {
                return false;
            }
            expected = match expected.checked_mul(dim as isize) {
                Some(v) => v,
                None => return false,
            };
        }
    }
    true
}

fn materialize_strided(
    fqn: &str,
    raw_bytes: &[u8],
    sizes: &[usize],
    strides: &[isize],
    storage_offset: usize,
    elem_bytes: usize,
    numel: usize,
) -> Result<Vec<u8>> {
    // Validate the exact strided element span and output size with checked i128 arithmetic
    // BEFORE allocating the dense output buffer.
    let out_bytes =
        numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!("dense output byte count overflows usize for shape {sizes:?}"),
            })?;

    let mut min_elem: i128 =
        i128::try_from(storage_offset).map_err(|_| ImportError::InvalidTensorData {
            fqn: fqn.to_string(),
            detail: "storage_offset overflows i128".to_string(),
        })?;
    let mut max_elem: i128 = min_elem;
    for (&dim, &stride) in sizes.iter().zip(strides.iter()) {
        let span = i128::try_from(dim.saturating_sub(1))
            .ok()
            .and_then(|extent| extent.checked_mul(stride as i128))
            .ok_or_else(|| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!("strided span overflows for dim={dim}, stride={stride}"),
            })?;
        if span < 0 {
            min_elem =
                min_elem
                    .checked_add(span)
                    .ok_or_else(|| ImportError::InvalidTensorData {
                        fqn: fqn.to_string(),
                        detail: "strided minimum element offset overflow".to_string(),
                    })?;
        } else {
            max_elem =
                max_elem
                    .checked_add(span)
                    .ok_or_else(|| ImportError::InvalidTensorData {
                        fqn: fqn.to_string(),
                        detail: "strided maximum element offset overflow".to_string(),
                    })?;
        }
    }
    if min_elem < 0 {
        return Err(ImportError::InvalidTensorData {
            fqn: fqn.to_string(),
            detail: format!("strided view reaches negative element offset {min_elem}"),
        });
    }
    let max_byte_end = max_elem
        .checked_add(1)
        .and_then(|end_elem| end_elem.checked_mul(elem_bytes as i128))
        .and_then(|b| usize::try_from(b).ok())
        .ok_or_else(|| ImportError::InvalidTensorData {
            fqn: fqn.to_string(),
            detail: "strided byte range overflows usize".to_string(),
        })?;
    if max_byte_end > raw_bytes.len() {
        return Err(ImportError::InvalidTensorData {
            fqn: fqn.to_string(),
            detail: format!(
                "strided view requires up to byte {max_byte_end}, exceeding storage size {}",
                raw_bytes.len()
            ),
        });
    }

    let mut out = vec![0u8; out_bytes];
    let rank = sizes.len();
    let mut coords = vec![0usize; rank];

    for dst_idx in 0..numel {
        let mut elem_offset = i128::from(storage_offset as u64);
        for d in 0..rank {
            let term = i128::from(coords[d] as u64)
                .checked_mul(strides[d] as i128)
                .ok_or_else(|| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: "strided coordinate multiplication overflow".to_string(),
                })?;
            elem_offset =
                elem_offset
                    .checked_add(term)
                    .ok_or_else(|| ImportError::InvalidTensorData {
                        fqn: fqn.to_string(),
                        detail: "strided element offset overflow".to_string(),
                    })?;
        }
        let elem_offset =
            usize::try_from(elem_offset).map_err(|_| ImportError::InvalidTensorData {
                fqn: fqn.to_string(),
                detail: format!(
                    "negative strided element offset {elem_offset} at index {coords:?}"
                ),
            })?;
        let src_start =
            elem_offset
                .checked_mul(elem_bytes)
                .ok_or_else(|| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: "source byte offset overflow".to_string(),
                })?;
        let src_end =
            src_start
                .checked_add(elem_bytes)
                .ok_or_else(|| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: "source byte end overflow".to_string(),
                })?;
        let dst_start =
            dst_idx
                .checked_mul(elem_bytes)
                .ok_or_else(|| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: "destination byte offset overflow".to_string(),
                })?;
        let dst_end =
            dst_start
                .checked_add(elem_bytes)
                .ok_or_else(|| ImportError::InvalidTensorData {
                    fqn: fqn.to_string(),
                    detail: "destination byte end overflow".to_string(),
                })?;
        out[dst_start..dst_end].copy_from_slice(&raw_bytes[src_start..src_end]);

        // Increment multi-dimensional coordinates in row-major order.
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < sizes[d] {
                break;
            }
            coords[d] = 0;
        }
    }

    Ok(out)
}

fn normalize_archive_path(raw: &str) -> String {
    raw.replace('\\', "/").trim_start_matches('/').to_string()
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Parse the ZIP32 / ZIP64 Central Directory from `reader`, returning `(entries, file_len)`.
fn parse_zip_directory<R: Read + Seek>(
    reader: &mut R,
) -> Result<(BTreeMap<String, ZipEntry>, u64)> {
    const EOCD_SIG: u32 = 0x0605_4b50;
    const Z64_LOC_SIG: u32 = 0x0706_4b50;
    const Z64_EOCD_SIG: u32 = 0x0606_4b50;
    const CD_SIG: u32 = 0x0201_4b50;

    let file_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|source| ImportError::Io { path: None, source })?;
    if file_len < 22 {
        return Err(ImportError::InvalidArchive {
            reason: format!("file is only {file_len} bytes, too small to be a ZIP container"),
            suggestion: "Ensure the input is a valid `.pt2` archive created by `torch.export.save()` or `package_pt2()`.".to_string(),
        });
    }

    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - tail_len as u64;
    reader
        .seek(SeekFrom::Start(tail_start))
        .map_err(|source| ImportError::Io { path: None, source })?;
    let mut tail = vec![0u8; tail_len];
    reader
        .read_exact(&mut tail)
        .map_err(|source| ImportError::Io { path: None, source })?;

    let eocd_rel = (0..=tail_len - 22)
        .rev()
        .find(|&pos| {
            read_u32_le(&tail, pos) == EOCD_SIG
                && pos + 22 + read_u16_le(&tail, pos + 20) as usize == tail_len
        })
        .ok_or_else(|| ImportError::InvalidArchive {
            reason: "End-of-Central-Directory record not found".to_string(),
            suggestion: "Ensure the input is a complete, uncorrupted `.pt2` ZIP archive."
                .to_string(),
        })?;

    let eocd_abs = tail_start + eocd_rel as u64;
    let mut cd_entries = u64::from(read_u16_le(&tail, eocd_rel + 10));
    let mut cd_size = u64::from(read_u32_le(&tail, eocd_rel + 12));
    let mut cd_offset = u64::from(read_u32_le(&tail, eocd_rel + 16));

    // Check for ZIP64 EOCD Locator immediately before EOCD.
    if eocd_abs >= 20 {
        let loc_abs = eocd_abs - 20;
        let mut loc_buf = [0u8; 20];
        reader
            .seek(SeekFrom::Start(loc_abs))
            .map_err(|source| ImportError::Io { path: None, source })?;
        reader
            .read_exact(&mut loc_buf)
            .map_err(|source| ImportError::Io { path: None, source })?;
        if read_u32_le(&loc_buf, 0) == Z64_LOC_SIG {
            let z64_eocd_off = read_u64_le(&loc_buf, 8);
            if z64_eocd_off
                .checked_add(56)
                .is_some_and(|end| end <= file_len)
            {
                let mut z64 = [0u8; 56];
                reader
                    .seek(SeekFrom::Start(z64_eocd_off))
                    .map_err(|source| ImportError::Io { path: None, source })?;
                reader
                    .read_exact(&mut z64)
                    .map_err(|source| ImportError::Io { path: None, source })?;
                if read_u32_le(&z64, 0) == Z64_EOCD_SIG {
                    cd_entries = read_u64_le(&z64, 32);
                    cd_size = read_u64_le(&z64, 40);
                    cd_offset = read_u64_le(&z64, 48);
                }
            }
        }
    }

    if cd_offset
        .checked_add(cd_size)
        .is_none_or(|end| end > file_len)
    {
        return Err(ImportError::InvalidArchive {
            reason: format!(
                "Central Directory range [{cd_offset}..+{cd_size}) exceeds archive size {file_len}"
            ),
            suggestion: "Verify the `.pt2` archive is not truncated or corrupted.".to_string(),
        });
    }

    let cd_size_usize = usize::try_from(cd_size).map_err(|_| ImportError::InvalidArchive {
        reason: format!("Central Directory size {cd_size} exceeds platform address space"),
        suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
    })?;
    reader
        .seek(SeekFrom::Start(cd_offset))
        .map_err(|source| ImportError::Io { path: None, source })?;
    let mut cd = vec![0u8; cd_size_usize];
    reader
        .read_exact(&mut cd)
        .map_err(|source| ImportError::Io { path: None, source })?;

    let mut entries = BTreeMap::new();
    let mut pos = 0usize;
    for idx in 0..cd_entries {
        if pos.checked_add(46).is_none_or(|end| end > cd.len()) || read_u32_le(&cd, pos) != CD_SIG {
            return Err(ImportError::InvalidArchive {
                reason: format!(
                    "malformed Central Directory header at entry #{idx} (offset {pos})"
                ),
                suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
            });
        }
        let compression_method = read_u16_le(&cd, pos + 10);
        let crc32 = read_u32_le(&cd, pos + 16);
        let mut compressed_size = u64::from(read_u32_le(&cd, pos + 20));
        let mut uncompressed_size = u64::from(read_u32_le(&cd, pos + 24));
        let name_len = read_u16_le(&cd, pos + 28) as usize;
        let extra_len = read_u16_le(&cd, pos + 30) as usize;
        let comment_len = read_u16_le(&cd, pos + 32) as usize;
        let mut local_header_offset = u64::from(read_u32_le(&cd, pos + 42));

        let name_start = pos + 46;
        let extra_start =
            name_start
                .checked_add(name_len)
                .ok_or_else(|| ImportError::InvalidArchive {
                    reason: format!("Central Directory entry #{idx} name length overflow"),
                    suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
                })?;
        let comment_start =
            extra_start
                .checked_add(extra_len)
                .ok_or_else(|| ImportError::InvalidArchive {
                    reason: format!("Central Directory entry #{idx} extra length overflow"),
                    suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
                })?;
        let next_pos =
            comment_start
                .checked_add(comment_len)
                .ok_or_else(|| ImportError::InvalidArchive {
                    reason: format!("Central Directory entry #{idx} comment length overflow"),
                    suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
                })?;
        if next_pos > cd.len() {
            return Err(ImportError::InvalidArchive {
                reason: format!("Central Directory entry #{idx} extends past directory end"),
                suggestion: "Verify the `.pt2` archive is not truncated.".to_string(),
            });
        }

        let raw_name = std::str::from_utf8(&cd[name_start..extra_start]).map_err(|err| {
            ImportError::InvalidArchive {
                reason: format!("ZIP entry #{idx} filename is not valid UTF-8: {err}"),
                suggestion: "Verify the `.pt2` archive uses UTF-8 record names.".to_string(),
            }
        })?;

        // Parse ZIP64 Extended Information Extra Field (0x0001) when 32-bit fields use 0xFFFF_FFFF sentinels.
        if uncompressed_size == 0xFFFF_FFFF
            || compressed_size == 0xFFFF_FFFF
            || local_header_offset == 0xFFFF_FFFF
        {
            let extra = &cd[extra_start..comment_start];
            let mut ep = 0usize;
            while ep + 4 <= extra.len() {
                let id = read_u16_le(extra, ep);
                let sz = read_u16_le(extra, ep + 2) as usize;
                let data_start = ep + 4;
                if data_start
                    .checked_add(sz)
                    .is_none_or(|end| end > extra.len())
                {
                    break;
                }
                if id == 0x0001 {
                    let mut p = data_start;
                    if uncompressed_size == 0xFFFF_FFFF && p + 8 <= data_start + sz {
                        uncompressed_size = read_u64_le(extra, p);
                        p += 8;
                    }
                    if compressed_size == 0xFFFF_FFFF && p + 8 <= data_start + sz {
                        compressed_size = read_u64_le(extra, p);
                        p += 8;
                    }
                    if local_header_offset == 0xFFFF_FFFF && p + 8 <= data_start + sz {
                        local_header_offset = read_u64_le(extra, p);
                    }
                    break;
                }
                ep = data_start + sz;
            }
        }

        entries.insert(
            normalize_archive_path(raw_name),
            ZipEntry {
                compression_method,
                crc32,
                compressed_size,
                uncompressed_size,
                local_header_offset,
            },
        );
        pos = next_pos;
    }

    Ok((entries, file_len))
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320u32;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn resolve_entry_data_offset<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    entries: &BTreeMap<String, ZipEntry>,
    normalized_key: &str,
) -> Result<(ZipEntry, u64)> {
    const LFH_SIG: u32 = 0x0403_4b50;

    let entry = *entries
        .get(normalized_key)
        .ok_or_else(|| ImportError::InvalidArchive {
            reason: format!("missing required PT2 archive entry '{normalized_key}'"),
            suggestion: "Verify the `.pt2` archive contains all files referenced by its model JSON and payload configs.".to_string(),
        })?;

    let lfh_end = entry
        .local_header_offset
        .checked_add(30)
        .filter(|&end| end <= file_len)
        .ok_or_else(|| ImportError::InvalidArchive {
            reason: format!(
                "Local File Header for '{normalized_key}' at offset {} exceeds archive size {file_len}",
                entry.local_header_offset
            ),
            suggestion: "Verify the `.pt2` archive is not truncated or corrupted.".to_string(),
        })?;

    reader
        .seek(SeekFrom::Start(entry.local_header_offset))
        .map_err(|source| ImportError::Io { path: None, source })?;
    let mut lfh = [0u8; 30];
    reader
        .read_exact(&mut lfh)
        .map_err(|source| ImportError::Io { path: None, source })?;
    if read_u32_le(&lfh, 0) != LFH_SIG {
        return Err(ImportError::InvalidArchive {
            reason: format!(
                "invalid Local File Header signature for entry '{normalized_key}' at offset {}",
                entry.local_header_offset
            ),
            suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
        });
    }
    let lfh_name_len = u64::from(read_u16_le(&lfh, 26));
    let lfh_extra_len = u64::from(read_u16_le(&lfh, 28));
    let data_offset = lfh_end
        .checked_add(lfh_name_len)
        .and_then(|o| o.checked_add(lfh_extra_len))
        .ok_or_else(|| ImportError::InvalidArchive {
            reason: format!("data offset overflow for entry '{normalized_key}'"),
            suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
        })?;
    let data_end = data_offset
        .checked_add(entry.compressed_size)
        .ok_or_else(|| ImportError::InvalidArchive {
            reason: format!("data end offset overflow for entry '{normalized_key}'"),
            suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
        })?;
    if data_end > file_len {
        return Err(ImportError::InvalidArchive {
            reason: format!(
                "entry '{normalized_key}' byte range [{data_offset}..{data_end}) exceeds archive size {file_len}"
            ),
            suggestion: "Verify the `.pt2` archive is not truncated or corrupted.".to_string(),
        });
    }
    Ok((entry, data_offset))
}

fn read_entry_bytes<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    entries: &BTreeMap<String, ZipEntry>,
    normalized_key: &str,
) -> Result<Vec<u8>> {
    let (entry, data_offset) =
        resolve_entry_data_offset(reader, file_len, entries, normalized_key)?;

    let comp_len =
        usize::try_from(entry.compressed_size).map_err(|_| ImportError::InvalidArchive {
            reason: format!("entry '{normalized_key}' compressed size exceeds platform usize"),
            suggestion: "Verify the `.pt2` archive is valid.".to_string(),
        })?;

    reader
        .seek(SeekFrom::Start(data_offset))
        .map_err(|source| ImportError::Io { path: None, source })?;
    let mut raw = vec![0u8; comp_len];
    reader
        .read_exact(&mut raw)
        .map_err(|source| ImportError::Io { path: None, source })?;

    let decoded = match entry.compression_method {
        0 => {
            if entry.compressed_size != entry.uncompressed_size {
                return Err(ImportError::InvalidArchive {
                    reason: format!(
                        "STORED entry '{normalized_key}' has mismatched compressed ({}) and uncompressed ({}) sizes",
                        entry.compressed_size, entry.uncompressed_size
                    ),
                    suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
                });
            }
            raw
        }
        8 => {
            let expected_len =
                usize::try_from(entry.uncompressed_size).map_err(|_| ImportError::InvalidArchive {
                    reason: format!(
                        "DEFLATE entry '{normalized_key}' uncompressed size {} exceeds platform usize",
                        entry.uncompressed_size
                    ),
                    suggestion: "Verify the `.pt2` archive is not corrupted.".to_string(),
                })?;
            // Bound decompression to `uncompressed_size + 1` bytes so malformed/bomb streams fail
            // cleanly without unbounded allocation.
            let mut out = Vec::with_capacity(expected_len.min(16 * 1024 * 1024));
            let decoder = DeflateDecoder::new(&raw[..]);
            let mut bounded = decoder.take(entry.uncompressed_size.saturating_add(1));
            bounded
                .read_to_end(&mut out)
                .map_err(|source| ImportError::Io { path: None, source })?;
            if out.len() as u64 != entry.uncompressed_size {
                return Err(ImportError::InvalidArchive {
                    reason: format!(
                        "DEFLATE entry '{normalized_key}' decoded to {} bytes, expected {} bytes",
                        out.len(),
                        entry.uncompressed_size
                    ),
                    suggestion: "Verify the `.pt2` archive is not corrupted or truncated."
                        .to_string(),
                });
            }
            out
        }
        other => {
            return Err(ImportError::InvalidArchive {
                reason: format!(
                    "unsupported ZIP compression method {other} for entry '{normalized_key}'"
                ),
                suggestion:
                    "Only uncompressed (STORED=0) and DEFLATE (8) ZIP entries are supported."
                        .to_string(),
            });
        }
    };

    if entry.crc32 != 0 {
        let actual_crc = crc32_ieee(&decoded);
        if actual_crc != entry.crc32 {
            return Err(ImportError::InvalidArchive {
                reason: format!(
                    "CRC32 checksum mismatch for entry '{normalized_key}': expected 0x{:08x}, computed 0x{actual_crc:08x}",
                    entry.crc32
                ),
                suggestion:
                    "The `.pt2` archive payload is corrupted; re-export or re-download the archive."
                        .to_string(),
            });
        }
    }

    Ok(decoded)
}

fn read_entry_string<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    entries: &BTreeMap<String, ZipEntry>,
    normalized_key: &str,
) -> Result<String> {
    let bytes = read_entry_bytes(reader, file_len, entries, normalized_key)?;
    String::from_utf8(bytes).map_err(|err| ImportError::InvalidArchive {
        reason: format!("entry '{normalized_key}' is not valid UTF-8: {err}"),
        suggestion: "Verify the `.pt2` archive metadata records are UTF-8 text.".to_string(),
    })
}
