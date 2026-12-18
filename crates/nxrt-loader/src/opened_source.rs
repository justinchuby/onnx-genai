//! Confined, pinned source capabilities for foreign-model preparation.
//! An open handle prevents path replacement from changing the loaded source; it
//! does not prevent in-place mutation. Artifacts must stay immutable while live.
use crate::{LoaderError, weights::RetainedExternalMapping};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use sha2::{Digest, Sha256};
use std::{
    fs::{File, Metadata},
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

/// Explicit load control retains its typed cause through LoaderError::source.
pub type SourceCheckError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, PartialEq, Eq)]
struct Stamp {
    length: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}
impl Stamp {
    fn of(m: &Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            length: m.len(),
            modified: m.modified().ok(),
            #[cfg(unix)]
            device: m.dev(),
            #[cfg(unix)]
            inode: m.ino(),
        }
    }
}
#[derive(Debug)]
struct Opened {
    root: PathBuf,
    path: PathBuf,
    member: PathBuf,
    label: String,
    file: File,
    stamp: Stamp,
}
/// Only open_confined can create this source-root/member proof. It opens a
/// metadata handle but reads no payload and establishes no mapping.
#[derive(Debug, Clone)]
pub struct OpenedWeightSource(Arc<Opened>);
fn invalid(message: impl Into<String>) -> LoaderError {
    LoaderError::GraphBuild(message.into())
}
fn portable(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 4096
        && !value.contains(['\\', ':'])
        && !value.chars().any(char::is_control)
        && value
            .split('/')
            .all(|p| !p.is_empty() && p != "." && p != "..")
}
fn relative_member(value: &Path) -> bool {
    !value.as_os_str().is_empty()
        && value.as_os_str().as_encoded_bytes().len() <= 4096
        && !value
            .as_os_str()
            .as_encoded_bytes()
            .iter()
            .any(u8::is_ascii_control)
        && value
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
}

impl OpenedWeightSource {
    pub fn open_confined(
        root: &Path,
        member: impl AsRef<Path>,
        logical_label: &str,
    ) -> Result<Self, LoaderError> {
        let member = member.as_ref();
        if !relative_member(member) || !portable(logical_label) {
            return Err(invalid(
                "opened weight source requires a relative confined OS member and portable logical label; remove absolute paths, traversal and control characters",
            ));
        }
        let root = root.canonicalize().map_err(|source| LoaderError::Io {
            path: root.to_path_buf(),
            source,
        })?;
        if !root.is_dir() {
            return Err(invalid(format!(
                "opened weight root '{}' is not a directory; choose the admitted source directory",
                root.display()
            )));
        }
        let path = root
            .join(member)
            .canonicalize()
            .map_err(|source| LoaderError::Io {
                path: root.join(member),
                source,
            })?;
        if !path.starts_with(&root) {
            return Err(invalid(format!(
                "opened weight member {member:?} escapes source root '{}'; use a regular member beneath that root",
                root.display()
            )));
        }
        let before = std::fs::metadata(&path).map_err(|source| LoaderError::Io {
            path: path.clone(),
            source,
        })?;
        if !before.is_file() || before.len() == 0 {
            return Err(invalid(format!(
                "opened weight member {member:?} must be a nonempty regular file; restore its complete immutable container"
            )));
        }
        let file = File::open(&path).map_err(|source| LoaderError::Io {
            path: path.clone(),
            source,
        })?;
        let opened = file.metadata().map_err(|source| LoaderError::Io {
            path: path.clone(),
            source,
        })?;
        let after = path.canonicalize().map_err(|source| LoaderError::Io {
            path: path.clone(),
            source,
        })?;
        if !after.starts_with(&root) || after != path || Stamp::of(&before) != Stamp::of(&opened) {
            return Err(invalid(format!(
                "opened weight member {member:?} changed during confinement/open; publish immutable artifacts atomically and retry"
            )));
        }
        let member = path
            .strip_prefix(&root)
            .map_err(|_| {
                invalid(
                    "opened source lost root containment; retry with an immutable source directory",
                )
            })?
            .to_path_buf();
        Ok(Self(Arc::new(Opened {
            root,
            path,
            member,
            label: logical_label.into(),
            file,
            stamp: Stamp::of(&opened),
        })))
    }
    pub fn root(&self) -> &Path {
        &self.0.root
    }
    pub fn path(&self) -> &Path {
        &self.0.path
    }
    pub fn member(&self) -> &Path {
        &self.0.member
    }
    pub fn logical_label(&self) -> &str {
        &self.0.label
    }
    pub fn length(&self) -> u64 {
        self.0.stamp.length
    }
    pub(crate) fn file(&self) -> &File {
        &self.0.file
    }
    /// Opened-file length/mtime/identity detect ordinary content modification,
    /// not hostile writes that restore timestamps. ctime/nlink are intentionally
    /// not content signals: unlinking/replacing a pathname must not redirect or
    /// invalidate an unchanged pinned source. The immutable-file contract applies.
    pub fn verify_unchanged(&self) -> Result<(), LoaderError> {
        let current =
            self.0
                .file
                .metadata()
                .map_err(|source| LoaderError::OpenedSourceValidation {
                    label: self.logical_label().into(),
                    source: Box::new(source),
                })?;
        if !current.is_file() || Stamp::of(&current) != self.0.stamp {
            return Err(self.validation_error(format!("source changed after opening (expected {} bytes, found {}); stop mutating live artifacts and retry preparation",self.length(),current.len())));
        }
        Ok(())
    }
    pub(crate) fn validation_error(&self, detail: impl Into<String>) -> LoaderError {
        LoaderError::OpenedSourceValidation {
            label: self.logical_label().into(),
            source: std::io::Error::new(std::io::ErrorKind::InvalidData, detail.into()).into(),
        }
    }
    /// Admit and map this exact file once, then hash every byte of the pinned
    /// file with a caller checkpoint before every bounded block and at EOF.
    pub fn admit_and_map(
        &self,
        admission: Arc<dyn ExternalMappingAdmission>,
        mut checkpoint: impl FnMut() -> Result<(), SourceCheckError>,
    ) -> Result<AdmittedWeightSource, LoaderError> {
        let check = |checkpoint: &mut dyn FnMut() -> Result<(), SourceCheckError>| {
            checkpoint().map_err(|source| LoaderError::OpenedSourceControl {
                label: self.logical_label().into(),
                source,
            })
        };
        check(&mut checkpoint)?;
        self.verify_unchanged()?;
        let mapping = RetainedExternalMapping::map_opened(self.clone(), admission)?;
        let mut hash = Sha256::new();
        const HASH_BLOCK_BYTES: usize = 64 * 1024;
        #[cfg(any(target_os = "macos", windows))]
        {
            // Hash through the same pinned descriptor so identity validation
            // does not fault cold weight pages into the long-lived mapping.
            let length = mapping.bytes().len();
            let mut buffer = vec![0; length.min(HASH_BLOCK_BYTES)];
            for offset in (0..length).step_by(HASH_BLOCK_BYTES) {
                check(&mut checkpoint)?;
                let block = &mut buffer[..(length - offset).min(HASH_BLOCK_BYTES)];
                read_digest_block(self.file(), block, offset as u64).map_err(|source| {
                    LoaderError::OpenedSourceValidation {
                        label: self.logical_label().into(),
                        source: Box::new(source),
                    }
                })?;
                hash.update(block);
            }
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        for block in mapping.bytes().chunks(HASH_BLOCK_BYTES) {
            check(&mut checkpoint)?;
            hash.update(block);
        }
        check(&mut checkpoint)?;
        self.verify_unchanged()?;
        Ok(AdmittedWeightSource {
            source: self.clone(),
            mapping,
            digest: hash.finalize().into(),
        })
    }
}

#[cfg(target_os = "macos")]
fn read_digest_block(file: &std::fs::File, block: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(block, offset)
}

#[cfg(windows)]
fn read_digest_block(
    file: &std::fs::File,
    mut block: &mut [u8],
    mut offset: u64,
) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !block.is_empty() {
        match file.seek_read(block, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "weight source ended at byte {offset} while hashing; restore the complete file"
                    ),
                ));
            }
            Ok(n) => {
                offset += n as u64;
                block = &mut block[n..];
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// One actual admitted map, its confined source and actual complete-byte SHA256.
/// Clones share backing and its original grant; no path opens or new payloads.
#[derive(Debug, Clone)]
pub struct AdmittedWeightSource {
    source: OpenedWeightSource,
    mapping: RetainedExternalMapping,
    digest: [u8; 32],
}
impl AdmittedWeightSource {
    pub fn source(&self) -> &OpenedWeightSource {
        &self.source
    }
    pub fn bytes(&self) -> &[u8] {
        self.mapping.bytes()
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn mapping(&self) -> &RetainedExternalMapping {
        &self.mapping
    }
    pub fn verify_unchanged(&self) -> Result<(), LoaderError> {
        self.source.verify_unchanged()
    }
    /// Convenience logical bound is the already admitted source length. Import
    /// entry points should choose their separate, smaller header policy below.
    pub fn gguf_index(&self) -> Result<AdmittedGgufIndex<'_>, LoaderError> {
        self.gguf_index_with_limits(self.bytes().len(), || Ok(()))
    }
    /// Scan the same mapped prefix without copying it. This bounds logical
    /// header bytes before indexing; parser/index allocations remain the
    /// caller's separate opaque metadata admission boundary.
    pub fn gguf_index_with_limits(
        &self,
        max_header_bytes: usize,
        mut checkpoint: impl FnMut() -> Result<(), SourceCheckError>,
    ) -> Result<AdmittedGgufIndex<'_>, LoaderError> {
        let header = self.gguf_header_with_limits(max_header_bytes, &mut checkpoint)?;
        let index = crate::gguf_index(header.prefix, header.file_len).map_err(|source| {
            LoaderError::OpenedSourceValidation {
                label: self.source.logical_label().into(),
                source: Box::new(source),
            }
        })?;
        checkpoint().map_err(|source| LoaderError::OpenedSourceControl {
            label: self.source.logical_label().into(),
            source,
        })?;
        self.verify_unchanged()?;
        Ok(AdmittedGgufIndex {
            source: self,
            index,
        })
    }
    /// Bounded discovery facts only. This is not standalone tensor/encoding
    /// admission; complete-source group resolution must still validate every
    /// member against the real split-zero quantization and alignment metadata.
    pub fn gguf_split_info_with_limits(
        &self,
        max_header_bytes: usize,
        mut checkpoint: impl FnMut() -> Result<(), SourceCheckError>,
    ) -> Result<Option<crate::GgufSplitInfo>, LoaderError> {
        let header = self.gguf_header_with_limits(max_header_bytes, &mut checkpoint)?;
        let info = crate::keyed_weights::gguf_member_split_info(header.prefix, header.file_len)
            .map_err(|source| LoaderError::OpenedSourceValidation {
                label: self.source.logical_label().into(),
                source: Box::new(source),
            })?;
        checkpoint().map_err(|source| LoaderError::OpenedSourceControl {
            label: self.source.logical_label().into(),
            source,
        })?;
        self.verify_unchanged()?;
        Ok(info)
    }
    fn gguf_header_with_limits(
        &self,
        max_header_bytes: usize,
        mut checkpoint: impl FnMut() -> Result<(), SourceCheckError>,
    ) -> Result<crate::GgufMemberHeader<'_>, LoaderError> {
        self.verify_unchanged()?;
        let mut header = MappedHeader {
            bytes: self.bytes(),
            position: 0,
            maximum: max_header_bytes,
            checkpoint: &mut checkpoint,
            control_failed: false,
        };
        let length = match crate::scan_gguf_header(&mut header) {
            Ok(length) => length,
            Err(error) => {
                return Err(if header.control_failed {
                    LoaderError::OpenedSourceControl {
                        label: self.source.logical_label().into(),
                        source: error.into_inner().unwrap_or_else(|| {
                            std::io::Error::other("header control error lost its typed cause")
                                .into()
                        }),
                    }
                } else {
                    LoaderError::OpenedSourceValidation {
                        label: self.source.logical_label().into(),
                        source: Box::new(error),
                    }
                });
            }
        };
        checkpoint().map_err(|source| LoaderError::OpenedSourceControl {
            label: self.source.logical_label().into(),
            source,
        })?;
        self.verify_unchanged()?;
        Ok(crate::GgufMemberHeader {
            prefix: &self.bytes()[..length],
            file_len: self.source.length(),
        })
    }
}
/// Borrowed canonical index sealed to its actual admitted source. Deref exposes
/// immutable facts without permitting a foreign index to replace its identity.
pub struct AdmittedGgufIndex<'a> {
    source: &'a AdmittedWeightSource,
    index: crate::GgufIndex<'a>,
}
impl std::fmt::Debug for AdmittedGgufIndex<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmittedGgufIndex")
            .field("source", &self.source.source().logical_label())
            .field("tensor_count", &self.index.tensors.len())
            .finish_non_exhaustive()
    }
}
impl AdmittedGgufIndex<'_> {
    pub fn source(&self) -> &AdmittedWeightSource {
        self.source
    }
}
impl<'a> std::ops::Deref for AdmittedGgufIndex<'a> {
    type Target = crate::GgufIndex<'a>;
    fn deref(&self) -> &Self::Target {
        &self.index
    }
}

#[cfg(test)]
mod tests;

struct MappedHeader<'a, 'c, C> {
    bytes: &'a [u8],
    position: usize,
    maximum: usize,
    checkpoint: &'c mut C,
    control_failed: bool,
}
impl<C: FnMut() -> Result<(), SourceCheckError>> crate::GgufHeaderSource
    for MappedHeader<'_, '_, C>
{
    fn read_exact_bytes(&mut self, length: usize) -> std::io::Result<&[u8]> {
        if let Err(error) = (self.checkpoint)() {
            self.control_failed = true;
            return Err(std::io::Error::other(error));
        }
        let end = self.position.checked_add(length).ok_or_else(|| {
            std::io::Error::other("mapped GGUF header byte count overflows; reduce header size")
        })?;
        if end > self.maximum {
            return Err(std::io::Error::other(format!(
                "mapped GGUF header demands byte {end} beyond max_header_bytes={}; admit a larger logical header limit or reduce metadata",
                self.maximum
            )));
        }
        let bytes=self.bytes.get(self.position..end).ok_or_else(||std::io::Error::new(std::io::ErrorKind::UnexpectedEof,"mapped GGUF header exceeds actual opened source length; restore a complete container"))?;
        self.position = end;
        Ok(bytes)
    }
    fn position(&self) -> usize {
        self.position
    }
}

pub(crate) mod gguf_group;
pub use gguf_group::AdmittedGgufGroup;
