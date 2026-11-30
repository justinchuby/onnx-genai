//! Forward-only, request-funded GGUF header staging. Physical allocation and
//! its grant have one owner; geometric replacement funds old + new backing
//! before copying. No tensor payload or alignment padding is read.
use super::{Holder, MemoryGovernor, MemoryLease};
use onnx_runtime_loader::GgufHeaderSource;
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    fs::File,
    io::{self, Read},
    ptr::NonNull,
};

struct Backing {
    pointer: NonNull<u8>,
    layout: Layout,
    // Explicit Drop below deallocates storage while its grant is still alive.
    _lease: MemoryLease,
}
impl Backing {
    fn allocate(capacity: usize, authority: &dyn MemoryGovernor) -> io::Result<Self> {
        let layout = Layout::array::<u8>(capacity).map_err(|_| {
            io::Error::other(
                "GGUF header capacity exceeds addressable storage; reduce the container header",
            )
        })?;
        let lease = authority
            .reserve(
                onnx_runtime_memory_api::Tier::Host,
                u64::try_from(capacity).map_err(io::Error::other)?,
                Holder::CpuDerivedWeights.role(),
                Holder::CpuDerivedWeights.id(),
            )
            .map_err(io::Error::other)?;
        // SAFETY: nonzero checked layout. Admission precedes this allocation;
        // an allocator refusal returns an error and drops the grant.
        let pointer = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or_else(|| io::Error::other(format!("allocate admitted GGUF header {capacity} bytes; release Host storage or use a smaller header")))?;
        Ok(Self {
            pointer,
            layout,
            _lease: lease,
        })
    }
}
impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: unique original allocation with its exact layout; never
        // exposed through a detachable owner. The grant drops after this call.
        unsafe {
            dealloc(self.pointer.as_ptr(), self.layout);
        }
    }
}

pub(super) struct HeaderSource<'a> {
    backing: Option<Backing>,
    file: File,
    length: usize,
    file_len: usize,
    authority: &'a dyn MemoryGovernor,
    poisoned: bool,
}
impl<'a> HeaderSource<'a> {
    /// `file` must be an opened regular file at byte zero. The caller retains
    /// its identity/length; no path reopen, mapping, probe retry or payload read.
    pub(super) fn new(file: File, authority: &'a dyn MemoryGovernor) -> io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::other(
                "GGUF header source must be a regular opened file; use a package-owned container",
            ));
        }
        let file_len = usize::try_from(metadata.len()).map_err(io::Error::other)?;
        use std::io::Seek;
        let mut file = file;
        if file.stream_position()? != 0 {
            return Err(io::Error::other(
                "GGUF header source must start at byte zero; rewind the opened file before inspection",
            ));
        }
        Ok(Self {
            backing: None,
            file,
            length: 0,
            file_len,
            authority,
            poisoned: false,
        })
    }
    pub(super) fn bytes(&self) -> &[u8] {
        match &self.backing {
            None => &[],
            Some(backing) => {
                // SAFETY: the backing is initialized, uniquely held and live;
                // length never exceeds its admitted capacity.
                unsafe { std::slice::from_raw_parts(backing.pointer.as_ptr(), self.length) }
            }
        }
    }
    pub(super) fn file_len(&self) -> u64 {
        self.file_len as u64
    }
    fn grow(&mut self, end: usize) -> io::Result<()> {
        if self
            .backing
            .as_ref()
            .is_some_and(|b| b.layout.size() >= end)
        {
            return Ok(());
        }
        let capacity = end
            .checked_next_power_of_two()
            .unwrap_or(self.file_len)
            .min(self.file_len);
        let next = Backing::allocate(capacity, self.authority)?;
        if let Some(old) = &self.backing {
            // SAFETY: disjoint live allocations, initialized prefix length is
            // within each backing. Both grants remain live throughout copying.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    old.pointer.as_ptr(),
                    next.pointer.as_ptr(),
                    self.length,
                );
            }
        }
        self.backing = Some(next);
        Ok(())
    }
}
impl GgufHeaderSource for HeaderSource<'_> {
    fn read_exact_bytes(&mut self, length: usize) -> io::Result<&[u8]> {
        if self.poisoned {
            return Err(io::Error::other(
                "GGUF header source encountered a partial I/O failure; reopen and inspect the source from byte zero before retrying",
            ));
        }
        let start = self.length;
        let end = start.checked_add(length).ok_or_else(|| {
            io::Error::other("GGUF header read length overflow; repair the container header")
        })?;
        if end > self.file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "GGUF header requests byte {end} beyond opened file length {}; restore a complete container",
                    self.file_len
                ),
            ));
        }
        if length == 0 {
            return Ok(&[]);
        }
        // Reservation failure has not advanced the cursor or changed the old
        // owner. Partial I/O is different and poisons this forward-only reader.
        self.grow(end)?;
        let pointer = self
            .backing
            .as_ref()
            .expect("admitted nonempty header")
            .pointer;
        // SAFETY: exclusive self owns the complete initialized allocation;
        // checked range fits its capacity and no earlier slice remains live.
        let bytes = unsafe { std::slice::from_raw_parts_mut(pointer.as_ptr().add(start), length) };
        if let Err(error) = self.file.read_exact(bytes) {
            self.poisoned = true;
            return Err(error);
        }
        self.length = end;
        Ok(&self.bytes()[start..end])
    }
    fn position(&self) -> usize {
        self.length
    }
}

/// Hash the framing prefix of the materializer's own opened bytes. Reusing the
/// canonical scanner prevents a second interpretation of where payload starts.
pub(super) fn digest(bytes: &[u8]) -> anyhow::Result<[u8; 32]> {
    struct Slice<'a> {
        bytes: &'a [u8],
        position: usize,
    }
    impl GgufHeaderSource for Slice<'_> {
        fn read_exact_bytes(&mut self, length: usize) -> io::Result<&[u8]> {
            let end = self
                .position
                .checked_add(length)
                .ok_or_else(|| io::Error::other("GGUF materialized header length overflow"))?;
            let data = self.bytes.get(self.position..end).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "GGUF materialized source has a truncated header",
                )
            })?;
            self.position = end;
            Ok(data)
        }
        fn position(&self) -> usize {
            self.position
        }
    }
    let mut source = Slice { bytes, position: 0 };
    let length = onnx_runtime_loader::scan_gguf_header(&mut source)?;
    Ok(super::content_digest(&bytes[..length]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_loader::scan_gguf_header;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
    use std::io::{Seek, Write};

    fn fixture() -> (tempfile::NamedTempFile, usize) {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let name = "literal.weight.lora_a";
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&32u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        file.write_all(&bytes).unwrap();
        // Real sparse payload dwarfs the Host quota; neither it nor alignment
        // padding belongs to the header staging owner.
        file.as_file_mut().set_len(1 << 26).unwrap();
        file.as_file_mut().rewind().unwrap();
        (file, bytes.len())
    }

    #[test]
    fn gguf_header_staging_reads_no_payload_and_refunds_its_exact_backing() {
        let (file, header_len) = fixture();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 4096, 0));
        let mut source = HeaderSource::new(file.reopen().unwrap(), &books).unwrap();
        assert_eq!(scan_gguf_header(&mut source).unwrap(), header_len);
        assert_eq!(source.file.stream_position().unwrap(), header_len as u64);
        let capacity = source.backing.as_ref().unwrap().layout.size();
        assert_eq!(books.used(Tier::Host), capacity as u64);
        assert!(capacity < 4096 && source.file_len() == 1 << 26);
        let index = onnx_runtime_loader::gguf_index(source.bytes(), source.file_len()).unwrap();
        assert_eq!(
            index.tensors["literal.weight.lora_a"].storage.shape,
            [2, 32]
        );
        drop(index);
        drop(source);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn gguf_header_staging_admits_replacement_peak_before_read_and_retries_fresh() {
        let (file, header_len) = fixture();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 8, 0));
        let mut source = HeaderSource::new(file.reopen().unwrap(), &books).unwrap();
        assert_eq!(source.read_exact_bytes(4).unwrap(), b"GGUF");
        let error = source.read_exact_bytes(4).unwrap_err();
        assert!(error.get_ref().is_some(), "{error}");
        assert_eq!(source.position(), 4);
        assert_eq!(source.file.stream_position().unwrap(), 4);
        assert_eq!(source.bytes(), b"GGUF");
        assert_eq!(books.used(Tier::Host), 4);
        drop(source);
        assert_eq!(books.used(Tier::Host), 0);
        let books = LedgerGovernor::new(LeaseLedger::new(0, 4096, 0));
        let mut source = HeaderSource::new(file.reopen().unwrap(), &books).unwrap();
        assert_eq!(scan_gguf_header(&mut source).unwrap(), header_len);
    }

    #[test]
    fn gguf_header_partial_io_cannot_resume_as_a_normal_reader() {
        let (file, _) = fixture();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 4096, 0));
        let mut source = HeaderSource::new(file.reopen().unwrap(), &books).unwrap();
        file.as_file().set_len(2).unwrap();
        assert_eq!(
            source.read_exact_bytes(4).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        let error = source.read_exact_bytes(1).unwrap_err().to_string();
        assert!(
            error.contains("partial I/O") && error.contains("byte zero"),
            "{error}"
        );
        drop(source);
        assert_eq!(books.used(Tier::Host), 0);
    }
}
