//! One complete Native decoder/proposer frame. Parsing never changes live state.
use super::native_proposer_state::{NativeProposerPortableLayout, NativeProposerState};
use super::*;
use crate::native_decode::{NativePastPortableLayout, NativePastSnapshot, NativeStateFileLimits};
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"NXRTNC01";
const HEADER: u64 = 56;
const DIGEST: u64 = 32;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeManifest<'a> {
    tokens: std::borrow::Cow<'a, [TokenId]>,
    target: NativePastPortableLayout,
    proposer: NativeProposerPortableLayout,
}

pub(super) struct DecodedNativeBoundary {
    pub(super) tokens: Vec<TokenId>,
    pub(super) state: NativePastSnapshot,
    pub(super) proposer: NativeProposerState,
    pub(super) encoded_bytes: u64,
    pub(super) publication: crate::native_file_publication::NativeFilePublication,
}

fn add(a: u64, b: u64) -> anyhow::Result<u64> {
    a.checked_add(b).context(
        "complete Native state size overflows; reduce the retained target and proposer state",
    )
}
fn reserve(memory: &dyn MemoryGovernor, bytes: u64) -> anyhow::Result<MemoryLease> {
    super::native_session_snapshot::reserve(memory, bytes).context("admit complete Native state metadata before allocating; release Host/process headroom or reduce explicit file limits")
}
// Reuse the existing fixed allowance, rather than charging a second grant for
// the MTP runtime Box. Both the outer value and its fixed boxed body fit here;
// variable names/shapes/collections remain covered by the JSON expansion bound.
const _: () = assert!(
    std::mem::size_of::<NativeManifest<'static>>()
        + crate::native_speculative::NativeMtpPortableLayout::runtime_storage_bytes()
        <= 4096
);
fn raw_metadata_bound(bytes: u64) -> anyhow::Result<u64> {
    bytes
        .checked_mul(16)
        .and_then(|n| n.checked_add(4096))
        .context("Native complete metadata admission overflows; reduce max_manifest_bytes")
}
fn geometry(
    tokens: usize,
    materialized: usize,
    limits: NativeStateFileLimits,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        tokens <= limits.max_tokens && materialized <= tokens && tokens - materialized <= 1,
        "Native logical history {tokens} and materialized cursor {materialized} disagree or exceed max_tokens {}; restore a complete committed decoder boundary with at most one pending token",
        limits.max_tokens
    );
    Ok(())
}
struct JsonCount(u64);
impl Write for JsonCount {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("Native manifest byte count overflows"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
struct PayloadWriter<'a, W> {
    output: &'a mut W,
    hash: Sha256,
    remaining: u64,
}
impl<W: Write> Write for PayloadWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() as u64 > self.remaining {
            return Err(std::io::Error::other(
                "Native participant writes beyond its declared payload boundary",
            ));
        }
        let n = self.output.write(bytes)?;
        self.hash.update(&bytes[..n]);
        self.remaining -= n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.output.flush()
    }
}
struct PayloadReader<'a, R> {
    input: &'a mut R,
    hash: Sha256,
}
impl<R: Read> Read for PayloadReader<'_, R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let n = self.input.read(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
}

impl Engine {
    pub(super) fn write_native_boundary(
        &self,
        state: &NativePastSnapshot,
        proposer: &NativeProposerState,
        tokens: &[TokenId],
        writer: &mut impl Write,
        limits: NativeStateFileLimits,
    ) -> anyhow::Result<u64> {
        limits.validate()?;
        self.require_native_file_participants()?;
        let native = self
            .native_session
            .as_ref()
            .context("Native decoder disappeared before complete state export; reload the model")?;
        let identity = native
            .state_identity
            .context("Native state files are disabled; reload with native_state_files=Required")?;
        geometry(tokens.len(), state.len(), limits)?;
        proposer.validate(self.native_proposer.as_ref())?;
        proposer.validate_history(tokens)?;
        let manifest = NativeManifest {
            tokens: std::borrow::Cow::Borrowed(tokens),
            target: state.portable_layout(limits, self.governor.memory())?,
            proposer: proposer.portable_layout(
                self.native_proposer.as_ref(),
                limits,
                self.governor.memory(),
            )?,
        };
        manifest.proposer.validate_history(tokens)?;
        let target_bytes = manifest.target.payload_bytes()?;
        let proposer_bytes = manifest.proposer.payload_bytes()?;
        let payload_bytes = add(target_bytes, proposer_bytes)?;
        // Only descriptor JSON is counted here. KV/semantic payload is written once.
        let mut count = JsonCount(0);
        serde_json::to_writer(&mut count, &manifest)
            .context("count complete Native target/proposer manifest")?;
        let json_bytes = count.0;
        anyhow::ensure!(
            json_bytes > 0 && json_bytes <= limits.max_manifest_bytes,
            "complete Native manifest requires {json_bytes} bytes but max_manifest_bytes is {}; increase the explicit bound or reduce retained state",
            limits.max_manifest_bytes
        );
        let total = add(add(add(HEADER, json_bytes)?, payload_bytes)?, DIGEST)?;
        anyhow::ensure!(
            total <= limits.max_bytes,
            "complete Native state requires {total} bytes but max_bytes is {}; increase the explicit bound or reduce target/proposer state",
            limits.max_bytes
        );
        let _scratch = reserve(self.governor.memory(), raw_metadata_bound(json_bytes)?)?;
        let mut json = Vec::new();
        json.try_reserve_exact(usize::try_from(json_bytes)?)
            .context("allocate admitted Native complete manifest buffer")?;
        serde_json::to_writer(&mut json, &manifest).context("encode complete Native manifest")?;
        anyhow::ensure!(
            json.len() as u64 == json_bytes,
            "Native complete manifest changed while encoding; capture a fresh closed boundary"
        );
        let mut header = [0u8; HEADER as usize];
        header[..8].copy_from_slice(MAGIC);
        header[8..40].copy_from_slice(&identity);
        header[40..48].copy_from_slice(&json_bytes.to_le_bytes());
        header[48..56].copy_from_slice(&payload_bytes.to_le_bytes());
        let mut hash = Sha256::new();
        hash.update(header);
        hash.update(&json);
        writer.write_all(&header).context("write complete Native state header; check storage space and permissions, discard the partial staged file and retry")?;
        writer.write_all(&json).context("write complete Native manifest; check storage space and permissions, discard the partial staged file and retry")?;
        let mut stream = PayloadWriter {
            output: writer,
            hash,
            remaining: target_bytes,
        };
        anyhow::ensure!(
            state.write_portable_payload(&manifest.target, &mut stream)? == target_bytes
                && stream.remaining == 0,
            "Native target payload did not fill its declared boundary; discard the staged file and capture again"
        );
        stream.remaining = proposer_bytes;
        anyhow::ensure!(
            proposer.write_portable_payload(&manifest.proposer, &mut stream)? == proposer_bytes
                && stream.remaining == 0,
            "Native proposer payload did not fill its declared boundary; discard the staged file and capture again"
        );
        let digest = stream.hash.finalize();
        writer.write_all(&digest).context("write complete Native state checksum; check storage space and permissions, discard the partial staged file and retry")?;
        Ok(total)
    }

    pub(super) fn read_complete_native_boundary(
        &self,
        reader: &mut impl Read,
        limits: NativeStateFileLimits,
    ) -> anyhow::Result<DecodedNativeBoundary> {
        limits.validate()?;
        self.require_native_file_participants()?;
        let native = self
            .native_session
            .as_ref()
            .context("Native decoder is unavailable; reload the model")?;
        let identity = native
            .state_identity
            .context("Native state files are disabled; reload with native_state_files=Required")?;
        let mut header = [0u8; HEADER as usize];
        reader
            .read_exact(&mut header)
            .context("read complete Native state header; restore an intact NXRTNC01 file")?;
        anyhow::ensure!(
            &header[..8] == MAGIC,
            "Native state magic/version is unsupported; restore a file produced by this runtime's NXRTNC01 codec"
        );
        anyhow::ensure!(
            header[8..40] == identity,
            "Native state model identity differs from the fixed-at-load model/tokenizer/metadata package; restore using the original package"
        );
        let json_bytes = u64::from_le_bytes(header[40..48].try_into()?);
        let payload_bytes = u64::from_le_bytes(header[48..56].try_into()?);
        let total = add(add(add(HEADER, json_bytes)?, payload_bytes)?, DIGEST)?;
        anyhow::ensure!(
            json_bytes > 0 && json_bytes <= limits.max_manifest_bytes && total <= limits.max_bytes,
            "Native complete header exceeds manifest/combined byte limits: manifest={json_bytes}, total={total}, limits={limits:?}; supply an intact bounded state file"
        );
        let raw = Arc::new(reserve(
            self.governor.memory(),
            raw_metadata_bound(json_bytes)?,
        )?);
        let mut json = Vec::new();
        json.try_reserve_exact(usize::try_from(json_bytes)?)
            .context("allocate admitted complete Native manifest")?;
        json.resize(usize::try_from(json_bytes)?, 0);
        reader
            .read_exact(&mut json)
            .context("read complete Native manifest; restore an intact state file")?;
        let manifest: NativeManifest<'static> = serde_json::from_slice(&json).context(
            "parse bounded complete Native target/proposer manifest; restore an intact state file",
        )?;
        geometry(
            manifest.tokens.len(),
            manifest.target.materialized_tokens(),
            limits,
        )?;
        let tokenizer = self.require_tokenizer()?;
        for (index, token) in manifest.tokens.iter().enumerate() {
            anyhow::ensure!(
                tokenizer.inner().id_to_token(*token).is_some(),
                "Native state token[{index}]={token} is absent from the loaded tokenizer vocabulary; restore the original package's state"
            );
        }
        manifest.proposer.validate_history(&manifest.tokens)?;
        let target_bytes = manifest.target.payload_bytes()?;
        let proposer_bytes = manifest.proposer.payload_bytes()?;
        anyhow::ensure!(
            add(target_bytes, proposer_bytes)? == payload_bytes,
            "Native complete target/proposer payload length inventory disagrees with its header; restore an intact file"
        );
        // Every loaded participant is checked before the first payload byte.
        let target_proof =
            native.validate_portable_layout(manifest.target, limits, self.governor.memory())?;
        let proposer_proof = NativeProposerState::validate_portable_layout(
            self.native_proposer.as_ref(),
            native,
            manifest.proposer,
            limits,
            self.governor.memory(),
        )?;
        let mut hash = Sha256::new();
        hash.update(header);
        hash.update(&json);
        drop(json);
        let mut stream = PayloadReader {
            input: reader,
            hash,
        };
        let publication = crate::native_file_publication::NativeFilePublication::new(
            &self.processor_allocation_scope()?,
        )?;
        let mut target_reader = (&mut stream).take(target_bytes);
        let state = native.read_portable_payload(
            target_proof,
            &mut target_reader,
            self.governor.memory(),
            Arc::clone(&raw),
            publication.read_lease(),
        )?;
        anyhow::ensure!(
            target_reader.limit() == 0,
            "Native target codec left unread bytes in its declared payload; restore an intact file"
        );
        let mut proposer_reader = (&mut stream).take(proposer_bytes);
        let proposer = NativeProposerState::read_portable_payload(
            self.native_proposer.as_ref(),
            native,
            proposer_proof,
            &mut proposer_reader,
            self.governor.memory(),
            Arc::clone(&raw),
            publication.read_lease(),
        )?;
        anyhow::ensure!(
            proposer_reader.limit() == 0,
            "Native proposer codec left unread bytes in its declared payload; restore an intact file"
        );
        proposer.validate_history(&manifest.tokens)?;
        let actual = stream.hash.finalize();
        let mut expected = [0u8; DIGEST as usize];
        reader
            .read_exact(&mut expected)
            .context("read complete Native state checksum; restore an intact state file")?;
        anyhow::ensure!(
            actual.as_slice() == expected,
            "Native complete state checksum mismatch; restore an intact file without modifying target/proposer payloads"
        );
        let mut extra = [0u8; 1];
        anyhow::ensure!(
            reader
                .read(&mut extra)
                .context("verify exact end of Native state file")?
                == 0,
            "Native complete state has trailing data; restore exactly one complete state frame"
        );
        Ok(DecodedNativeBoundary {
            tokens: manifest.tokens.into_owned(),
            state,
            proposer,
            encoded_bytes: total,
            publication,
        })
    }
}
