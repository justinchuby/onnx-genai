//! Resolved streaming contracts for token-local transforms and byte decoders.
use crate::tokenization::{SpecialTokenHandling, has_byte_decoder};
use anyhow::{Context, ensure};
use onnx_genai_model_io::Tokenizer;
use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    sync::Arc,
};
use tokenizers::{Decoder as _, decoders::DecoderWrapper};

/// Explicit decoder boundaries establish how token units become a stream.
/// Fuse joins already valid UTF8 strings; it never assigns byte-fallback meaning
/// to their spellings. The same facts drive admission, sizing and compilation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamBoundary {
    ByteFallback,
    ByteLevel,
    FusedText,
}
impl StreamBoundary {
    fn fused(self) -> bool {
        !matches!(self, Self::ByteFallback)
    }
}
fn stream_boundary(stage: &DecoderWrapper) -> Option<StreamBoundary> {
    match stage {
        DecoderWrapper::ByteFallback(_) => Some(StreamBoundary::ByteFallback),
        DecoderWrapper::ByteLevel(_) => Some(StreamBoundary::ByteLevel),
        DecoderWrapper::Fuse(_) => Some(StreamBoundary::FusedText),
        _ => None,
    }
}
struct StreamCapability {
    boundary: Option<StreamBoundary>,
    fused: bool,
    literal: bool,
    supported: bool,
}
impl StreamCapability {
    fn resolve(decoder: &DecoderWrapper) -> anyhow::Result<Self> {
        fn visit(stage: &DecoderWrapper, facts: &mut StreamCapability) -> anyhow::Result<()> {
            if let DecoderWrapper::Sequence(sequence) = stage {
                for stage in sequence.get_decoders() {
                    visit(stage, facts)?;
                }
                return Ok(());
            }
            if let Some(boundary) = stream_boundary(stage) {
                if facts.boundary.is_none() {
                    facts.boundary = Some(boundary);
                    facts.fused = boundary.fused();
                } else if boundary == StreamBoundary::FusedText {
                    facts.fused = true;
                } else {
                    facts.supported = false;
                }
                return Ok(());
            }
            match stage {
                DecoderWrapper::Replace(_) | DecoderWrapper::Strip(_)
                    if facts.boundary.is_none() => {}
                DecoderWrapper::Strip(strip)
                    if facts.fused || (strip.start == 0 && strip.stop == 0) => {}
                DecoderWrapper::Replace(replace) if facts.fused => {
                    if matches!(
                        replacement_kind(replace)?,
                        ReplacePatternKind::Literal | ReplacePatternKind::Empty
                    ) {
                        facts.literal = true;
                    } else {
                        facts.supported = false;
                    }
                }
                _ => facts.supported = false,
            }
            Ok(())
        }
        let mut facts = Self {
            boundary: None,
            fused: false,
            literal: false,
            supported: true,
        };
        visit(decoder, &mut facts)?;
        Ok(facts)
    }
    fn streamable(&self) -> bool {
        self.boundary.is_some() && self.supported
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "{path} exceeded its {limit}-byte transform-work budget; simplify the literal decoder chain or reduce candidate/output work"
)]
pub(crate) struct StreamWorkExceeded {
    path: String,
    limit: usize,
}
pub(crate) struct StreamWork {
    remaining: usize,
    limit: usize,
    matcher: Option<Arc<fancy_regex::budget::ExecutionBudget>>,
}
impl StreamWork {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            remaining: limit,
            limit,
            matcher: None,
        }
    }
    pub(crate) fn with_matcher_budget(
        limit: usize,
        matcher: Arc<fancy_regex::budget::ExecutionBudget>,
    ) -> Self {
        Self {
            remaining: limit,
            limit,
            matcher: Some(matcher),
        }
    }
    pub(crate) fn matcher_budget(
        &self,
    ) -> anyhow::Result<Arc<fancy_regex::budget::ExecutionBudget>> {
        self.matcher.clone().context("contextual Regex stream is missing its actual caller work/allocation authority; prepare an owned decoder and pass its StreamWork before matching")
    }
    pub(crate) fn charge(&mut self, bytes: usize, path: &str) -> anyhow::Result<()> {
        if bytes > self.remaining {
            return Err(StreamWorkExceeded {
                path: path.into(),
                limit: self.limit,
            }
            .into());
        }
        if let Some(matcher) = &self.matcher {
            matcher.charge_work(bytes as u64)?;
        }
        self.remaining -= bytes;
        Ok(())
    }
    pub(crate) fn copies(&mut self, bytes: usize, times: usize, path: &str) -> anyhow::Result<()> {
        let bytes = bytes
            .checked_mul(times)
            .with_context(|| format!("{path} work-size overflow"))?;
        self.charge(bytes, path)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BytePieceKind {
    Text,
    FallbackBytes,
    Skipped,
    TokenEvent {
        skipped: bool,
        boundary: onnx_genai_model_io::TokenEventBoundaryRole,
    },
}
impl BytePieceKind {
    fn lexical(self) -> Self {
        match self {
            Self::TokenEvent { skipped: true, .. } => Self::Skipped,
            Self::TokenEvent { skipped: false, .. } => Self::Text,
            kind => kind,
        }
    }
}
#[derive(Clone)]
struct BoundaryStream {
    state: onnx_genai_model_io::TokenEventBoundaryState,
    // Shared immutable bytes are admitted once with the catalogue. A step only
    // retains a pending bit; it never copies a token into mutable backing.
    eos: Arc<[u8]>,
    eos_skipped: bool,
}

// A search clones states from one immutable contract. Compare its catalogue
// identity, never scan a potentially long EOS spelling during state hashing.
// Distinct contracts stay distinct even when their byte contents happen to match.
impl PartialEq for BoundaryStream {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
            && self.eos_skipped == other.eos_skipped
            && Arc::ptr_eq(&self.eos, &other.eos)
    }
}
impl Eq for BoundaryStream {}
impl std::hash::Hash for BoundaryStream {
    fn hash<H: std::hash::Hasher>(&self, hasher: &mut H) {
        std::hash::Hash::hash(&self.state, hasher);
        std::hash::Hash::hash(&self.eos_skipped, hasher);
        std::hash::Hash::hash(&Arc::as_ptr(&self.eos).cast::<u8>(), hasher);
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum TokenEventTextIdentityUnavailable {
    #[error(
        "Lark model-token terminals require a byte decoder without contextual Strip/Replace transforms; use textual grammar rules or a token-event-aware projection executor"
    )]
    ContextTransform,
    #[error(
        "Lark model-token terminal vocabulary token {token_id} has incomplete or invalid UTF-8 bytes ({source}); canonical fallback replacement needs a synchronized UTF-8/token-event executor, so use textual grammar rules for this decoder"
    )]
    NonUtf8Piece {
        token_id: usize,
        #[source]
        source: std::str::Utf8Error,
    },
}

pub(crate) struct ByteStreamContract {
    pub(crate) sampled_vocabulary: Option<crate::pipeline::token_policy::SelectionVocabulary>,
    pub(crate) pieces: crate::tokenization::TokenRows<Vec<u8>>,
    pub(crate) kinds: crate::tokenization::TokenRows<BytePieceKind>,
    boundary: Option<BoundaryStream>,
    transforms: Vec<StreamTransformSpec>,
    _contextual_funding: Option<Arc<crate::ProcessorExternalAdmission>>,
    intermediate_limit: Option<usize>,
}

#[derive(Clone)]
enum StreamTransformSpec {
    TokenPrefix(onnx_genai_model_io::TokenEventPrefixState),
    StripDomain(Arc<crate::strip_domain::StripDomainSpec>),
    Fallback,
    Utf8,
    Replace(Arc<LiteralReplacement>),
    EmptyInsertion(Arc<EmptyInsertion>),
    Regex(Arc<crate::regex_replace::RegexReplacement>),
    Initial {
        character: char,
        count: NonZeroUsize,
    },
    Trailing {
        character: char,
        count: NonZeroUsize,
    },
}

struct FallbackBytes {
    bytes: Vec<u8>,
    // Shared payload backing must die before its unique original reservation.
    _reservation: Option<fancy_regex::budget::BackingReservation>,
}
impl std::ops::Deref for FallbackBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}
impl PartialEq for FallbackBytes {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}
impl Eq for FallbackBytes {}
#[derive(Clone, Default)]
enum FallbackRun {
    #[default]
    Empty,
    Buffered {
        bytes: Arc<FallbackBytes>,
        digest: u64,
    },
    Invalid {
        length: NonZeroUsize,
    },
}
impl FallbackRun {
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Buffered { bytes, .. } => bytes.len(),
            Self::Invalid { length } => length.get(),
        }
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn output_length(&self) -> anyhow::Result<usize> {
        if let Self::Buffered { bytes, .. } = self
            && std::str::from_utf8(bytes).is_ok()
        {
            return Ok(bytes.len());
        }
        self.len()
            .checked_mul(3)
            .context("ByteFallback replacement byte count overflow")
    }
    fn appended(&self, bytes: &[u8], limit: usize, work: &StreamWork) -> anyhow::Result<Self> {
        let length = self
            .len()
            .checked_add(bytes.len())
            .context("ByteFallback run size overflow")?;
        ensure!(
            length <= limit,
            "ByteFallback run exceeds its {limit}-byte retained response budget; increase buffer or end the byte run"
        );
        let (previous, digest): (&[u8], u64) = match self {
            Self::Empty => (&[], 14695981039346656037),
            Self::Invalid { length: previous } => {
                return Ok(Self::Invalid {
                    length: previous
                        .checked_add(bytes.len())
                        .context("ByteFallback invalid run size overflow")?,
                });
            }
            Self::Buffered { bytes, digest } => (bytes, *digest),
        };
        if length == 0 {
            return Ok(Self::Empty);
        }
        // Keep admission inside the shared object, never in an independently
        // cloned search node: the last Arc drops actual bytes before refund.
        let reservation = work
            .matcher
            .as_ref()
            .map(|budget| budget.reserve_backing(length))
            .transpose()?;
        let mut next = Vec::new();
        next.try_reserve_exact(length).context("reserve bounded ByteFallback run before append; free host memory or shorten generation")?;
        ensure!(
            next.capacity() == length,
            "ByteFallback allocator capacity {} exceeds pre-admitted length {length}; report allocator/source mismatch",
            next.capacity()
        );
        next.extend_from_slice(previous);
        next.extend_from_slice(bytes);
        if std::str::from_utf8(&next).is_err_and(|error| error.error_len().is_some()) {
            return Ok(Self::Invalid {
                length: NonZeroUsize::new(length)
                    .context("invalid UTF8 run must contain at least one byte")?,
            });
        }
        let digest = bytes.iter().fold(digest, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(1099511628211)
        });
        Ok(Self::Buffered {
            bytes: Arc::new(FallbackBytes {
                bytes: next,
                _reservation: reservation,
            }),
            digest,
        })
    }
}
impl PartialEq for FallbackRun {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Empty, Self::Empty) => true,
            (Self::Invalid { length: a }, Self::Invalid { length: b }) => a == b,
            (
                Self::Buffered {
                    bytes: a,
                    digest: ad,
                },
                Self::Buffered {
                    bytes: b,
                    digest: bd,
                },
            ) => ad == bd && (Arc::ptr_eq(a, b) || a == b),
            _ => false,
        }
    }
}
impl Eq for FallbackRun {}
impl std::hash::Hash for FallbackRun {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Self::Empty => (2u8, 0usize).hash(state),
            Self::Buffered { bytes, digest } => (0u8, bytes.len(), digest).hash(state),
            Self::Invalid { length } => (1u8, length).hash(state),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReplacePatternKind {
    Literal,
    Empty,
    Regex,
}
#[derive(Clone, Copy)]
enum ProbeMode {
    Root,
    Pattern,
    Text,
    RegexText,
    Content,
}
#[derive(Debug)]
pub(crate) struct ProbeError;
impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "unexpected canonical Replace serialization; use a supported tokenizers version",
        )
    }
}
impl std::error::Error for ProbeError {}
impl serde::ser::Error for ProbeError {
    fn custom<T: std::fmt::Display>(_: T) -> Self {
        Self
    }
}
struct PatternProbe {
    mode: ProbeMode,
    kind: Option<ReplacePatternKind>,
    pattern_bytes: Option<usize>,
    content_bytes: Option<usize>,
}
impl serde::ser::SerializeStruct for &mut PatternProbe {
    type Ok = ();
    type Error = ProbeError;
    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), ProbeError> {
        if key == "pattern" || key == "content" {
            let mode = self.mode;
            self.mode = if key == "pattern" {
                ProbeMode::Pattern
            } else {
                ProbeMode::Content
            };
            let result = value.serialize(&mut **self);
            self.mode = mode;
            result
        } else {
            Ok(())
        }
    }
    fn end(self) -> Result<(), ProbeError> {
        Ok(())
    }
}
impl serde::Serializer for &mut PatternProbe {
    type Ok = ();
    type Error = ProbeError;
    type SerializeSeq = serde::ser::Impossible<(), ProbeError>;
    type SerializeTuple = serde::ser::Impossible<(), ProbeError>;
    type SerializeTupleStruct = serde::ser::Impossible<(), ProbeError>;
    type SerializeTupleVariant = serde::ser::Impossible<(), ProbeError>;
    type SerializeMap = serde::ser::Impossible<(), ProbeError>;
    type SerializeStruct = Self;
    type SerializeStructVariant = serde::ser::Impossible<(), ProbeError>;
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, ProbeError> {
        if matches!(self.mode, ProbeMode::Root) {
            Ok(self)
        } else {
            Err(ProbeError)
        }
    }
    fn serialize_str(self, value: &str) -> Result<(), ProbeError> {
        if matches!(self.mode, ProbeMode::Content) {
            self.content_bytes = Some(value.len());
            return Ok(());
        }
        if matches!(self.mode, ProbeMode::RegexText) {
            self.pattern_bytes = Some(value.len());
            return Ok(());
        }
        if matches!(self.mode, ProbeMode::Text) {
            self.pattern_bytes = Some(value.len());
            self.kind = Some(if value.is_empty() {
                ReplacePatternKind::Empty
            } else {
                ReplacePatternKind::Literal
            });
            Ok(())
        } else {
            Err(ProbeError)
        }
    }
    fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), ProbeError> {
        if !matches!(self.mode, ProbeMode::Pattern) {
            return Err(ProbeError);
        }
        match variant {
            "String" => {
                self.mode = ProbeMode::Text;
                value.serialize(self)
            }
            "Regex" => {
                self.kind = Some(ReplacePatternKind::Regex);
                self.mode = ProbeMode::RegexText;
                value.serialize(self)
            }
            _ => Err(ProbeError),
        }
    }
    fn serialize_bool(self, _: bool) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_i8(self, _: i8) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_i16(self, _: i16) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_i32(self, _: i32) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_i64(self, _: i64) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_u8(self, _: u8) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_u16(self, _: u16) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_u32(self, _: u32) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_u64(self, _: u64) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_f32(self, _: f32) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_f64(self, _: f64) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_char(self, _: char) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_none(self) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_some<T: serde::Serialize + ?Sized>(self, _: &T) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_unit(self) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_newtype_struct<T: serde::Serialize + ?Sized>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<(), ProbeError> {
        Err(ProbeError)
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, ProbeError> {
        Err(ProbeError)
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, ProbeError> {
        Err(ProbeError)
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, ProbeError> {
        Err(ProbeError)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, ProbeError> {
        Err(ProbeError)
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, ProbeError> {
        Err(ProbeError)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, ProbeError> {
        Err(ProbeError)
    }
}
struct ReplacementInfo {
    kind: ReplacePatternKind,
    pattern_bytes: usize,
    content_bytes: usize,
}
fn replacement_info(
    replace: &tokenizers::normalizers::replace::Replace,
) -> anyhow::Result<ReplacementInfo> {
    use serde::Serialize as _;
    let mut probe = PatternProbe {
        mode: ProbeMode::Root,
        kind: None,
        pattern_bytes: None,
        content_bytes: None,
    };
    replace.serialize(&mut probe).context("inspect canonical Replace kind and borrowed string lengths without allocating a decoder plan")?;
    let kind = probe.kind.context(
        "canonical Replace serializer omitted its pattern; use matching tokenizers dependency",
    )?;
    Ok(ReplacementInfo {
        kind,
        pattern_bytes: if kind == ReplacePatternKind::Regex {
            0
        } else {
            probe
                .pattern_bytes
                .context("canonical Replace omitted its String pattern length")?
        },
        content_bytes: probe
            .content_bytes
            .context("canonical Replace omitted replacement content length")?,
    })
}
/// Typed metadata from the actual loaded Replace; no serialization/recompile.
pub(crate) fn replace_is_regex(replace: &tokenizers::normalizers::replace::Replace) -> bool {
    matches!(
        replace.pattern(),
        tokenizers::normalizers::replace::ReplacePattern::Regex(_)
    )
}
pub(crate) fn contextual_replace_specification_bytes(
    replace: &tokenizers::normalizers::replace::Replace,
) -> anyhow::Result<usize> {
    let pattern = match replace.pattern() {
        tokenizers::normalizers::replace::ReplacePattern::String(text)
        | tokenizers::normalizers::replace::ReplacePattern::Regex(text) => text,
    };
    pattern.len().checked_add(replace.content.len()).context(
        "contextual Replace descriptor size overflows; shorten tokenizer decoder pattern/content",
    )
}

/// Conservative UTF-8 output length, preserving canonical regex and empty
/// patterns for unforced decoding. Canonical Replace inserts literal content,
/// rather than interpreting captures; at most input_bytes + token_count
/// non-overlapping/zero-width matches can occur across the token strings.
pub(crate) fn replacement_output_bound(
    replace: &tokenizers::normalizers::replace::Replace,
    input_bytes: usize,
    token_count: usize,
) -> anyhow::Result<usize> {
    let info = replacement_info(replace)?;
    let matches = if info.kind == ReplacePatternKind::Literal {
        input_bytes / info.pattern_bytes
    } else {
        input_bytes
            .checked_add(token_count)
            .context("canonical Replace match bound overflow; shorten generated history")?
    };
    input_bytes
        .checked_add(matches.checked_mul(info.content_bytes).context(
            "canonical Replace output bound overflow; shorten history or replacement content",
        )?)
        .context("canonical Replace output bound overflow; shorten history or replacement content")
}

fn replacement_kind(
    replace: &tokenizers::normalizers::replace::Replace,
) -> anyhow::Result<ReplacePatternKind> {
    Ok(replacement_info(replace)?.kind)
}
fn literal_spec_bytes(info: &ReplacementInfo, path_bytes: usize) -> anyhow::Result<usize> {
    info.pattern_bytes
        .checked_mul(size_of::<usize>() + 1)
        .and_then(|n| n.checked_add(info.content_bytes))
        .and_then(|n| n.checked_add(path_bytes))
        .and_then(|n| {
            n.checked_add(
                size_of::<LiteralReplacement>()
                    + size_of::<StreamTransformSpec>()
                    + size_of::<StreamTransformState>()
                    + 128,
            )
        })
        .context("literal Replace compiled specification size overflow")
}
/// Borrowed-only preflight; errors allocate just their bounded diagnostic path.
fn validate_literal_sizes(tokenizer: &Tokenizer) -> anyhow::Result<()> {
    const LIMIT: usize = 4 * 1024 * 1024;
    struct Sizes {
        boundary_seen: bool,
        remaining: usize,
        indices: [usize; 128],
    }
    fn path(indices: &[usize]) -> String {
        let mut path = "tokenizer.decoder".to_owned();
        for index in indices {
            path.push_str(&format!(".decoders[{index}]"));
        }
        path
    }
    fn visit(
        stage: &DecoderWrapper,
        state: &mut Sizes,
        depth: usize,
        path_bytes: usize,
    ) -> anyhow::Result<()> {
        if let DecoderWrapper::Sequence(sequence) = stage {
            ensure!(
                depth < state.indices.len(),
                "literal decoder sequence nesting exceeds 128 stages; simplify tokenizer.decoder"
            );
            for (index, stage) in sequence.get_decoders().iter().enumerate() {
                state.indices[depth] = index;
                let digits = if index == 0 {
                    1
                } else {
                    index.ilog10() as usize + 1
                };
                visit(stage, state, depth + 1, path_bytes + 11 + digits)?;
            }
            return Ok(());
        }
        if stream_boundary(stage).is_some() {
            state.boundary_seen = true;
            return Ok(());
        }
        if !state.boundary_seen {
            return Ok(());
        }
        let bytes = match stage {
            DecoderWrapper::Replace(replace) => {
                let info = replacement_info(replace)?;
                literal_spec_bytes(&info, path_bytes)?
            }
            DecoderWrapper::Strip(strip) => (usize::from(strip.start > 0)
                + usize::from(strip.stop > 0))
            .checked_mul(size_of::<StreamTransformSpec>() + size_of::<StreamTransformState>())
            .context("Strip specification size overflow")?,
            _ => 0,
        };
        ensure!(
            bytes <= LIMIT && bytes <= state.remaining,
            "{} compiled decoder specification needs {bytes} bytes with {} bytes remaining in the 4 MiB contract; shorten patterns/content or reduce composed stages",
            path(&state.indices[..depth]),
            state.remaining
        );
        state.remaining -= bytes;
        Ok(())
    }
    let mut state = Sizes {
        boundary_seen: false,
        remaining: LIMIT - size_of::<StreamTransformSpec>() - size_of::<StreamTransformState>(),
        indices: [0; 128],
    };
    if let Some(decoder) = tokenizer.inner().get_decoder() {
        visit(decoder, &mut state, 0, "tokenizer.decoder".len())?;
    }
    Ok(())
}

/// A zero-width literal replacement on a proven fused Unicode stream.
/// Unlike the nonempty KMP matcher this owns no prefix table or match offset.
struct EmptyInsertion {
    content: Vec<u8>,
    path: String,
}
impl PartialEq for EmptyInsertion {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}
impl Eq for EmptyInsertion {}
impl std::hash::Hash for EmptyInsertion {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(self, state);
    }
}
impl EmptyInsertion {
    fn resolve(
        replace: &tokenizers::normalizers::replace::Replace,
        path: &str,
        remaining: usize,
    ) -> anyhow::Result<Self> {
        let info = replacement_info(replace)?;
        ensure!(
            info.kind == ReplacePatternKind::Empty,
            "{path} zero-width insertion requires an empty String pattern; retain the resolved decoder kind"
        );
        let bytes = literal_spec_bytes(&info, path.len())?;
        ensure!(
            bytes <= remaining,
            "{path} empty Replace specification needs {bytes} bytes with {remaining} bytes remaining in its 4 MiB contract; shorten replacement content"
        );
        let mut content = Vec::new();
        content
            .try_reserve_exact(replace.content.len())
            .with_context(|| {
                format!("allocate admitted {path} empty Replace content; free Host headroom")
            })?;
        content.extend_from_slice(replace.content.as_bytes());
        Ok(Self {
            content,
            path: path.to_owned(),
        })
    }
}

/// A literal, nonrecursive leftmost replacement resolved from decoder metadata.
struct LiteralReplacement {
    pattern: Vec<u8>,
    content: Vec<u8>,
    failure: Vec<usize>,
    path: String,
}
// State keys use immutable per-contract allocation identity, not a repeated
// hash of multi-megabyte pattern/content tables at every candidate fork.
impl PartialEq for LiteralReplacement {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}
impl Eq for LiteralReplacement {}
impl std::hash::Hash for LiteralReplacement {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(self, state);
    }
}
impl LiteralReplacement {
    fn resolve(
        replace: &tokenizers::normalizers::replace::Replace,
        path: &str,
        remaining: usize,
    ) -> anyhow::Result<Self> {
        match replacement_kind(replace)? {
            ReplacePatternKind::Literal => {}
            ReplacePatternKind::Empty => anyhow::bail!(
                "{path} empty literal Replace needs explicit zero-width streaming support; use a nonempty String pattern"
            ),
            ReplacePatternKind::Regex => anyhow::bail!(
                "{path} regex Replace needs separately resolved streaming support; use a nonempty String pattern"
            ),
        }
        let info = replacement_info(replace)?;
        let bytes = literal_spec_bytes(&info, path.len())?;
        ensure!(
            bytes <= 4 * 1024 * 1024 && bytes <= remaining,
            "{path} compiled literal Replace needs {bytes} bytes with {remaining} bytes remaining in its 4 MiB specification budget; shorten pattern/content"
        );
        #[derive(serde::Deserialize)]
        struct Config {
            pattern: Pattern,
            content: String,
        }
        #[derive(serde::Deserialize)]
        enum Pattern {
            String(String),
            Regex(String),
        }
        let config: Config = serde_json::from_value(
            serde_json::to_value(replace)
                .with_context(|| format!("inspect {path} literal Replace configuration"))?,
        )?;
        let pattern = match config.pattern {
            Pattern::String(pattern) if !pattern.is_empty() => pattern.into_bytes(),
            Pattern::String(_) => anyhow::bail!(
                "{path} empty literal Replace needs explicit zero-width stream semantics; use a nonempty literal"
            ),
            Pattern::Regex(pattern) => anyhow::bail!(
                "{path} regex Replace {pattern:?} needs separately resolved streaming support for regex Replace; use a nonempty literal String pattern"
            ),
        };
        let content = config.content.into_bytes();
        ensure!(
            pattern
                .len()
                .checked_mul(size_of::<usize>() + 1)
                .and_then(|n| n.checked_add(content.len()))
                .is_some_and(|n| n <= 4 * 1024 * 1024),
            "{path} literal Replace configuration exceeds its 4 MiB byte/state budget; shorten pattern/content"
        );
        let mut failure = Vec::new();
        failure.try_reserve_exact(pattern.len()).with_context(|| {
            format!("reserve {path} literal prefix table; free host memory or shorten pattern")
        })?;
        failure.resize(pattern.len(), 0);
        for i in 1..pattern.len() {
            let mut j = failure[i - 1];
            while j > 0 && pattern[i] != pattern[j] {
                j = failure[j - 1];
            }
            if pattern[i] == pattern[j] {
                j += 1;
            }
            failure[i] = j;
        }
        Ok(Self {
            pattern,
            content,
            failure,
            path: path.into(),
        })
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct ByteStreamState {
    boundary: Option<BoundaryStream>,
    transforms: Vec<StreamTransformState>,
    intermediate_limit: Option<usize>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum StripState {
    Matching {
        character: char,
        remaining: NonZeroUsize,
        matched: Vec<u8>,
    },
    Done,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum StreamTransformState {
    TokenPrefix(onnx_genai_model_io::TokenEventPrefixState),
    StripDomain(crate::strip_domain::StripDomainState),
    Fallback {
        held: FallbackRun,
    },
    Utf8 {
        held: Vec<u8>,
    },
    Replace {
        spec: Arc<LiteralReplacement>,
        matched: usize,
    },
    EmptyInsertion {
        spec: Arc<EmptyInsertion>,
        started: bool,
    },
    Regex {
        spec: Arc<crate::regex_replace::RegexReplacement>,
        state: crate::regex_replace::RegexState,
    },
    Initial(StripState),
    Trailing {
        character: char,
        count: NonZeroUsize,
        held: VecDeque<u8>,
    },
}

#[derive(Debug, thiserror::Error)]
#[error(
    "tokenizer.decoder retained {retained} byte(s), exceeding the {limit}-byte response buffer; reduce decoder retention or increase the response buffer"
)]
pub(crate) struct ByteStreamBufferExceeded {
    retained: usize,
    limit: usize,
}

fn flatten<'a>(
    decoder: &'a DecoderWrapper,
    path: String,
    stages: &mut Vec<(String, &'a DecoderWrapper)>,
) {
    if let DecoderWrapper::Sequence(sequence) = decoder {
        for (index, child) in sequence.get_decoders().iter().enumerate() {
            flatten(child, format!("{path}.decoders[{index}]"), stages);
        }
    } else {
        stages.push((path, decoder));
    }
}

fn byte_level_alphabet() -> anyhow::Result<HashMap<char, u8>> {
    // Ask the dependency's public byte adapter for its protocol mapping rather
    // than infer byte values from glyph code points or a model identity.
    let alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect::<Vec<_>>();
    let vocab = alphabet
        .iter()
        .enumerate()
        .map(|(id, character)| (character.to_string(), serde_json::json!(id)))
        .collect::<serde_json::Map<_, _>>();
    let config = serde_json::json!({"version":"1.0","added_tokens":[],
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "model":{"type":"BPE","vocab":vocab,"merges":[],"unk_token":null,"byte_fallback":false}});
    let bytes = serde_json::to_vec(&config)?;
    let pieces =
        onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(|| {
            toktrie_hf_tokenizers::ByteTokenizer::from_json_bytes(&bytes)
        }))
        .context("resolve the ByteLevel protocol alphabet from the tokenizer adapter")?
        .decoded_rows()
        .map(|(_, bytes)| bytes.to_vec())
        .collect::<Vec<_>>();
    ensure!(
        pieces.len() == alphabet.len(),
        "ByteLevel adapter returned a different alphabet size; use matching tokenizer and byte-adapter dependencies"
    );
    alphabet.into_iter().zip(pieces).map(|(character,piece)| {
        ensure!(piece.len()==1,"ByteLevel glyph {character:?} did not resolve to one byte; use matching tokenizer and byte-adapter dependencies");
        Ok((character,piece[0]))
    }).collect()
}

pub(crate) fn prepare_literal_output(
    tokenizer: &Tokenizer,
    preserved: &std::collections::BTreeSet<u32>,
) -> anyhow::Result<Option<Arc<ByteStreamContract>>> {
    if !ByteStreamContract::requests_literal_stream(tokenizer)? {
        return Ok(None);
    }
    Ok(Some(
        ByteStreamContract::resolve_output_shared(tokenizer, preserved)?
            .context("literal publication requires its resolved byte decoder contract")?,
    ))
}

fn literal_catalog_limit(tokenizer: &Tokenizer) -> anyhow::Result<usize> {
    let expansion = tokenizer
        .inner()
        .token_event_decode_contract()
        .map_or(0, |codec| codec.catalogue_expansion_bytes());
    usize::try_from(
        tokenizer
            .canonical_serialized_bytes()
            .checked_mul(4)
            .and_then(|n| {
                u64::try_from(expansion)
                    .ok()
                    .and_then(|extra| extra.checked_mul(4))
                    .and_then(|extra| n.checked_add(extra))
            })
            .and_then(|n| {
                u64::try_from(tokenizer.inner().get_vocab_size(true))
                    .ok()
                    .and_then(|size| size.checked_mul(128))
                    .and_then(|slots| n.checked_add(slots))
            })
            .context("literal byte catalogue budget overflow")?,
    )
    .context("literal byte catalogue exceeds host address space")
}

pub(crate) fn workspace_bytes(
    tokenizer: &Tokenizer,
    options: &crate::GenerateOptions,
) -> anyhow::Result<Option<u64>> {
    if !ByteStreamContract::requests_literal_stream(tokenizer)? {
        return Ok(None);
    }
    if options.max_constraint_bytes == 0 {
        return Err(crate::ProcessorConfigurationError::classify(
            anyhow::anyhow!(
                "max_constraint_bytes must be positive for literal publication; configure a nonzero decoder byte budget before admission"
            ),
        ));
    }
    validate_literal_sizes(tokenizer).map_err(crate::ProcessorConfigurationError::classify)?;
    let map = u64::try_from(literal_catalog_limit(tokenizer)?)?
        .checked_mul(4)
        .context("literal decoder vocabulary reservation overflow")?;
    let full_constraint = matches!(
        options.constraint.as_ref(),
        Some(
            crate::GenerateConstraint::Json { .. }
                | crate::GenerateConstraint::JsonSchema { .. }
                | crate::GenerateConstraint::Regex { .. }
                | crate::GenerateConstraint::Lark { .. }
                | crate::GenerateConstraint::LarkCatalog { .. }
        )
    );
    let buffers = u64::try_from(options.max_constraint_bytes)?
        .checked_mul(if full_constraint { 32 } else { 8 })
        .context("literal decoder response reservation overflow")?;
    let frontier = if full_constraint {
        u64::try_from(options.max_constraint_bytes)?
            .saturating_mul(4)
            .clamp(4096, 16 * 1024 * 1024)
    } else {
        0
    };
    let bytes = map
        .checked_add(buffers)
        .and_then(|n| frontier.checked_mul(4).and_then(|f| n.checked_add(f)))
        .and_then(|n| n.checked_add(24 * 1024 * 1024))
        .context("literal decoder workspace reservation overflow")?;
    Ok(Some(bytes))
}

pub(crate) fn reserve_workspace(
    tokenizer: &Tokenizer,
    options: &crate::GenerateOptions,
    scope: &crate::ProcessorAllocationScope,
) -> anyhow::Result<Option<crate::ProcessorExternalAdmission>> {
    let Some(bytes) = workspace_bytes(tokenizer, options)? else {
        return Ok(None);
    };
    // This is the real request's shared-process capacity admission, retained
    // with the decoder state/catalogue. No unused byte array or authority-only
    // lease stands in for the actual Vec/String workspace.
    let lease=scope.reserve_external(bytes,crate::ProcessorAllocationRole::Scratch).with_context(||format!("reserve {bytes} host bytes for bounded contextual literal decoder before generation; shorten tokenizer/response buffer, free host memory or raise the host/process limit"))?;
    Ok(Some(lease))
}

impl ByteStreamContract {
    /// Token-event grammars can share canonical text only when the declared
    /// byte decoder has no cross-token text transforms and every vocabulary
    /// piece is complete UTF-8. Invalid/partial fallback runs and Strip/Replace
    /// require a synchronized token-event/projection executor.
    pub(crate) fn require_token_event_text_identity(&self) -> anyhow::Result<()> {
        if !self.transforms.iter().all(|stage| {
            matches!(
                stage,
                StreamTransformSpec::Fallback | StreamTransformSpec::Utf8
            )
        }) {
            return Err(TokenEventTextIdentityUnavailable::ContextTransform.into());
        }
        for (token_id, piece) in self.pieces.rows() {
            std::str::from_utf8(piece).map_err(|source| {
                TokenEventTextIdentityUnavailable::NonUtf8Piece {
                    token_id: token_id as usize,
                    source,
                }
            })?;
        }
        Ok(())
    }
    /// Raw grammars consume vocabulary pieces before publication-only stripping.
    /// Only an already resolved contract can produce this identity codec.
    pub(crate) fn into_raw(mut self) -> Self {
        self.transforms.clear();
        self.boundary = None;
        for kind in &mut self.kinds {
            *kind = kind.lexical();
        }
        self
    }

    pub(crate) fn restrict_output_vocabulary(
        mut self,
        authority: crate::pipeline::token_policy::SelectionVocabulary,
    ) -> anyhow::Result<Self> {
        let width = authority.preparation_width();
        ensure!(
            width > 0
                && self.kinds.len() == self.pieces.len()
                && self.kinds.occupied_len() == self.pieces.occupied_len(),
            "sampling output domain{width} needs a nonzero extent and matching compact byte/role catalogue geometry (resolved extent{}); repair the declared output contract",
            self.pieces.len()
        );
        self.sampled_vocabulary = Some(authority);
        self.pieces.truncate(width);
        self.kinds.truncate(width);
        Ok(self)
    }
    /// Shared cached output contract keyed by immutable tokenizer identity and
    /// preserved special-token set. Avoids re-decoding the full vocabulary on
    /// every request while dropping entries automatically after tokenizer drop.
    pub(crate) fn resolve_output_shared(
        tokenizer: &Tokenizer,
        preserved: &std::collections::BTreeSet<u32>,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        use std::sync::{Mutex, OnceLock, Weak};

        type CacheKey = (usize, std::collections::BTreeSet<u32>);
        type CacheEntry = (Weak<()>, Option<Arc<ByteStreamContract>>);
        const MAX_CACHED_CONTRACTS: usize = 16;

        static CACHE: OnceLock<Mutex<Vec<(CacheKey, CacheEntry)>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let (ptr, weak) = tokenizer.program_identity();
        {
            let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
            entries.retain(|(_, (owner, _))| owner.strong_count() > 0);
            if let Some((_, (_, contract))) =
                entries
                    .iter()
                    .find(|((cached_ptr, cached_preserved), (owner, _))| {
                        *cached_ptr == ptr
                            && cached_preserved == preserved
                            && owner.upgrade().is_some()
                    })
            {
                return Ok(contract.clone());
            }
        }
        let resolved = Self::resolve_output(tokenizer, preserved)?.map(Arc::new);
        {
            let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
            entries.retain(|(_, (owner, _))| owner.strong_count() > 0);
            if let Some(existing) =
                entries
                    .iter_mut()
                    .find(|((cached_ptr, cached_preserved), _)| {
                        *cached_ptr == ptr && cached_preserved == preserved
                    })
            {
                existing.1 = (weak, resolved.clone());
            } else {
                if entries.len() >= MAX_CACHED_CONTRACTS {
                    entries.remove(0);
                }
                entries.push(((ptr, preserved.clone()), (weak, resolved.clone())));
            }
        }
        Ok(resolved)
    }

    /// Filter special IDs before any stream-context transforms run.
    pub(crate) fn resolve_output(
        tokenizer: &Tokenizer,
        preserved: &std::collections::BTreeSet<u32>,
    ) -> anyhow::Result<Option<Self>> {
        if tokenizer.inner().token_event_decode_contract().is_some() {
            return Self::resolve_plan(
                tokenizer,
                SpecialTokenHandling::Preserve,
                None,
                false,
                Some(preserved),
            );
        }
        let Some(mut contract) = Self::resolve(tokenizer, SpecialTokenHandling::Preserve)? else {
            return Ok(None);
        };
        let added = tokenizer.inner().get_added_vocabulary();
        for (&id, token) in added.get_added_tokens_decoder() {
            if added.is_special_token(&token.content) && !preserved.contains(&id) {
                if id as usize >= contract.pieces.len() {
                    continue;
                }
                contract.pieces.get_mut(id as usize).with_context(||format!("special token {id} is absent from the byte vocabulary; repair tokenizer.json"))?.clear();
                contract.kinds[id as usize] = BytePieceKind::Skipped;
            }
        }
        Ok(Some(contract))
    }

    /// Token-local stages preserve input-token boundaries. Once byte chunks are
    /// fused, finite initial/trailing character stripping is admitted here. Other
    /// stages need a separate contextual-stream proof rather than a guessed map.
    pub(crate) fn resolve(
        tokenizer: &Tokenizer,
        policy: SpecialTokenHandling,
    ) -> anyhow::Result<Option<Self>> {
        Self::resolve_plan(tokenizer, policy, None, false, None)
    }
    pub(crate) fn resolve_contextual_shared(
        tokenizer: &Tokenizer,
        policy: SpecialTokenHandling,
        plan: &Arc<crate::contextual_decoder::ContextualDecoderPlan>,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        use std::sync::{Mutex, OnceLock, Weak};

        // Only cache when the tokenizer has no per-request contextual regex
        // replacement stages (e.g., plain ByteLevel/ByteFallback with an
        // authored ResponseTemplate like `<think>...</think>`).
        if !matches!(policy, SpecialTokenHandling::Preserve)
            || crate::contextual_decoder::ContextualDecoderPlan::required(tokenizer)?
        {
            return Ok(Self::resolve_contextual(tokenizer, policy, plan)?.map(Arc::new));
        }

        type CacheKey = (usize, std::collections::BTreeSet<u32>);
        type CacheEntry = (Weak<()>, Option<Arc<ByteStreamContract>>);
        const MAX_CACHED_CONTRACTS: usize = 16;

        static CACHE: OnceLock<Mutex<Vec<(CacheKey, CacheEntry)>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let (ptr, weak) = tokenizer.program_identity();
        let preserved = plan.preserved();
        {
            let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
            entries.retain(|(_, (owner, _))| owner.strong_count() > 0);
            if let Some((_, (_, contract))) =
                entries
                    .iter()
                    .find(|((cached_ptr, cached_preserved), (owner, _))| {
                        *cached_ptr == ptr
                            && cached_preserved == preserved
                            && owner.upgrade().is_some()
                    })
            {
                return Ok(contract.clone());
            }
        }
        let resolved = Self::resolve_contextual(tokenizer, policy, plan)?.map(Arc::new);
        {
            let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
            entries.retain(|(_, (owner, _))| owner.strong_count() > 0);
            if let Some(existing) =
                entries
                    .iter_mut()
                    .find(|((cached_ptr, cached_preserved), _)| {
                        *cached_ptr == ptr && cached_preserved == preserved
                    })
            {
                existing.1 = (weak, resolved.clone());
            } else {
                if entries.len() >= MAX_CACHED_CONTRACTS {
                    entries.remove(0);
                }
                entries.push(((ptr, preserved.clone()), (weak, resolved.clone())));
            }
        }
        Ok(resolved)
    }

    pub(crate) fn resolve_contextual(
        tokenizer: &Tokenizer,
        policy: SpecialTokenHandling,
        plan: &Arc<crate::contextual_decoder::ContextualDecoderPlan>,
    ) -> anyhow::Result<Option<Self>> {
        let Some(mut contract) =
            Self::resolve_plan(tokenizer, policy, Some(plan), false, Some(plan.preserved()))?
        else {
            return Ok(None);
        };
        // The shared plan carries the exact publication policy, including
        // preserved IDs; do not expose EOS bytes to a post-fusion Regex stage.
        if matches!(policy, SpecialTokenHandling::Preserve) && !contract.has_token_events() {
            let added = tokenizer.inner().get_added_vocabulary();
            for (&id, token) in added.get_added_tokens_decoder() {
                if added.is_special_token(&token.content) && !plan.preserved().contains(&id) {
                    contract
                        .pieces
                        .get_mut(id as usize)
                        .context("contextual special ID is absent from its actual vocabulary")?
                        .clear();
                    contract.kinds[id as usize] = BytePieceKind::Skipped;
                }
            }
        }
        Ok(Some(contract))
    }
    /// Raw grammar consumes the resolved token-local byte pieces. Publication
    /// transforms after the byte stage are deliberately absent, and explicit
    /// ending roles retain their actual vocabulary pieces.
    pub(crate) fn resolve_raw_contextual(
        tokenizer: &Tokenizer,
        plan: &Arc<crate::contextual_decoder::ContextualDecoderPlan>,
    ) -> anyhow::Result<Option<Self>> {
        Self::resolve_plan(
            tokenizer,
            SpecialTokenHandling::Preserve,
            Some(plan),
            true,
            None,
        )
    }
    fn resolve_plan(
        tokenizer: &Tokenizer,
        policy: SpecialTokenHandling,
        contextual: Option<&Arc<crate::contextual_decoder::ContextualDecoderPlan>>,
        raw: bool,
        selected: Option<&std::collections::BTreeSet<u32>>,
    ) -> anyhow::Result<Option<Self>> {
        if let Some(codec) = tokenizer.inner().token_event_decode_contract() {
            let visibility = if let Some(ids) = selected {
                onnx_genai_model_io::SpecialTokenVisibility::Selected(ids)
            } else {
                match policy {
                    SpecialTokenHandling::Skip => onnx_genai_model_io::SpecialTokenVisibility::Skip,
                    SpecialTokenHandling::Preserve => {
                        onnx_genai_model_io::SpecialTokenVisibility::Preserve
                    }
                }
            };
            let limit = literal_catalog_limit(tokenizer)?;
            let vocabulary = tokenizer.token_id_inventory().len();
            let stage_count: usize = if raw {
                0
            } else {
                2 + if codec.clean_spaces() { 9 } else { 0 }
            };
            let mut catalog_bytes = vocabulary
                .checked_mul(size_of::<Vec<u8>>() + size_of::<BytePieceKind>())
                .and_then(|n| {
                    stage_count
                        .checked_mul(size_of::<StreamTransformSpec>())
                        .and_then(|stages| n.checked_add(stages))
                })
                .and_then(|n| n.checked_add(size_of::<Self>()))
                .context("token-event catalogue descriptor sum overflows")?;
            ensure!(
                catalog_bytes <= limit,
                "token-event descriptor inventory exceeds its {limit}-byte catalogue allowance; reduce the vocabulary"
            );
            let mut pieces = Vec::new();
            let mut kinds = Vec::new();
            pieces
                .try_reserve_exact(vocabulary)
                .context("allocate admitted token-event piece slots")?;
            kinds
                .try_reserve_exact(vocabulary)
                .context("allocate admitted token-event kind slots")?;
            for &id in tokenizer.token_id_inventory().ids() {
                ensure!(
                    tokenizer
                        .maximum_stored_string_bytes()
                        .checked_add(codec.maximum_piece_bytes())
                        .and_then(|scratch| scratch.checked_add(catalog_bytes))
                        .is_some_and(|peak| peak <= limit),
                    "token-event piece {id} exceeds its admitted catalogue construction peak; reduce the vocabulary or token lengths"
                );
                let event = crate::tokenization::declared_token_event_piece(
                    tokenizer.inner(),
                    id,
                    visibility,
                )?;
                let (piece, kind) = match event {
                    onnx_genai_model_io::TokenEventPiece::SkippedSpecial => {
                        (Vec::new(), BytePieceKind::Skipped)
                    }
                    onnx_genai_model_io::TokenEventPiece::Visible(bytes) => {
                        (bytes, BytePieceKind::Text)
                    }
                };
                catalog_bytes = catalog_bytes
                    .checked_add(piece.capacity())
                    .context("token-event vocabulary byte count overflows")?;
                ensure!(
                    catalog_bytes <= limit,
                    "token-event vocabulary exceeds its {limit}-byte admitted catalogue; reduce tokenizer size or raise the tokenizer policy"
                );
                pieces.push(piece);
                kinds.push(kind);
            }
            let boundary = if raw {
                None
            } else {
                let (eos, eos_skipped) =
                    if let Some(id) = codec.eos_token_id() {
                        (
                            pieces[tokenizer.token_id_inventory().position(id).context(
                                "declared EOS is absent from actual tokenizer inventory",
                            )?]
                            .as_slice(),
                            kinds[tokenizer.token_id_inventory().position(id).context(
                                "declared EOS is absent from actual tokenizer inventory",
                            )?] == BytePieceKind::Skipped,
                        )
                    } else {
                        (&[][..], true)
                    };
                catalog_bytes = catalog_bytes
                    .checked_add(eos.len())
                    .and_then(|n| {
                        n.checked_add(size_of::<BoundaryStream>() + 2 * size_of::<usize>())
                    })
                    .context("token boundary catalogue inventory overflows")?;
                ensure!(
                    catalog_bytes <= limit,
                    "token boundary catalogue exceeds admitted allowance"
                );
                let eos = Arc::from(eos);
                for (id, kind) in kinds.iter_mut().enumerate() {
                    *kind = BytePieceKind::TokenEvent {
                        skipped: *kind == BytePieceKind::Skipped,
                        boundary: codec.boundary_role(u32::try_from(id)?, visibility),
                    };
                }
                Some(BoundaryStream {
                    state: Default::default(),
                    eos,
                    eos_skipped,
                })
            };
            let mut transforms = Vec::new();
            transforms
                .try_reserve_exact(stage_count)
                .context("allocate admitted token-event transform descriptors")?;
            if !raw {
                transforms.push(StreamTransformSpec::TokenPrefix(codec.prefix_state()));
                transforms.push(StreamTransformSpec::Utf8);
            }
            if !raw && codec.clean_spaces() {
                let mut remaining = 4 * 1024 * 1024;
                for (i, (pattern, content)) in [
                    (" ?", "?"),
                    (" !", "!"),
                    (" .", "."),
                    (" ,", ","),
                    (" ' ", "'"),
                    (" 's", "'s"),
                    (" 'm", "'m"),
                    (" 're", "'re"),
                    (" 've", "'ve"),
                ]
                .into_iter()
                .enumerate()
                {
                    let replace: tokenizers::normalizers::replace::Replace =
                        serde_json::from_value(
                            serde_json::json!({"type":"Replace","pattern":{"String":pattern},"content":content}),
                        )?;
                    let path = format!("token-event cleanup[{i}]");
                    let info = replacement_info(&replace)?;
                    let bytes = literal_spec_bytes(&info, path.len())?;
                    catalog_bytes = catalog_bytes
                        .checked_add(bytes)
                        .context("token-event cleanup inventory overflows")?;
                    ensure!(
                        catalog_bytes <= limit,
                        "token-event cleanup exceeds its admitted {limit}-byte catalogue allowance; reduce tokenizer inventory"
                    );
                    transforms.push(StreamTransformSpec::Replace(Arc::new(
                        LiteralReplacement::resolve(&replace, &path, remaining)?,
                    )));
                    remaining = remaining
                        .checked_sub(bytes)
                        .context("token-event cleanup specification allowance exhausted")?;
                }
            }
            return Ok(Some(Self {
                sampled_vocabulary: None,
                pieces: crate::tokenization::TokenRows::new(
                    tokenizer.token_id_inventory().clone(),
                    pieces,
                )?,
                kinds: crate::tokenization::TokenRows::new(
                    tokenizer.token_id_inventory().clone(),
                    kinds,
                )?,
                boundary,
                transforms,
                _contextual_funding: contextual.map(|plan| plan.preparation_funding().clone()),
                intermediate_limit: contextual.map(|plan| plan.limits().stage_bytes),
            }));
        }
        let Some(decoder) = tokenizer.inner().get_decoder() else {
            return Ok(None);
        };
        let capability = StreamCapability::resolve(decoder)?;
        if !has_byte_decoder(decoder)
            && !capability.streamable()
            && !contextual.is_some_and(|plan| plan.streaming_shape())
        {
            return Ok(None);
        }
        if capability.streamable() && capability.literal {
            validate_literal_sizes(tokenizer)?;
        }
        let mut stages = Vec::new();
        flatten(decoder, "tokenizer.decoder".into(), &mut stages);
        // The first explicit boundary determines bytes versus fused UTF8.
        let (boundary_index,boundary_kind)=stages.iter().enumerate().find_map(|(index,(_,stage))|
            stream_boundary(stage).map(|kind|(index,kind)))
            .context("streaming decoder contract contains neither a byte boundary nor explicit Fuse; repair tokenizer.decoder")?;
        for (path, stage) in &stages[..boundary_index] {
            ensure!(
                matches!(stage, DecoderWrapper::Replace(_) | DecoderWrapper::Strip(_)),
                "{path} changes token context before the stream boundary; use token-local transforms before one byte stage or explicit Fuse"
            );
        }
        let byte_level = boundary_kind == StreamBoundary::ByteLevel;
        let byte_fallback = boundary_kind == StreamBoundary::ByteFallback;
        // Reject an unsupported later stage before compiling any preceding
        // literal tables. Pure preflight validation never allocates half a plan.
        let mut proven_fused = boundary_kind.fused();
        for (path, stage) in stages[boundary_index + 1..].iter().filter(|_| !raw) {
            match stage {
                DecoderWrapper::Fuse(_) => proven_fused = true,
                DecoderWrapper::Strip(strip)
                    if proven_fused || (strip.start == 0 && strip.stop == 0) => {}
                DecoderWrapper::Replace(replace) if proven_fused => {
                    match replacement_kind(replace)? {
                        ReplacePatternKind::Literal | ReplacePatternKind::Empty => {}
                        ReplacePatternKind::Regex
                            if contextual
                                .and_then(|plan| plan.regex_specification(path))
                                .is_some() => {}
                        ReplacePatternKind::Regex => anyhow::bail!(
                            "{path} regex Replace requires a prepared contextual matching plan for streaming support; prepare the actual request before streaming"
                        ),
                    }
                }
                _ => anyhow::bail!(
                    "{path} needs a contextual byte-stream contract: streaming support requires only Fuse, fused Strip and literal String Replace after one byte stage"
                ),
            }
        }
        let mut fused = boundary_kind.fused();
        let mut transforms = Vec::new();
        let mut retention = 0usize;
        let mut remaining_spec =
            4 * 1024 * 1024 - size_of::<StreamTransformSpec>() - size_of::<StreamTransformState>();
        for (path, stage) in stages[boundary_index + 1..].iter().filter(|_| !raw) {
            match stage {
                DecoderWrapper::Fuse(_) => fused = true,
                DecoderWrapper::Strip(strip) if strip.start == 0 && strip.stop == 0 => {}
                DecoderWrapper::Strip(strip) if fused => {
                    if strip.stop > 0
                        && let Some(plan) = contextual
                    {
                        let bytes = size_of::<StreamTransformSpec>()
                            .checked_add(size_of::<StreamTransformState>())
                            .and_then(|n| n.checked_add(path.len()))
                            .context("contextual Strip domain specification size overflows")?;
                        remaining_spec=remaining_spec.checked_sub(bytes).with_context(||format!("{path} exceeds the composed 4 MiB decoder specification budget; reduce decoder stages"))?;
                        transforms.push(StreamTransformSpec::StripDomain(Arc::new(
                            crate::strip_domain::StripDomainSpec {
                                path: Arc::from(path.as_str()),
                                character: strip.content,
                                start: strip.start,
                                stop: strip.stop,
                                _funding: plan.preparation_funding().clone(),
                            },
                        )));
                    }
                    let bytes = (usize::from(strip.start > 0) + usize::from(strip.stop > 0))
                        * (size_of::<StreamTransformSpec>() + size_of::<StreamTransformState>());
                    remaining_spec=remaining_spec.checked_sub(bytes).with_context(||format!("{path} exceeds the composed 4 MiB decoder specification budget; reduce decoder stages"))?;
                    if let Some(count) = NonZeroUsize::new(strip.start) {
                        transforms.push(StreamTransformSpec::Initial {
                            character: strip.content,
                            count,
                        });
                        retention = retention
                            .checked_add(strip.content.len_utf8() - 1)
                            .context("initial Strip retention overflows")?;
                    }
                    if let Some(count) = NonZeroUsize::new(strip.stop) {
                        let bytes = count.get().checked_mul(strip.content.len_utf8())
                            .and_then(|bytes| bytes.checked_add(strip.content.len_utf8()-1))
                            .context("trailing Strip retention overflows; reduce tokenizer.decoder Strip stop")?;
                        retention = retention
                            .checked_add(bytes)
                            .context("composed Strip retention overflows")?;
                        transforms.push(StreamTransformSpec::Trailing {
                            character: strip.content,
                            count,
                        });
                    }
                    ensure!(
                        retention <= 4 * 1024 * 1024,
                        "{path} requires {retention} retained bytes, exceeding the 4 MiB streaming decoder budget; reduce Strip stop counts"
                    );
                }
                DecoderWrapper::Replace(replace) if fused => {
                    let info = replacement_info(replace)?;
                    if info.kind == ReplacePatternKind::Regex {
                        let specification = contextual
                            .and_then(|plan| plan.regex_specification(path))
                            .context(
                                "contextual Regex stage lost its prepared immutable specification",
                            )?;
                        transforms.push(StreamTransformSpec::Regex(specification.clone()));
                        continue;
                    }
                    let bytes = literal_spec_bytes(&info, path.len())?;
                    if info.kind == ReplacePatternKind::Empty {
                        let spec = EmptyInsertion::resolve(replace, path, remaining_spec)?;
                        remaining_spec -= bytes;
                        transforms.push(StreamTransformSpec::EmptyInsertion(Arc::new(spec)));
                        continue;
                    }
                    let spec = LiteralReplacement::resolve(replace, path, remaining_spec)?;
                    remaining_spec -= bytes;
                    retention = retention
                        .checked_add(spec.pattern.len() - 1)
                        .context("literal Replace retention overflow")?;
                    ensure!(
                        retention <= 4 * 1024 * 1024,
                        "{path} requires too much decoder retention; shorten Replace patterns or Strip counts"
                    );
                    transforms.push(StreamTransformSpec::Replace(Arc::new(spec)));
                }
                _ => anyhow::bail!(
                    "{path} needs a contextual byte-stream contract: after a byte decoder, streaming protocol output requires Fuse before contextual Strip; other context-changing stages need explicit streaming support"
                ),
            }
        }
        if transforms.iter().any(|s| {
            matches!(
                s,
                StreamTransformSpec::Replace(_)
                    | StreamTransformSpec::EmptyInsertion(_)
                    | StreamTransformSpec::Regex(_)
            )
        }) {
            transforms.insert(
                0,
                if byte_fallback {
                    StreamTransformSpec::Fallback
                } else {
                    StreamTransformSpec::Utf8
                },
            );
        }
        let catalog_limit = if contextual.is_some()
            || transforms.iter().any(|s| {
                matches!(
                    s,
                    StreamTransformSpec::Replace(_)
                        | StreamTransformSpec::EmptyInsertion(_)
                        | StreamTransformSpec::Regex(_)
                )
            }) {
            Some(literal_catalog_limit(tokenizer)?)
        } else {
            None
        };
        let catalogue_budget = contextual
            .map(|plan| Ok::<_, anyhow::Error>(plan.catalogue_budget()))
            .transpose()?;
        let mapping = byte_level.then(byte_level_alphabet).transpose()?;
        let size = tokenizer.token_id_inventory().len();
        ensure!(
            size > 0,
            "streaming output catalogue needs a nonempty defined token inventory; preserve actual IDs including sparse input-only rows"
        );
        let specials = tokenizer.inner().get_added_tokens_decoder();
        let mut pieces = Vec::with_capacity(size);
        let mut kinds = Vec::with_capacity(size);
        let mut catalog_bytes = size
            .checked_mul(64)
            .context("literal byte catalogue index size overflow")?;
        for &id in tokenizer.token_id_inventory().ids() {
            if policy == SpecialTokenHandling::Skip
                && specials.get(&id).is_some_and(|token| token.special)
            {
                pieces.push(Vec::new());
                kinds.push(BytePieceKind::Skipped);
                continue;
            }
            let mut token=tokenizer.inner().id_to_token(id).with_context(||format!("tokenizer.model.vocab is missing byte token ID {id}; repair the declared token inventory"))?;
            for (path, stage) in &stages[..boundary_index] {
                if let Some(specification) =
                    contextual.and_then(|plan| plan.regex_specification(path))
                {
                    token = specification.replace(
                        &token,
                        contextual
                            .context("prepared catalogue lost its canonical plan")?
                            .limits()
                            .stage_bytes,
                        catalogue_budget
                            .as_ref()
                            .context("prepared catalogue lost its matcher authority")?,
                    )?;
                    continue;
                }
                if let Some(limit) = catalog_limit {
                    let bound = match stage {
                        DecoderWrapper::Replace(replace) => token
                            .len()
                            .checked_add(1)
                            .and_then(|n| n.checked_mul(replace.content.len()))
                            .and_then(|n| n.checked_add(token.len())),
                        _ => Some(token.len()),
                    }
                    .context("token-local decoder output bound overflow")?;
                    ensure!(
                        bound
                            .checked_mul(2)
                            .and_then(|n| n.checked_add(catalog_bytes))
                            .is_some_and(|n| n <= limit),
                        "{path} token {id} replacement upper bound exceeds the {limit}-byte literal vocabulary workspace; shorten replacement content or token-local stages"
                    );
                    ensure!(
                        token
                            .len()
                            .checked_mul(96)
                            .and_then(|n| n.checked_add(48))
                            .is_some_and(|n| n <= 16 * 1024 * 1024),
                        "{path} token {id} needs more than 16 MiB canonical match scratch; shorten the token or replace token-local regex preprocessing"
                    );
                }
                let mut transformed = onnx_genai_llguidance::panic_utils::catch_unwind(
                    std::panic::AssertUnwindSafe(|| {
                        stage
                            .decode_chain(vec![token])
                            .map_err(anyhow::Error::from_boxed)
                    }),
                )
                .with_context(|| {
                    format!(
                        "decode token {id} through {path}; repair the token-local decoder stage"
                    )
                })?;
                ensure!(
                    transformed.len() == 1,
                    "{path} changed token {id} into multiple pieces; use a token-local byte decoder contract"
                );
                token = transformed
                    .pop()
                    .context("validated token-local decoder lost its only piece")?;
            }
            let fallback_byte = byte_fallback
                && token.len() == 6
                && token.starts_with("<0x")
                && token.ends_with('>')
                && u8::from_str_radix(&token[3..5], 16).is_ok();
            kinds.push(if fallback_byte {
                BytePieceKind::FallbackBytes
            } else {
                BytePieceKind::Text
            });
            let piece = if let Some(mapping) = &mapping {
                token
                    .chars()
                    .map(|character| mapping.get(&character).copied())
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_else(|| token.as_bytes().to_vec())
            } else if fallback_byte {
                match u8::from_str_radix(&token[3..5], 16) {
                    Ok(byte) => vec![byte],
                    Err(_) => token.into_bytes(),
                }
            } else {
                token.into_bytes()
            };
            if let Some(limit) = catalog_limit {
                catalog_bytes = catalog_bytes
                    .checked_add(piece.capacity())
                    .context("literal byte catalogue size overflow")?;
                ensure!(
                    catalog_bytes <= limit,
                    "literal decoded vocabulary exceeds its {limit}-byte compiled catalogue budget; simplify token-local expansion"
                );
            }
            pieces.push(piece);
        }
        Ok(Some(Self {
            sampled_vocabulary: None,
            pieces: crate::tokenization::TokenRows::new(
                tokenizer.token_id_inventory().clone(),
                pieces,
            )?,
            kinds: crate::tokenization::TokenRows::new(
                tokenizer.token_id_inventory().clone(),
                kinds,
            )?,
            boundary: None,
            transforms,
            _contextual_funding: contextual.map(|plan| plan.preparation_funding().clone()),
            intermediate_limit: contextual.map(|plan| plan.limits().stage_bytes),
        }))
    }

    pub(crate) fn has_token_events(&self) -> bool {
        self.boundary.is_some()
    }

    pub(crate) fn state_descriptor_bytes(&self) -> anyhow::Result<usize> {
        self.transforms
            .len()
            .checked_mul(size_of::<StreamTransformState>())
            .and_then(|n| {
                n.checked_add(
                    self.boundary
                        .as_ref()
                        .map_or(0, |_| size_of::<BoundaryStream>()),
                )
            })
            .context("literal decoder state descriptor size overflows; reduce decoder stages")
    }

    pub(crate) fn has_literal_replace(&self) -> bool {
        self.transforms.iter().any(|stage| {
            matches!(
                stage,
                StreamTransformSpec::Replace(_)
                    | StreamTransformSpec::EmptyInsertion(_)
                    | StreamTransformSpec::Regex(_)
            )
        })
    }
    /// Publication needs delayed literal-prefix handling only for the resolved
    /// fused literal subset; other canonical decoders keep their existing path.
    pub(crate) fn requests_literal_stream(tokenizer: &Tokenizer) -> anyhow::Result<bool> {
        if tokenizer.inner().token_event_decode_contract().is_some() {
            return Ok(true);
        }
        let Some(decoder) = tokenizer.inner().get_decoder() else {
            return Ok(false);
        };
        let capability = StreamCapability::resolve(decoder)?;
        Ok(capability.streamable() && capability.literal)
    }
    pub(crate) fn has_trailing_strip(&self) -> bool {
        self.transforms
            .iter()
            .any(|strip| matches!(strip, StreamTransformSpec::Trailing { .. }))
    }
    /// Prove a marker is visible after its final token in the given prefix
    /// context. Initial transforms must not consume it, and no suffix may delay it.
    pub(crate) fn marker_stable(&self, tokens: &[u32], prefix: &[u32]) -> anyhow::Result<bool> {
        let mut state = self.new_state();
        for &id in prefix {
            let piece = self
                .pieces
                .get(id as usize)
                .context("reasoning prefix token is absent from the resolved byte vocabulary")?;
            let _ = state.step(piece, self.kinds[id as usize], 4 * 1024 * 1024)?;
        }
        let mut expected = Vec::new();
        let mut published = Vec::new();
        for &id in tokens {
            let piece = self
                .pieces
                .get(id as usize)
                .context("reasoning marker token is absent from the resolved byte vocabulary")?;
            expected.extend_from_slice(piece);
            published.extend_from_slice(&state.step(
                piece,
                self.kinds[id as usize],
                4 * 1024 * 1024,
            )?);
        }
        Ok(published.ends_with(&expected)
            && state.retained_bytes() == 0
            && !state.has_pending_prefix())
    }

    pub(crate) fn new_state(&self) -> ByteStreamState {
        ByteStreamState {
            boundary: self.boundary.clone(),
            intermediate_limit: self.intermediate_limit,
            transforms: self
                .transforms
                .iter()
                .map(|strip| match strip {
                    StreamTransformSpec::TokenPrefix(state) => {
                        StreamTransformState::TokenPrefix(*state)
                    }
                    StreamTransformSpec::StripDomain(spec) => StreamTransformState::StripDomain(
                        crate::strip_domain::StripDomainState::new(spec.clone()),
                    ),
                    StreamTransformSpec::Fallback => StreamTransformState::Fallback {
                        held: FallbackRun::default(),
                    },
                    StreamTransformSpec::Utf8 => StreamTransformState::Utf8 { held: Vec::new() },
                    StreamTransformSpec::Replace(spec) => StreamTransformState::Replace {
                        spec: spec.clone(),
                        matched: 0,
                    },
                    StreamTransformSpec::EmptyInsertion(spec) => {
                        StreamTransformState::EmptyInsertion {
                            spec: spec.clone(),
                            started: false,
                        }
                    }
                    StreamTransformSpec::Regex(spec) => StreamTransformState::Regex {
                        spec: spec.clone(),
                        state: spec.new_state(),
                    },
                    StreamTransformSpec::Initial { character, count } => {
                        StreamTransformState::Initial(StripState::Matching {
                            character: *character,
                            remaining: *count,
                            matched: Vec::new(),
                        })
                    }
                    StreamTransformSpec::Trailing { character, count } => {
                        StreamTransformState::Trailing {
                            character: *character,
                            count: *count,
                            held: VecDeque::new(),
                        }
                    }
                })
                .collect(),
        }
    }
}

impl ByteStreamState {
    pub(crate) fn has_pending_prefix(&self) -> bool {
        self.boundary
            .as_ref()
            .is_some_and(|b| b.state.has_pending_eos())
            || self.transforms.iter().any(|strip| match strip {
                StreamTransformState::Fallback { held } => !held.is_empty(),
                StreamTransformState::Utf8 { held } => !held.is_empty(),
                StreamTransformState::Replace { matched, .. } => *matched > 0,
                StreamTransformState::Regex { state, .. } => state.retained_bytes() > 0,
                StreamTransformState::Initial(StripState::Matching { matched, .. }) => {
                    !matched.is_empty()
                }
                StreamTransformState::Trailing {
                    character, held, ..
                } => held.len() % character.len_utf8() != 0,
                _ => false,
            })
    }
    pub(crate) fn is_identity(&self) -> bool {
        self.boundary.is_none()
            && self
                .transforms
                .iter()
                .all(|strip| matches!(strip, StreamTransformState::Initial(StripState::Done)))
    }
    pub(crate) fn has_literal_replace(&self) -> bool {
        self.transforms.iter().any(|stage| {
            matches!(
                stage,
                StreamTransformState::Replace { .. }
                    | StreamTransformState::EmptyInsertion { .. }
                    | StreamTransformState::Regex { .. }
            )
        })
    }
    pub(crate) fn retained_bytes(&self) -> usize {
        self.transforms
            .iter()
            .map(|strip| match strip {
                StreamTransformState::Fallback { held } => held.len(),
                StreamTransformState::Utf8 { held } => held.len(),
                StreamTransformState::Replace { matched, .. } => *matched,
                StreamTransformState::Regex { state, .. } => state.retained_bytes(),
                StreamTransformState::Initial(StripState::Matching { matched, .. }) => {
                    matched.len()
                }
                StreamTransformState::Trailing { held, .. } => held.len(),
                _ => 0,
            })
            .sum()
    }
    pub(crate) fn storage_bytes(&self) -> usize {
        self.retained_bytes()
            + self
                .transforms
                .iter()
                .map(|state| match state {
                    StreamTransformState::Regex { state, .. } => {
                        state.storage_bytes().saturating_sub(state.retained_bytes())
                    }
                    _ => 0,
                })
                .sum::<usize>()
            + self.transforms.len() * std::mem::size_of::<StreamTransformState>()
            + self
                .boundary
                .as_ref()
                .map_or(0, |_| size_of::<BoundaryStream>())
    }
    /// Exact uniquely owned retained payload transferred into a search row.
    /// Immutable programs and shared fallback bytes carry their own original
    /// owners; the row owns its transform vector and mutable local buffers.
    pub(crate) fn unique_storage_bytes(&self) -> anyhow::Result<usize> {
        self.transforms.iter().try_fold(
            self.transforms
                .capacity()
                .checked_mul(std::mem::size_of::<StreamTransformState>())
                .context("decoder search transform backing overflows")?,
            |sum, state| {
                let bytes = match state {
                    StreamTransformState::Fallback { .. } => 0,
                    StreamTransformState::Utf8 { held } => held.capacity(),
                    StreamTransformState::Regex { state, .. } => state.storage_bytes(),
                    StreamTransformState::Initial(StripState::Matching { matched, .. }) => {
                        matched.capacity()
                    }
                    StreamTransformState::Trailing { held, .. } => held.capacity(),
                    _ => 0,
                };
                sum.checked_add(bytes)
                    .context("decoder search mutable backing sum overflows")
            },
        )
    }
    /// Raw continuations which can release only part of a delayed suffix.
    /// Include completion of split matching scalars as well as full characters.
    pub(crate) fn suffix_continuations(&self) -> Vec<Vec<u8>> {
        let mut pieces = std::collections::BTreeSet::new();
        let single_suffix = self
            .transforms
            .iter()
            .filter(|strip| matches!(strip, StreamTransformState::Trailing { .. }))
            .count()
            == 1
            && self.transforms.iter().all(|strip| {
                !matches!(
                    strip,
                    StreamTransformState::Initial(StripState::Matching { .. })
                )
            });
        for strip in &self.transforms {
            let (character, partial) = match strip {
                StreamTransformState::Initial(StripState::Matching {
                    character, matched, ..
                }) => (*character, matched.len()),
                StreamTransformState::Trailing {
                    character, held, ..
                } => (*character, held.len() % character.len_utf8()),
                _ => continue,
            };
            let mut encoded = [0; 4];
            let target = character.encode_utf8(&mut encoded).as_bytes();
            let mut jumped = false;
            if let StreamTransformState::Trailing { count, held, .. } = strip
                && partial == 0
                && held.len() / target.len() < count.get()
            {
                // For one suffix, every shorter filling run has identical
                // terminal output and flushing it cannot repair an already
                // rejected grammar prefix. Jump directly to its first release.
                pieces.insert(target.repeat(count.get() - held.len() / target.len() + 1));
                jumped = single_suffix;
            }
            if !jumped {
                pieces.insert(target.to_vec());
            }
            if partial > 0 {
                pieces.insert(target[partial..].to_vec());
            }
        }
        pieces.into_iter().collect()
    }
    fn contextual_limit_error(
        error: anyhow::Error,
        contextual: bool,
        final_stage: bool,
    ) -> anyhow::Error {
        if !contextual {
            return error;
        }
        let bounds = if let Some(limit) =
            error.downcast_ref::<crate::contextual_decoder::DecoderResourceExceeded>()
        {
            Some((limit.requested, limit.limit))
        } else {
            error
                .downcast_ref::<ByteStreamBufferExceeded>()
                .map(|limit| (limit.retained, limit.limit))
        };
        let Some((requested, limit)) = bounds else {
            return error;
        };
        if final_stage {
            crate::contextual_decoder::DecoderOutputExceeded { requested, limit }.into()
        } else {
            crate::contextual_decoder::DecoderResourceExceeded {
                stage: "canonical intermediate stream output",
                requested,
                limit,
            }
            .into()
        }
    }
    fn contextual_output_capacity(
        requested: usize,
        limit: usize,
        final_stage: bool,
    ) -> anyhow::Result<()> {
        if final_stage {
            crate::contextual_decoder::check_output_capacity(requested, limit)
        } else {
            crate::contextual_decoder::check_working_capacity(
                requested,
                limit,
                "canonical intermediate stream output",
            )
        }
    }
    pub(crate) fn check_buffer(&self, limit: usize) -> anyhow::Result<()> {
        let limit = self.intermediate_limit.unwrap_or(limit);
        let retained = self.retained_bytes();
        if retained > limit {
            if self.intermediate_limit.is_some() {
                return Err(crate::contextual_decoder::DecoderResourceExceeded {
                    stage: "canonical retained stream window",
                    requested: retained,
                    limit,
                }
                .into());
            }
            return Err(ByteStreamBufferExceeded { retained, limit }.into());
        }
        Ok(())
    }
    pub(crate) fn step<'a>(
        &mut self,
        bytes: &'a [u8],
        kind: BytePieceKind,
        limit: usize,
    ) -> anyhow::Result<Cow<'a, [u8]>> {
        let mut work = StreamWork::new(limit.saturating_mul(64).max(4096));
        self.step_with_work(bytes, kind, limit, &mut work)
    }
    pub(crate) fn step_with_work<'a>(
        &mut self,
        bytes: &'a [u8],
        kind: BytePieceKind,
        limit: usize,
        work: &mut StreamWork,
    ) -> anyhow::Result<Cow<'a, [u8]>> {
        work.charge(self.storage_bytes(), "tokenizer.decoder state fork")?;
        if self.boundary.is_some() || self.has_literal_replace() {
            let mut next = self.clone();
            let output = next.step_event(bytes, kind, limit, work)?;
            *self = next;
            return Ok(output);
        }
        self.step_event(bytes, kind, limit, work)
    }
    fn step_event<'a>(
        &mut self,
        bytes: &'a [u8],
        kind: BytePieceKind,
        limit: usize,
        work: &mut StreamWork,
    ) -> anyhow::Result<Cow<'a, [u8]>> {
        let BytePieceKind::TokenEvent { boundary: role, .. } = kind else {
            return self.step_inner(bytes, kind, limit, work);
        };
        let boundary = self
            .boundary
            .as_mut()
            .context("token event lacks its admitted boundary state")?;
        let action = boundary.state.step(role);
        let eos = action
            .flush_eos
            .then(|| (boundary.eos.clone(), boundary.eos_skipped));
        if action.current == onnx_genai_model_io::TokenEventBoundaryCurrent::RemovedBos {
            for stage in &mut self.transforms {
                if let StreamTransformState::TokenPrefix(prefix) = stage {
                    let _ = prefix.observe(&onnx_genai_model_io::TokenEventPiece::SkippedSpecial);
                }
            }
        }
        // Ordinary events reuse the existing Cow/output buffer. Only a released
        // delayed EOS needs two deltas joined; no pending token is heap-copied.
        let Some((eos, skipped)) = eos else {
            if action.current == onnx_genai_model_io::TokenEventBoundaryCurrent::Observe {
                return self.step_inner(bytes, kind.lexical(), limit, work);
            }
            self.check_buffer(limit)?;
            return Ok(Cow::Borrowed(&[]));
        };
        work.charge(eos.len(), "delayed EOS token bytes")?;
        let first = self.step_inner(
            &eos,
            if skipped {
                BytePieceKind::Skipped
            } else {
                BytePieceKind::Text
            },
            limit,
            work,
        )?;
        let mut output = match first {
            Cow::Owned(bytes) => bytes,
            Cow::Borrowed(bytes) => {
                work.copies(bytes.len(), 1, "delayed EOS output copy")?;
                let mut owned = Vec::new();
                owned
                    .try_reserve_exact(bytes.len())
                    .context("allocate admitted delayed EOS output")?;
                owned.extend_from_slice(bytes);
                owned
            }
        };
        if action.current == onnx_genai_model_io::TokenEventBoundaryCurrent::Observe {
            let current = self.step_inner(
                bytes,
                kind.lexical(),
                limit.saturating_sub(output.len()),
                work,
            )?;
            let total = output
                .len()
                .checked_add(current.len())
                .context("boundary delta sum overflows")?;
            ensure!(
                total <= limit,
                "token boundary output exceeds its admitted response limit"
            );
            // Existing mutable workspace reserves eight response windows. This
            // join has at most old output + current delta + replacement output
            // simultaneously; reserve exactly and charge every copied byte.
            let peak = output
                .capacity()
                .checked_add(current.len())
                .and_then(|n| n.checked_add(total))
                .context("boundary join peak overflows")?;
            crate::contextual_decoder::check_working_capacity(
                peak,
                limit.saturating_mul(4),
                "delayed EOS output join",
            )?;
            work.copies(total, 2, "delayed EOS output join/reallocation")?;
            output
                .try_reserve_exact(current.len())
                .context("allocate admitted delayed EOS/current join")?;
            output.extend_from_slice(&current);
        }
        self.check_buffer(limit)?;
        Ok(Cow::Owned(output))
    }
    fn step_inner<'a>(
        &mut self,
        bytes: &'a [u8],
        kind: BytePieceKind,
        limit: usize,
        work: &mut StreamWork,
    ) -> anyhow::Result<Cow<'a, [u8]>> {
        if kind == BytePieceKind::Skipped {
            for stage in &mut self.transforms {
                if let StreamTransformState::TokenPrefix(state) = stage {
                    let _ = state.observe(&onnx_genai_model_io::TokenEventPiece::SkippedSpecial);
                }
            }
            return Ok(Cow::Borrowed(&[]));
        }
        if self.is_identity() {
            if bytes.len() > limit {
                if self.intermediate_limit.is_some() {
                    return Err(crate::contextual_decoder::DecoderOutputExceeded {
                        requested: bytes.len(),
                        limit,
                    }
                    .into());
                }
                return Err(ByteStreamBufferExceeded {
                    retained: bytes.len(),
                    limit,
                }
                .into());
            }
            return Ok(Cow::Borrowed(bytes));
        }
        let input_limit = self.intermediate_limit.unwrap_or(limit);
        if bytes.len() > input_limit {
            if self.intermediate_limit.is_some() {
                return Err(crate::contextual_decoder::DecoderResourceExceeded {
                    stage: "canonical input stream chunk",
                    requested: bytes.len(),
                    limit: input_limit,
                }
                .into());
            }
            return Err(ByteStreamBufferExceeded {
                retained: bytes.len(),
                limit: input_limit,
            }
            .into());
        }
        work.charge(bytes.len(), "tokenizer.decoder input copy")?;
        let mut output = Vec::new();
        output.try_reserve_exact(bytes.len()).context(
            "allocate bounded decoder input delta; free memory or reduce response buffer",
        )?;
        output.extend_from_slice(bytes);
        let stages = self.transforms.len();
        let contextual = self.intermediate_limit.is_some();
        for (index, strip) in self.transforms.iter_mut().enumerate() {
            let limit = if index + 1 == stages {
                limit
            } else {
                self.intermediate_limit.unwrap_or(limit)
            };
            output = if let StreamTransformState::TokenPrefix(state) = strip {
                let event = onnx_genai_model_io::TokenEventPiece::Visible(output);
                let next = state.observe(&event);
                work.copies(next.len(), 1, "token-event prefix projection")?;
                next.to_vec()
            } else if let StreamTransformState::StripDomain(domain) = strip {
                domain.observe(&output, work)?;
                output
            } else if let StreamTransformState::Fallback { held } = strip {
                if kind == BytePieceKind::FallbackBytes {
                    work.copies(
                        held.len()
                            .checked_add(output.len())
                            .context("ByteFallback run work overflow")?,
                        4,
                        "tokenizer.decoder ByteFallback run",
                    )?;
                    *held = held.appended(&output, limit, work)?;
                    Vec::new()
                } else {
                    work.copies(
                        held.output_length()?
                            .checked_add(output.len())
                            .context("ByteFallback boundary work overflow")?,
                        4,
                        "tokenizer.decoder ByteFallback boundary",
                    )?;
                    if contextual {
                        Self::contextual_output_capacity(
                            held.output_length()?
                                .checked_add(output.len())
                                .context("canonical ByteFallback boundary length overflows")?,
                            limit,
                            index + 1 == stages,
                        )?;
                    }
                    let mut joined = fallback_output(held, limit)?;
                    ensure!(
                        joined
                            .len()
                            .checked_add(output.len())
                            .is_some_and(|n| n <= limit),
                        "ByteFallback boundary exceeds its {limit}-byte response budget; increase buffer"
                    );
                    joined.try_reserve_exact(output.len()).context("grow bounded ByteFallback boundary delta; free memory or reduce response buffer")?;
                    joined.extend(output);
                    *held = FallbackRun::default();
                    joined
                }
            } else {
                strip.apply(&output, limit, work).map_err(|error| {
                    Self::contextual_limit_error(error, contextual, index + 1 == stages)
                })?
            };
        }
        Ok(Cow::Owned(output))
    }
    fn flush(
        &mut self,
        terminal: bool,
        limit: usize,
        work: &mut StreamWork,
    ) -> anyhow::Result<Vec<u8>> {
        work.charge(
            self.storage_bytes(),
            "tokenizer.decoder terminal state scan",
        )?;
        let mut output = Vec::new();
        let stages = self.transforms.len();
        let contextual = self.intermediate_limit.is_some();
        for (index, strip) in self.transforms.iter_mut().enumerate() {
            let limit = if index + 1 == stages {
                limit
            } else {
                self.intermediate_limit.unwrap_or(limit)
            };
            let mut next = if let StreamTransformState::StripDomain(domain) = strip {
                domain.observe(&output, work)?;
                output
            } else if matches!(strip, StreamTransformState::Fallback { .. }) {
                output
            } else {
                strip.apply(&output, limit, work).map_err(|error| {
                    Self::contextual_limit_error(error, contextual, index + 1 == stages)
                })?
            };
            let tail_bound = match &*strip {
                StreamTransformState::Fallback { held } if terminal => held.output_length()?,
                StreamTransformState::Utf8 { held } if terminal && !held.is_empty() => 3,
                StreamTransformState::Replace { matched, .. } => *matched,
                StreamTransformState::Initial(StripState::Matching { matched, .. }) if terminal => {
                    matched.len()
                }
                StreamTransformState::Trailing {
                    character, held, ..
                } if !terminal || held.len() % character.len_utf8() != 0 => held.len(),
                _ => 0,
            };
            if contextual {
                Self::contextual_output_capacity(
                    next.len()
                        .checked_add(tail_bound)
                        .context("canonical EOF working length overflows")?,
                    limit,
                    index + 1 == stages,
                )?;
            }
            ensure!(
                next.len()
                    .checked_add(tail_bound)
                    .is_some_and(|n| n <= limit),
                "decoder EOF exceeds its {limit}-byte response budget; increase the response buffer"
            );
            work.copies(tail_bound, 4, "tokenizer.decoder EOF release")?;
            let tail = if let StreamTransformState::Fallback { held } = strip {
                if terminal {
                    let tail = fallback_output(held, limit.saturating_sub(next.len()))?;
                    *held = FallbackRun::default();
                    tail
                } else {
                    Vec::new()
                }
            } else if let StreamTransformState::Regex { spec, state } = strip {
                if terminal {
                    let budget = work.matcher_budget()?;
                    spec.step(state, &[], true, limit.saturating_sub(next.len()), &budget)
                        .map_err(|error| {
                            Self::contextual_limit_error(error, contextual, index + 1 == stages)
                        })?
                } else {
                    Vec::new()
                }
            } else {
                strip.finish(terminal)?
            };
            if contextual {
                Self::contextual_output_capacity(
                    next.len()
                        .checked_add(tail.len())
                        .context("canonical EOF emitted length overflows")?,
                    limit,
                    index + 1 == stages,
                )?;
            }
            ensure!(
                next.len()
                    .checked_add(tail.len())
                    .is_some_and(|n| n <= limit),
                "decoder EOF exceeds its {limit}-byte response budget; increase the response buffer"
            );
            next.extend(tail);
            output = next;
        }
        Ok(output)
    }
    /// Bytes which must become visible if more non-stripped text follows.
    /// Do not confuse this provisional suffix with terminal stripped output.
    pub(crate) fn provisional_tail(&self, limit: usize) -> anyhow::Result<Vec<u8>> {
        self.clone().flush(
            false,
            limit,
            &mut StreamWork::new(limit.saturating_mul(64).max(4096)),
        )
    }
    pub(crate) fn finish(&mut self, limit: usize) -> anyhow::Result<Vec<u8>> {
        self.finish_with_work(
            limit,
            &mut StreamWork::new(limit.saturating_mul(64).max(4096)),
        )
    }
    pub(crate) fn finish_with_work(
        &mut self,
        limit: usize,
        work: &mut StreamWork,
    ) -> anyhow::Result<Vec<u8>> {
        work.charge(self.storage_bytes(), "tokenizer.decoder EOF fork")?;
        let mut next = self.clone();
        if let Some(boundary) = &mut next.boundary {
            boundary.state.finish();
        }
        let output = next.flush(true, limit, work)?;
        *self = next;
        Ok(output)
    }
}

fn fallback_output(run: &FallbackRun, limit: usize) -> anyhow::Result<Vec<u8>> {
    let length = run.output_length()?;
    ensure!(
        length <= limit,
        "ByteFallback replacement run exceeds its {limit}-byte response budget; increase buffer or repair byte sequence"
    );
    let mut output = Vec::new();
    output.try_reserve_exact(length).context(
        "allocate bounded ByteFallback boundary output; free memory or shorten generation",
    )?;
    if let FallbackRun::Buffered { bytes, .. } = run
        && std::str::from_utf8(bytes).is_ok()
    {
        output.extend_from_slice(bytes);
    } else {
        for _ in 0..run.len() {
            output.extend_from_slice("�".as_bytes());
        }
    }
    Ok(output)
}

fn replacement_byte(
    spec: &LiteralReplacement,
    matched: &mut usize,
    byte: u8,
    mut emit: impl FnMut(&[u8]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    while *matched > 0 && spec.pattern[*matched] != byte {
        let next = spec.failure[*matched - 1];
        emit(&spec.pattern[..*matched - next])?;
        *matched = next;
    }
    if spec.pattern[*matched] == byte {
        *matched += 1;
        if *matched == spec.pattern.len() {
            emit(&spec.content)?;
            *matched = 0;
        }
    } else {
        emit(&[byte])?;
    }
    Ok(())
}

impl StreamTransformState {
    fn apply(
        &mut self,
        bytes: &[u8],
        limit: usize,
        work: &mut StreamWork,
    ) -> anyhow::Result<Vec<u8>> {
        if let Self::TokenPrefix(_) = self {
            work.copies(bytes.len(), 1, "token-event prefix EOF passthrough")?;
            return Ok(bytes.to_vec());
        }
        if let Self::StripDomain(domain) = self {
            domain.observe(bytes, work)?;
            work.copies(bytes.len(), 1, "tokenizer.decoder Strip domain passthrough")?;
            let mut output = Vec::new();
            output
                .try_reserve_exact(bytes.len())
                .context("allocate Strip domain passthrough inside admitted workspace")?;
            output.extend_from_slice(bytes);
            return Ok(output);
        }
        if let Self::Regex { spec, state } = self {
            let budget = work.matcher_budget()?;
            return spec.step(state, bytes, false, limit, &budget);
        }
        if let Self::Utf8 { held } = self {
            let length = held
                .len()
                .checked_add(bytes.len())
                .context("canonical UTF8 input overflow")?;
            work.copies(length, 12, "tokenizer.decoder canonical UTF8")?;
            let mut input = Vec::new();
            input.try_reserve_exact(length).context(
                "allocate bounded canonical UTF8 input; free memory or shorten response",
            )?;
            input.extend_from_slice(held);
            input.extend_from_slice(bytes);
            let mut length = 0usize;
            let mut at = 0;
            while at < input.len() {
                match std::str::from_utf8(&input[at..]) {
                    Ok(valid) => {
                        length = length
                            .checked_add(valid.len())
                            .context("canonical UTF8 length overflow")?;
                        break;
                    }
                    Err(error) => {
                        length = length
                            .checked_add(error.valid_up_to())
                            .context("canonical UTF8 length overflow")?;
                        at += error.valid_up_to();
                        if let Some(n) = error.error_len() {
                            length = length
                                .checked_add(3)
                                .context("canonical UTF8 replacement overflow")?;
                            at += n;
                        } else {
                            break;
                        }
                    }
                }
            }
            if work.matcher.is_some() && length > limit {
                return Err(ByteStreamBufferExceeded {
                    retained: length,
                    limit,
                }
                .into());
            }
            ensure!(
                length <= limit,
                "canonical UTF8 output exceeds its {limit}-byte decoder budget; increase response buffer"
            );
            let mut output = Vec::new();
            output
                .try_reserve_exact(length)
                .context("allocate bounded canonical UTF8 delta; free memory or reduce output")?;
            at = 0;
            held.clear();
            while at < input.len() {
                match std::str::from_utf8(&input[at..]) {
                    Ok(valid) => {
                        output.extend_from_slice(valid.as_bytes());
                        break;
                    }
                    Err(error) => {
                        output.extend_from_slice(&input[at..at + error.valid_up_to()]);
                        at += error.valid_up_to();
                        if let Some(n) = error.error_len() {
                            output.extend_from_slice("�".as_bytes());
                            at += n;
                        } else {
                            held.extend_from_slice(&input[at..]);
                            break;
                        }
                    }
                }
            }
            return Ok(output);
        }
        if let Self::EmptyInsertion { spec, started } = self {
            // The canonical decoder special-cases an empty string: it has no
            // zero-width matches. Wait for the first actual scalar, then emit
            // each boundary once, independent of model token/chunk boundaries.
            let text = std::str::from_utf8(bytes).with_context(|| format!("{} empty Replace requires complete canonical Unicode scalars from the resolved fused decoder; repair the preceding decoder contract", spec.path))?;
            let scalars = text.chars().count();
            let boundaries = scalars
                .checked_add(usize::from(!*started && scalars > 0))
                .context("empty Replace boundary count overflow")?;
            let length = boundaries
                .checked_mul(spec.content.len())
                .and_then(|n| n.checked_add(bytes.len()))
                .context("empty Replace output length overflow; shorten replacement content")?;
            if length > limit {
                return Err(ByteStreamBufferExceeded {
                    retained: length,
                    limit,
                }
                .into());
            }
            work.copies(bytes.len(), 2, &spec.path)?;
            work.copies(length, 2, &spec.path)?;
            let mut output = Vec::new();
            output.try_reserve_exact(length).with_context(|| format!("allocate admitted {} empty Replace output; reduce content or free Host headroom", spec.path))?;
            if scalars > 0 {
                if !*started {
                    output.extend_from_slice(&spec.content);
                }
                for scalar in text.chars() {
                    let mut encoded = [0; 4];
                    output.extend_from_slice(scalar.encode_utf8(&mut encoded).as_bytes());
                    output.extend_from_slice(&spec.content);
                }
                *started = true;
            }
            return Ok(output);
        }
        if let Self::Replace { spec, matched } = self {
            // Count on a private scalar state before allocating or mutating live state.
            work.copies(
                bytes
                    .len()
                    .checked_add(*matched)
                    .context("literal Replace work overflow")?,
                4,
                &spec.path,
            )?;
            let mut cursor = *matched;
            let mut length = 0usize;
            for &byte in bytes {
                replacement_byte(spec, &mut cursor, byte, |part| {
                    work.charge(part.len(), &spec.path)?;
                    length = length
                        .checked_add(part.len())
                        .context("Replace output length overflow")?;
                    if work.matcher.is_some() && length > limit {
                        return Err(ByteStreamBufferExceeded {
                            retained: length,
                            limit,
                        }
                        .into());
                    }
                    ensure!(
                        length <= limit,
                        "{} replacement expands past the {limit}-byte response budget; shorten content or increase the response buffer",
                        spec.path
                    );
                    Ok(())
                })?;
            }
            work.charge(length, &spec.path)?;
            let mut output = Vec::new();
            output.try_reserve_exact(length).with_context(||format!("allocate bounded replacement output at {}; reduce response budget/content or free memory",spec.path))?;
            for &byte in bytes {
                replacement_byte(spec, matched, byte, |part| {
                    output.extend_from_slice(part);
                    Ok(())
                })?;
            }
            return Ok(output);
        }
        ensure!(
            bytes
                .len()
                .checked_add(match self {
                    Self::Initial(StripState::Matching { matched, .. }) => matched.len(),
                    Self::Trailing { held, .. } => held.len(),
                    _ => 0,
                })
                .is_some_and(|n| n <= limit),
            "Strip input plus retained bytes exceeds its {limit}-byte decoder budget; increase the response buffer"
        );
        let retained = match self {
            Self::Initial(StripState::Matching { matched, .. }) => matched.len(),
            Self::Trailing { held, .. } => held.len(),
            _ => 0,
        };
        work.copies(
            bytes
                .len()
                .checked_add(retained)
                .context("Strip work overflow")?,
            4,
            "tokenizer.decoder Strip",
        )?;
        Ok(self.apply_strip(bytes))
    }
    fn apply_strip(&mut self, bytes: &[u8]) -> Vec<u8> {
        match self {
            Self::TokenPrefix(_)
            | Self::StripDomain(_)
            | Self::Fallback { .. }
            | Self::Utf8 { .. }
            | Self::Replace { .. }
            | Self::EmptyInsertion { .. }
            | Self::Regex { .. } => {
                unreachable!("Replace handled by bounded transform")
            }
            Self::Initial(strip) => strip.apply(bytes),
            Self::Trailing {
                character,
                count,
                held,
            } => {
                let mut encoded = [0; 4];
                let target = character.encode_utf8(&mut encoded).as_bytes();
                let mut output = Vec::new();
                for &byte in bytes {
                    if byte == target[held.len() % target.len()] {
                        held.push_back(byte);
                        if held.len() / target.len() > count.get() {
                            for _ in 0..target.len() {
                                output.push(
                                    held.pop_front().expect("retained complete Strip character"),
                                );
                            }
                        }
                    } else {
                        output.extend(held.drain(..));
                        if byte == target[0] {
                            held.push_back(byte);
                        } else {
                            output.push(byte);
                        }
                    }
                }
                output
            }
        }
    }
    fn finish(&mut self, terminal: bool) -> anyhow::Result<Vec<u8>> {
        Ok(match self {
            Self::TokenPrefix(_) => Vec::new(),
            Self::StripDomain(domain) => {
                if terminal {
                    domain.finish()?;
                }
                Vec::new()
            }
            Self::Fallback { .. } => unreachable!("ByteFallback EOF uses bounded fallible flush"),
            Self::Utf8 { held } => {
                if terminal && !held.is_empty() {
                    held.clear();
                    "�".as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            Self::Replace { spec, matched } => {
                let tail = spec.pattern[..*matched].to_vec();
                *matched = 0;
                tail
            }
            Self::EmptyInsertion { .. } => Vec::new(),
            Self::Regex { .. } => unreachable!("Regex EOF uses bounded fallible matching"),
            Self::Initial(strip) => {
                if terminal {
                    strip.finish()
                } else {
                    Vec::new()
                }
            }
            Self::Trailing {
                character, held, ..
            } => {
                let partial = held.len() % character.len_utf8();
                if terminal && partial == 0 {
                    held.clear();
                    Vec::new()
                } else {
                    held.drain(..).collect()
                }
            }
        })
    }
}

impl StripState {
    fn apply(&mut self, bytes: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            match self {
                Self::Done => {
                    output.extend_from_slice(&bytes[at..]);
                    break;
                }
                Self::Matching {
                    character,
                    remaining,
                    matched,
                } => {
                    let mut encoded = [0; 4];
                    let target = character.encode_utf8(&mut encoded).as_bytes();
                    if target.get(matched.len()) != Some(&bytes[at]) {
                        output.extend_from_slice(matched);
                        output.extend_from_slice(&bytes[at..]);
                        *self = Self::Done;
                        break;
                    }
                    matched.push(bytes[at]);
                    at += 1;
                    if matched.len() == target.len() {
                        matched.clear();
                        if let Some(next) = NonZeroUsize::new(remaining.get() - 1) {
                            *remaining = next;
                        } else {
                            *self = Self::Done;
                        }
                    }
                }
            }
        }
        output
    }
    fn finish(&mut self) -> Vec<u8> {
        match std::mem::replace(self, Self::Done) {
            Self::Matching { matched, .. } => matched,
            Self::Done => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn boundary_state_hash_work_is_independent_of_shared_eos_length() {
        use std::hash::{Hash, Hasher};
        #[derive(Default)]
        struct CountHasher(usize);
        impl Hasher for CountHasher {
            fn write(&mut self, bytes: &[u8]) {
                self.0 += bytes.len();
            }
            fn finish(&self) -> u64 {
                0
            }
        }
        let small = super::BoundaryStream {
            state: Default::default(),
            eos: std::sync::Arc::from(&b"x"[..]),
            eos_skipped: false,
        };
        let large = super::BoundaryStream {
            state: Default::default(),
            eos: std::sync::Arc::from(vec![b'x'; 1024 * 1024]),
            eos_skipped: false,
        };
        let mut small_work = CountHasher::default();
        let mut large_work = CountHasher::default();
        small.hash(&mut small_work);
        large.hash(&mut large_work);
        assert_eq!(small_work.0, large_work.0);
        assert!(small_work.0 > 0);
        assert!(small == small.clone());
        let mut pending = small.clone();
        let _ = pending
            .state
            .step(onnx_genai_model_io::TokenEventBoundaryRole {
                remove_first_bos: false,
                remove_last_eos: true,
            });
        assert!(small != pending);
        let other_catalog = super::BoundaryStream {
            state: Default::default(),
            eos: std::sync::Arc::from(&b"x"[..]),
            eos_skipped: false,
        };
        assert!(small != other_catalog);
    }
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn semantic_state_key_excludes_late_program_profile_and_real_funding_mutation()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use std::{
            collections::HashMap,
            hash::{DefaultHasher, Hash, Hasher},
        };
        fn digest(value: &ByteStreamState) -> u64 {
            let mut hasher = DefaultHasher::new();
            value.hash(&mut hasher);
            hasher.finish()
        }
        let scope = crate::ProcessorAllocationScope::standalone(1024 * 1024);
        let funding =
            Arc::new(scope.reserve_external(128, crate::ProcessorAllocationRole::Scratch)?);
        let budget =
            fancy_regex::budget::ExecutionBudget::precompiled(1_000_000, 4096, Arc::new(|| false));
        let work = StreamWork::with_matcher_budget(1_000_000, budget.clone());
        let held = FallbackRun::default().appended(b"a", 128, &work)?;
        let prepared = fancy_regex::Regex::new_reusable(r"(a+)\1")?;
        // Clone is a supported real model-program operation. It retains its
        // compiled instruction/NFA backing and starts with an empty profile.
        let program = Arc::new((*prepared).clone());
        assert!(program.immutable_profile().is_err());
        let spec = crate::regex_replace::RegexReplacement::identity_fixture(
            program.clone(),
            funding.clone(),
        );
        let different_spec = crate::regex_replace::RegexReplacement::identity_fixture(
            program.clone(),
            funding.clone(),
        );
        let different = ByteStreamState {
            boundary: None,
            transforms: vec![
                StreamTransformState::Fallback { held: held.clone() },
                StreamTransformState::Regex {
                    state: different_spec.new_state(),
                    spec: different_spec.clone(),
                },
            ],
            intermediate_limit: Some(4096),
        };
        let original = ByteStreamState {
            boundary: None,
            transforms: vec![
                StreamTransformState::Fallback { held },
                StreamTransformState::Regex {
                    state: spec.new_state(),
                    spec: spec.clone(),
                },
            ],
            intermediate_limit: Some(4096),
        };
        let cloned = original.clone();
        assert!(original == cloned);
        assert!(
            original != different,
            "separate specification identities must not coalesce"
        );
        let before = digest(&original);
        // Primitive buckets explicitly retain exact state equality on collision;
        // the test does not rely on hashes of different states being unequal.
        let mut lookup: HashMap<u64, Vec<ByteStreamState>> = HashMap::new();
        lookup.entry(before).or_default().push(original.clone());
        lookup
            .entry(digest(&different))
            .or_default()
            .push(different.clone());
        let used = scope.memory_governor().used(Tier::Host);
        program.prepare_immutable_profile()?;
        assert!(
            program.immutable_profile().is_ok(),
            "exercise actual OnceLock initialization"
        );
        let scratch = scope.allocate::<u64>(4, crate::ProcessorAllocationRole::Scratch)?;
        assert!(scope.memory_governor().used(Tier::Host) > used);
        for key in [&original, &cloned, &different] {
            let matches = lookup
                .get(&digest(key))
                .into_iter()
                .flatten()
                .filter(|stored| *stored == key)
                .count();
            assert_eq!(
                matches, 1,
                "late profile/funding state must preserve exact lookup and separate identities"
            );
        }
        assert_eq!(digest(&original), before);
        assert_eq!(digest(&cloned), before);
        assert!(original == cloned);
        drop(scratch);
        assert_eq!(scope.memory_governor().used(Tier::Host), used);
        assert_eq!(
            lookup
                .get(&before)
                .unwrap()
                .iter()
                .filter(|stored| **stored == original)
                .count(),
            1
        );
        drop(lookup);
        drop(original);
        drop(cloned);
        drop(different);
        drop(spec);
        drop(different_spec);
        drop(funding);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            0,
            "last semantic key must release its unique funded backing"
        );
        Ok(())
    }

    #[test]
    fn shared_fallback_payload_keeps_alias_values_and_local_refusal_is_retryable() {
        let budget =
            fancy_regex::budget::ExecutionBudget::precompiled(1_000_000, 96, Arc::new(|| false));
        let work = StreamWork::with_matcher_budget(1_000_000, budget);
        let source = FallbackRun::default();
        let first = source.appended(&[b'a'; 64], 128, &work).unwrap();
        let shared = first.clone();
        drop(first);
        let refused = shared
            .appended(b"b", 128, &work)
            .err()
            .expect("simultaneously live fallback scratch exceeds local capacity");
        assert!(crate::decoded_text_resource_limit(&refused), "{refused:#}");
        assert_eq!(shared.output_length().unwrap(), 64);
        drop(shared);
        let retry = source.appended(&[b'a'; 65], 128, &work).unwrap();
        assert_eq!(retry.output_length().unwrap(), 65);
    }

    fn tokenizer(decoder: Value, overrides: &[(u32, &str)]) -> Tokenizer {
        let mut config: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        let vocab = config["model"]["vocab"].as_object_mut().unwrap();
        for (id, piece) in overrides {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(u64::from(*id)))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            assert!(vocab.insert((*piece).into(), json!(id)).is_none());
        }
        config["model"] = json!({"type":"BPE","vocab":config["model"]["vocab"],"merges":[],"unk_token":"<unk>","byte_fallback":true});
        config["decoder"] = decoder;
        config["added_tokens"] = json!([{"id":3,"content":"<eos>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}]);
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
        Tokenizer::from_file(path).unwrap()
    }

    fn matches_decoding(
        tokenizer: &Tokenizer,
        policy: SpecialTokenHandling,
        ids: &[u32],
    ) -> Vec<u8> {
        let contract = ByteStreamContract::resolve(tokenizer, policy)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        let mut output = Vec::new();
        for (index, &id) in ids.iter().enumerate() {
            output.extend_from_slice(
                &state
                    .step(
                        &contract.pieces[id as usize],
                        contract.kinds[id as usize],
                        4096,
                    )
                    .unwrap(),
            );
            let mut at_end = state.clone();
            let mut bytes = output.clone();
            bytes.extend(at_end.finish(4096).unwrap());
            match std::str::from_utf8(&bytes) {
                Ok(text) => {
                    let actual = match policy {
                        SpecialTokenHandling::Skip => tokenizer.decode(&ids[..=index]),
                        SpecialTokenHandling::Preserve => {
                            tokenizer.decode_with_special_tokens(&ids[..=index])
                        }
                    }
                    .unwrap();
                    assert_eq!(text, actual, "{policy:?}, {:?}", &ids[..=index]);
                }
                Err(error) => assert!(
                    error.error_len().is_none(),
                    "invalid test byte stream {bytes:?}"
                ),
            }
        }
        output.extend(state.finish(4096).unwrap());
        output
    }

    #[test]
    fn gguf_sentencepiece_stream_matches_all_official_decode_histories() {
        let mut cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../onnx-genai-model-io/tests/fixtures/sentencepiece-decode-reference.json"
        )))
        .unwrap();
        assert_eq!(cases.len(), 72);
        for case in &mut cases {
            case["fixture"] = format!(
                "spm-decode-{}-{}.gguf",
                case["prefix"].as_bool().unwrap(),
                case["bos_policy"].as_str().unwrap()
            )
            .into();
        }
        let edges: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../onnx-genai-model-io/tests/fixtures/sentencepiece-edge-cases.json"
        )))
        .unwrap();
        let edge_cases = edges["decode"].as_array().unwrap();
        assert_eq!(edge_cases.len(), 216);
        for mut case in edge_cases.clone() {
            case["fixture"] = format!("spm-edge-{}.gguf", case["name"].as_str().unwrap()).into();
            cases.push(case);
        }
        assert_eq!(cases.len(), 288);
        for case in cases {
            let name = case["fixture"].as_str().unwrap();
            let bytes = std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../onnx-genai-model-io/tests/fixtures")
                    .join(name),
            )
            .unwrap();
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("tokenizer.data");
            std::fs::write(&path, bytes).unwrap();
            let tokenizer = onnx_genai_model_io::TokenizerAsset {
                path,
                format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
            }
            .load()
            .unwrap();
            drop(root);
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let policy = if case["unparse_special"] == true {
                SpecialTokenHandling::Preserve
            } else {
                SpecialTokenHandling::Skip
            };
            let options = crate::GenerateOptions {
                max_new_tokens: ids.len().max(1),
                max_constraint_bytes: 4096,
                preserved_tokens: if policy == SpecialTokenHandling::Preserve {
                    tokenizer
                        .inner()
                        .get_added_vocabulary()
                        .get_added_tokens_decoder()
                        .keys()
                        .copied()
                        .collect()
                } else {
                    Default::default()
                },
                ..Default::default()
            };
            let required = workspace_bytes(&tokenizer, &options)
                .unwrap()
                .expect("resolved event codec must declare workspace");
            let scope = crate::ProcessorAllocationScope::standalone(required);
            let mut publication =
                crate::tokenization::TokenTextDecoder::prepared(&tokenizer, &options, &scope)
                    .unwrap();
            let mut published = String::new();
            for &id in &ids {
                published.push_str(&publication.step(&tokenizer, id).unwrap());
            }
            published.push_str(&publication.finish(&tokenizer).unwrap());
            assert_eq!(
                published,
                case["text"].as_str().unwrap(),
                "publication {case:?}"
            );
            let output = matches_decoding(&tokenizer, policy, &ids);
            assert_eq!(
                String::from_utf8(output).unwrap(),
                case["text"].as_str().unwrap(),
                "{case:?}"
            );
        }
    }

    #[test]
    fn composed_byte_fallback_stream_matches_token_local_replacement_and_prefix_stripping() {
        let tokenizer = tokenizer(
            json!({"type":"Sequence","decoders":[
                {"type":"Replace","pattern":{"String":"¤"},"content":" "},
                {"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}
            ]}),
            &[
                (4, "<0xE7>"),
                (5, "<0xB5>"),
                (16, "<0x82>"),
                (22, "¤\""),
                (23, "\""),
                (26, "A"),
            ],
        );
        assert_eq!(
            matches_decoding(
                &tokenizer,
                SpecialTokenHandling::Skip,
                &[22, 4, 5, 16, 23, 3]
            ),
            "\"終\"".as_bytes()
        );
        assert_eq!(
            matches_decoding(&tokenizer, SpecialTokenHandling::Skip, &[3, 22, 26, 23]),
            b"\"A\""
        );
        assert_eq!(
            matches_decoding(&tokenizer, SpecialTokenHandling::Preserve, &[3, 22, 26, 23]),
            b"<eos> \"A\""
        );
    }

    #[test]
    fn composed_prefix_transforms_hold_unicode_and_compose_in_declared_order() {
        let unicode = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":"終","start":2,"stop":0}]}),
            &[
                (4, "<0xE7>"),
                (5, "<0xB5>"),
                (16, "<0x82>"),
                (23, "\""),
                (26, "A"),
            ],
        );
        assert_eq!(
            matches_decoding(
                &unicode,
                SpecialTokenHandling::Skip,
                &[4, 5, 16, 4, 5, 16, 23, 26, 23]
            ),
            b"\"A\""
        );
        let ordered = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":" ","start":1,"stop":0},{"type":"Strip","content":"_","start":1,"stop":0}]}),
            &[(22, " _"), (23, "\""), (26, "A")],
        );
        assert_eq!(
            matches_decoding(&ordered, SpecialTokenHandling::Skip, &[22, 23, 26, 23]),
            b"\"A\""
        );
    }

    #[test]
    fn composed_byte_level_uses_its_fused_scope_and_unmapped_glyph_fallback() {
        let tokenizer = tokenizer(
            json!({"type":"Sequence","decoders":[
                {"type":"Replace","pattern":{"String":"_"},"content":"Ġ"},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
                {"type":"Strip","content":" ","start":1,"stop":0}
            ]}),
            &[(4, "Ã"), (5, "©"), (22, "_\""), (23, "\""), (25, "😀")],
        );
        assert_eq!(
            matches_decoding(&tokenizer, SpecialTokenHandling::Skip, &[22, 4, 5, 23]),
            "\"é\"".as_bytes()
        );
        assert_eq!(
            matches_decoding(&tokenizer, SpecialTokenHandling::Skip, &[23, 25, 23]),
            "\"😀\"".as_bytes()
        );
    }

    #[test]
    fn trailing_transforms_match_fused_decoder_and_hold_only_a_bounded_suffix() {
        for character in ['x', 'é', '終'] {
            let tokenizer = tokenizer(
                json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
                {"type":"Strip","content":character.to_string(),"start":0,"stop":2}]}),
                &[],
            );
            let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                .unwrap()
                .unwrap();
            for text in [
                format!("abc{character}{character}{character}"),
                format!("abc{character}z{character}"),
                format!("abc{character}{character}z"),
            ] {
                for chunk in 1..=text.len() {
                    let mut state = contract.new_state();
                    let mut output = Vec::new();
                    for bytes in text.as_bytes().chunks(chunk) {
                        output.extend_from_slice(
                            &state.step(bytes, BytePieceKind::Text, 4096).unwrap(),
                        );
                        assert!(state.retained_bytes() < 3 * character.len_utf8());
                    }
                    let mut preview = output.clone();
                    preview.extend(state.provisional_tail(4096).unwrap());
                    assert_eq!(preview, text.as_bytes());
                    output.extend(state.finish(4096).unwrap());
                    let expected = tokenizer
                        .inner()
                        .get_decoder()
                        .unwrap()
                        .decode_chain(vec![text.clone()])
                        .unwrap()
                        .join("");
                    assert_eq!(
                        output,
                        expected.as_bytes(),
                        "{character:?}, {text:?}, {chunk}"
                    );
                }
            }
        }
    }

    #[test]
    fn composed_trailing_transforms_match_canonical_decoding_without_retracting_bytes() {
        for stages in [
            json!([{ "type":"Strip","content":"x","start":1,"stop":2},{"type":"Strip","content":"y","start":0,"stop":1}]),
            json!([{ "type":"Strip","content":"é","start":0,"stop":2},{"type":"Strip","content":"x","start":0,"stop":1}]),
            json!([{ "type":"Strip","content":"x","start":0,"stop":1},{"type":"Strip","content":"é","start":0,"stop":2}]),
        ] {
            let mut decoders = vec![json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
            decoders.extend(stages.as_array().unwrap().iter().cloned());
            let tokenizer = tokenizer(json!({"type":"Sequence","decoders":decoders}), &[]);
            let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                .unwrap()
                .unwrap();
            for text in ["xxxAyyyxx", "abcééxx", "abcxxéé", "abcéxéx", "xéAxxéé"] {
                let expected = tokenizer
                    .inner()
                    .get_decoder()
                    .unwrap()
                    .decode_chain(vec![text.into()])
                    .unwrap()
                    .join("");
                for chunk in 1..=text.len() {
                    let mut state = contract.new_state();
                    let mut output = Vec::new();
                    for bytes in text.as_bytes().chunks(chunk) {
                        output.extend_from_slice(
                            &state.step(bytes, BytePieceKind::Text, 4096).unwrap(),
                        );
                        assert!(expected.as_bytes().starts_with(&output));
                    }
                    output.extend(state.finish(4096).unwrap());
                    assert_eq!(output, expected.as_bytes(), "{stages}, {text}, {chunk}");
                }
            }
        }
        let oversized = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":"x","start":0,"stop":5*1024*1024}]}),
            &[],
        );
        let message = format!(
            "{:#}",
            ByteStreamContract::resolve(&oversized, SpecialTokenHandling::Skip)
                .err()
                .unwrap()
        );
        assert!(
            message.contains("4 MiB") && message.contains("Strip stop"),
            "{message}"
        );
    }

    #[test]
    fn trailing_transforms_preserve_partial_unicode_and_account_for_a_full_window() {
        let tokenizer = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":"é","start":0,"stop":1}]}),
            &[],
        );
        let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        assert_eq!(
            &*state.step(b"abc\xc3", BytePieceKind::Text, 4096).unwrap(),
            b"abc"
        );
        assert!(state.has_pending_prefix());
        assert_eq!(state.provisional_tail(4096).unwrap(), b"\xc3");
        assert_eq!(state.clone().finish(4096).unwrap(), b"\xc3");
        assert!(state.suffix_continuations().contains(&vec![0xa9]));
        assert!(
            state
                .step(b"\xa9", BytePieceKind::Text, 4096)
                .unwrap()
                .is_empty()
        );
        assert!(!state.has_pending_prefix());
        assert!(
            state
                .step(b"\xc3", BytePieceKind::Text, 4096)
                .unwrap()
                .is_empty()
        );
        let mut completion = state.clone();
        assert_eq!(
            &*completion.step(&[0xa9], BytePieceKind::Text, 4096).unwrap(),
            "é".as_bytes()
        );
        assert!(completion.finish(4096).unwrap().is_empty());
        assert!(
            state
                .check_buffer(2)
                .unwrap_err()
                .is::<ByteStreamBufferExceeded>()
        );
        assert_eq!(
            &*state.step(b"\xa9", BytePieceKind::Text, 4096).unwrap(),
            "é".as_bytes()
        );
        assert!(state.finish(4096).unwrap().is_empty());
    }

    #[test]
    fn byte_stream_contract_rejects_unresolved_chunk_local_stages_with_paths() {
        for decoder in [
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Strip","content":" ","start":1,"stop":0}]}),
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"x+"},"content":"y"}]}),
        ] {
            let tokenizer = tokenizer(decoder, &[]);
            let error = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                .err()
                .unwrap();
            let message = format!("{error:#}");
            assert!(
                message.contains("tokenizer.decoder.decoders[")
                    && message.contains("streaming support"),
                "{message}"
            );
        }
    }
    #[test]
    fn fused_literal_replace_matches_tokenizer_decoder_at_every_byte_split() {
        for (pattern, content, text) in [
            ("aa", "X", "aaaaa"),
            ("aba", "$1", "abababa"),
            ("é終", "Y", "aé終é"),
            ("x", "", "xaxx"),
            ("END", "end", "EN"),
        ] {
            let decoder = json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":pattern},"content":content}]});
            let tokenizer = self::tokenizer(decoder, &[]);
            let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                .unwrap()
                .unwrap();
            let expected = tokenizer
                .inner()
                .get_decoder()
                .unwrap()
                .decode(vec![text.to_owned()])
                .unwrap();
            for split in 0..=text.len() {
                let mut state = contract.new_state();
                let mut output = state
                    .step(
                        &text.as_bytes()[..split],
                        BytePieceKind::FallbackBytes,
                        4096,
                    )
                    .unwrap()
                    .into_owned();
                output.extend_from_slice(
                    &state
                        .step(
                            &text.as_bytes()[split..],
                            BytePieceKind::FallbackBytes,
                            4096,
                        )
                        .unwrap(),
                );
                output.extend(state.finish(4096).unwrap());
                assert_eq!(output, expected.as_bytes(), "{pattern:?}, split={split}");
            }
        }
    }
    #[test]
    fn literal_replace_composes_in_order_and_rejects_expansion_before_mutation() {
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"xx"},{"type":"Replace","pattern":{"String":"xx"},"content":"END"},{"type":"Strip","content":"D","start":0,"stop":1}]}),
            &[],
        );
        let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        assert!(
            state
                .step(b"a", BytePieceKind::Text, 4096)
                .unwrap()
                .is_empty()
        );
        let mut output = state
            .step(b"b", BytePieceKind::Text, 4096)
            .unwrap()
            .into_owned();
        output.extend(state.finish(4096).unwrap());
        assert_eq!(output, b"EN");
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"x"},"content":"12345678"}]}),
            &[],
        );
        let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        let original = state.clone();
        assert!(
            state
                .step(b"x", BytePieceKind::Text, 7)
                .unwrap_err()
                .to_string()
                .contains("expands past")
        );
        assert!(state == original);
        assert_eq!(
            &*state.step(b"x", BytePieceKind::Text, 8).unwrap(),
            b"12345678"
        );
    }

    #[test]
    fn literal_stream_preserves_canonical_byte_groups_and_special_boundaries() {
        for byte_level in [false, true] {
            let byte_decoder = if byte_level {
                json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})
            } else {
                json!({"type":"ByteFallback"})
            };
            let overrides = if byte_level {
                [(4, "Ã"), (5, "©"), (6, "ÿ"), (7, "Z")]
            } else {
                [(4, "<0xC3>"), (5, "<0xA9>"), (6, "<0xFF>"), (7, "Z")]
            };
            let tokenizer = self::tokenizer(
                json!({"type":"Sequence","decoders":[byte_decoder,{"type":"Fuse"},{"type":"Replace","pattern":{"String":"�"},"content":"!"}]}),
                &overrides,
            );
            for policy in [SpecialTokenHandling::Skip, SpecialTokenHandling::Preserve] {
                let contract = ByteStreamContract::resolve(&tokenizer, policy)
                    .unwrap()
                    .unwrap();
                for ids in [
                    vec![4],
                    vec![4, 5],
                    vec![4, 5, 6],
                    vec![4, 5, 6, 7],
                    vec![4, 3, 5],
                    vec![4, 5, 3, 6],
                    vec![4, 7, 5],
                ] {
                    let expected = if policy == SpecialTokenHandling::Skip {
                        tokenizer.decode(&ids).unwrap()
                    } else {
                        tokenizer.decode_with_special_tokens(&ids).unwrap()
                    };
                    let mut state = contract.new_state();
                    let mut output = Vec::new();
                    for &id in &ids {
                        output.extend_from_slice(
                            &state
                                .step(
                                    &contract.pieces[id as usize],
                                    contract.kinds[id as usize],
                                    4096,
                                )
                                .unwrap(),
                        );
                    }
                    output.extend(state.finish(4096).unwrap());
                    assert_eq!(
                        output,
                        expected.as_bytes(),
                        "bytelevel={byte_level} ids={ids:?} policy={policy:?}"
                    );
                }
            }
        }
    }
    #[test]
    fn replacement_second_stage_failure_preserves_the_entire_fork() {
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"x"},{"type":"Replace","pattern":{"String":"x"},"content":"12345678"}]}),
            &[],
        );
        let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        state.step(b"a", BytePieceKind::Text, 4096).unwrap();
        let before = state.clone();
        assert!(state.step(b"b", BytePieceKind::Text, 7).is_err());
        assert!(state == before);
        assert_eq!(
            &*state.step(b"b", BytePieceKind::Text, 8).unwrap(),
            b"12345678"
        );
    }

    #[test]
    fn literal_work_budget_counts_intermediate_expansion_before_later_deletion() {
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"Replace","pattern":{"String":"a"},"content":"b".repeat(2048)},{"type":"Replace","pattern":{"String":"b"},"content":""}]}),
            &[],
        );
        let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        let before = state.clone();
        let mut work = StreamWork::new(10_000);
        let error = state
            .step_with_work(b"a", BytePieceKind::Text, 4096, &mut work)
            .unwrap_err();
        assert!(error.is::<StreamWorkExceeded>(), "{error:#}");
        assert!(state == before);
        assert!(
            state
                .step_with_work(
                    b"a",
                    BytePieceKind::Text,
                    4096,
                    &mut StreamWork::new(100_000)
                )
                .unwrap()
                .is_empty()
        );
    }
    #[test]
    fn literal_spec_preflight_bounds_each_stage_and_composed_borrowed_sizes() {
        let make = |contents: &[usize]| {
            let mut stages = vec![json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
            stages.extend(contents.iter().map(
                |n| json!({"type":"Replace","pattern":{"String":"a"},"content":"b".repeat(*n)}),
            ));
            self::tokenizer(json!({"type":"Sequence","decoders":stages}), &[])
        };
        let valid = make(&[1024, 1024]);
        validate_literal_sizes(&valid).unwrap();
        let single = make(&[4 * 1024 * 1024]);
        let error = validate_literal_sizes(&single).unwrap_err();
        assert!(format!("{error:#}").contains("tokenizer.decoder.decoders[2]"));
        let composed = make(&[3 * 1024 * 1024, 2 * 1024 * 1024]);
        let error = validate_literal_sizes(&composed).unwrap_err();
        let text = format!("{error:#}");
        assert!(
            text.contains("tokenizer.decoder.decoders[3]") && text.contains("remaining"),
            "{text}"
        );
    }
    #[test]
    fn oversized_identity_and_transformed_deltas_keep_typed_buffer_rejection() {
        for transforms in [
            vec![],
            vec![StreamTransformState::Trailing {
                character: 'x',
                count: NonZeroUsize::new(1).unwrap(),
                held: VecDeque::new(),
            }],
        ] {
            let mut state = ByteStreamState {
                boundary: None,
                transforms,
                intermediate_limit: None,
            };
            let before = state.clone();
            let error = state.step(b"1234", BytePieceKind::Text, 3).unwrap_err();
            let exceeded = error.downcast_ref::<ByteStreamBufferExceeded>().expect(
                "candidate-size failure must remain distinguishable from internal/work failures",
            );
            assert_eq!((exceeded.retained, exceeded.limit), (4, 3));
            assert!(state == before, "rejected delta mutated decoder state");
        }
    }
    #[test]
    fn literal_workspace_admission_enforces_actual_shared_process_quota_and_publisher_clone_lifetime()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor as _, ProcessMemoryLimits,
            ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 32 * 1024 * 1024,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            128 * 1024 * 1024,
            0,
        )));
        let scope = crate::ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"a"},"content":"b"}]}),
            &[],
        );
        let options = crate::GenerateOptions {
            max_constraint_bytes: 32,
            ..Default::default()
        };
        let blocker =
            scope.allocate::<u8>(16 * 1024 * 1024, crate::ProcessorAllocationRole::Scratch)?;
        let before = books.used(Tier::Host);
        let capacity = manager.process_used(Tier::Host);
        let error = reserve_workspace(&tokenizer, &options, &scope)
            .err()
            .context(
                "workspace should be denied by process capacity despite remaining authority budget",
            )?;
        assert!(
            format!("{error:#}").contains("bounded contextual literal decoder"),
            "{error:#}"
        );
        assert_eq!(
            books.used(Tier::Host),
            before,
            "denied process admission must roll back authority grant"
        );
        assert_eq!(manager.process_used(Tier::Host), capacity);
        drop(blocker);
        let workspace = reserve_workspace(&tokenizer, &options, &scope)?
            .context("literal fixture must reserve its actual workspace")?;
        let bytes = workspace.bytes();
        assert!(bytes > 24 * 1024 * 1024);
        assert_eq!(books.used(Tier::Host), bytes);
        assert_eq!(manager.process_used(Tier::Host), bytes);
        drop(workspace);
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer, &options, &scope, None,
        )?
        .context("literal fixture needs its admitted publication preparation")?;
        let mut decoder = crate::tokenization::TokenTextDecoder::with_preserved_tokens(
            &Default::default(),
            &scope,
        );
        decoder.bind_preparation(preparation);
        let retained = decoder.try_clone()?;
        drop(decoder);
        drop(scope);
        drop(tokenizer);
        assert!(
            manager.process_used(Tier::Host) > bytes,
            "publisher fork retains the old catalogue envelope plus a genuinely distinct admitted mutable workspace"
        );
        drop(retained);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn plain_fused_sparse_utf8_literal_and_empty_replace_match_independent_tokenizer()
    -> anyhow::Result<()> {
        let seed = crate::tokenization::sparse_inventory_tests::fixture(false);
        for (pattern, content) in [("ab", "7"), ("", "|")] {
            let mut value = serde_json::to_value(seed.inner())?;
            let vocab = value["model"]["vocab"].as_object_mut().unwrap();
            vocab.remove("z");
            vocab.insert("<0xC3>".into(), json!(40));
            vocab.remove("c");
            vocab.insert("é😀".into(), json!(2));
            value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"Fuse"},
                {"type":"Replace","pattern":{"String":pattern},"content":content}]});
            let bytes = serde_json::to_vec(&value)?;
            let tokenizer =
                Tokenizer::from_json_bytes(&bytes, "generic sparse fused UTF8 fixture")?;
            let independent = upstream_tokenizers::Tokenizer::from_bytes(&bytes)
                .map_err(anyhow::Error::from_boxed)?;
            assert!(ByteStreamContract::requests_literal_stream(&tokenizer)?);
            let contract=ByteStreamContract::resolve_output(&tokenizer,&Default::default())?
                .context("explicit Fuse literal stream must be admitted without inventing a byte decoder")?;
            assert_eq!(contract.pieces.inventory().ids(), &[0, 1, 2, 3, 4, 12, 40]);
            assert_eq!(
                contract.pieces.get(40).unwrap(),
                b"<0xC3>",
                "hex spelling remains UTF8 text without ByteFallback"
            );
            assert!(matches!(contract.kinds[40], BytePieceKind::Text));
            assert!(contract.pieces.get(5).is_none());
            for ids in [vec![4, 4], vec![1, 12], vec![4, 1, 12, 2, 40, 4]] {
                let expected = independent
                    .decode(&ids, true)
                    .map_err(anyhow::Error::from_boxed)?;
                let mut state = contract.new_state();
                let mut output = Vec::new();
                for id in ids.iter().copied() {
                    output.extend_from_slice(
                        state
                            .step(
                                &contract.pieces[id as usize],
                                contract.kinds[id as usize],
                                4096,
                            )?
                            .as_ref(),
                    );
                }
                output.extend(state.finish(4096)?);
                assert_eq!(
                    output,
                    expected.as_bytes(),
                    "pattern={pattern:?}, ids={ids:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fused_empty_replace_matches_canonical_unicode_boundaries_at_every_split() {
        for content in ["", "|", "é😀", "$1"] {
            for text in ["", "a", "é😀", "aé😀z", "xxx"] {
                let tokenizer = self::tokenizer(
                    json!({"type":"Sequence","decoders":[
                        {"type":"ByteFallback"},{"type":"Fuse"},
                        {"type":"Replace","pattern":{"String":""},"content":content}
                    ]}),
                    &[],
                );
                assert!(ByteStreamContract::requests_literal_stream(&tokenizer).unwrap());
                let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                    .unwrap()
                    .unwrap();
                let expected = tokenizer
                    .inner()
                    .get_decoder()
                    .unwrap()
                    .decode(vec![text.into()])
                    .unwrap();
                for split in 0..=text.len() {
                    let mut state = contract.new_state();
                    let mut output = Vec::new();
                    for chunk in [&text.as_bytes()[..split], &text.as_bytes()[split..]] {
                        output.extend_from_slice(
                            &state
                                .step(chunk, BytePieceKind::FallbackBytes, 4096)
                                .unwrap(),
                        );
                        assert!(expected.as_bytes().starts_with(&output));
                    }
                    output.extend(state.finish(4096).unwrap());
                    assert_eq!(
                        output,
                        expected.as_bytes(),
                        "text={text:?} content={content:?} split={split}"
                    );
                    assert!(
                        state.finish(4096).unwrap().is_empty(),
                        "EOF cannot insert another zero-width boundary"
                    );
                }
                if !text.is_empty() && content == "|" {
                    let explicit = format!(
                        "|{}",
                        text.chars().map(|c| format!("{c}|")).collect::<String>()
                    );
                    assert_eq!(
                        expected, explicit,
                        "oracle must distinguish scalars from UTF8 bytes"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_replace_preserves_canonical_fallback_special_and_empty_token_groups() {
        for byte_level in [false, true] {
            let byte = if byte_level {
                json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})
            } else {
                json!({"type":"ByteFallback"})
            };
            let overrides = if byte_level {
                [(4, "Ã"), (5, "©"), (6, "ÿ"), (22, "")]
            } else {
                [(4, "<0xC3>"), (5, "<0xA9>"), (6, "<0xFF>"), (22, "")]
            };
            let tokenizer = self::tokenizer(
                json!({"type":"Sequence","decoders":[byte,{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"|"}]}),
                &overrides,
            );
            for policy in [SpecialTokenHandling::Skip, SpecialTokenHandling::Preserve] {
                for ids in [
                    vec![],
                    vec![22],
                    vec![3],
                    vec![4],
                    vec![4, 5],
                    vec![4, 5, 6],
                    vec![4, 3, 5],
                    vec![22, 4, 22, 5],
                ] {
                    let actual = matches_decoding(&tokenizer, policy, &ids);
                    let expected = match policy {
                        SpecialTokenHandling::Skip => tokenizer.decode(&ids),
                        SpecialTokenHandling::Preserve => {
                            tokenizer.decode_with_special_tokens(&ids)
                        }
                    }
                    .unwrap();
                    assert_eq!(
                        actual,
                        expected.as_bytes(),
                        "bytelevel={byte_level} ids={ids:?} policy={policy:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_replace_composition_obeys_scalar_order_and_strip_empty_streams() {
        let all = &["", "xx", "xéx", "abé😀", "ééx"][..];
        // tokenizers 0.23.2 Strip indexes backwards without checking the input
        // length, then slices start_cut..stop_cut. Its canonical oracle is
        // defined here only when stop <= scalar length and the cuts do not
        // overlap. Initial-only Strip is defined even for empty/fully cut input.
        for (stages, texts) in [
            (
                json!([{"type":"Replace","pattern":{"String":""},"content":"|"},{"type":"Replace","pattern":{"String":""},"content":"!"}]),
                all,
            ),
            (
                json!([{"type":"Replace","pattern":{"String":""},"content":"|"},{"type":"Replace","pattern":{"String":"|é|"},"content":"X"}]),
                all,
            ),
            (
                json!([{"type":"Replace","pattern":{"String":"ab"},"content":"é"},{"type":"Replace","pattern":{"String":""},"content":"|"}]),
                all,
            ),
            (
                json!([{"type":"Strip","content":"x","start":2,"stop":0},{"type":"Replace","pattern":{"String":""},"content":"|"}]),
                all,
            ),
            (
                json!([{"type":"Strip","content":"x","start":0,"stop":1},{"type":"Replace","pattern":{"String":""},"content":"|"}]),
                &["x", "ax", "axx", "éx", "abé😀x"][..],
            ),
            (
                json!([{"type":"Strip","content":"x","start":1,"stop":1},{"type":"Replace","pattern":{"String":""},"content":"|"}]),
                &["xx", "xéx", "xabx", "x😀x", "axa"][..],
            ),
            (
                json!([{"type":"Replace","pattern":{"String":""},"content":"é"},{"type":"Strip","content":"é","start":1,"stop":1}]),
                &["x", "xx", "xéx", "abé😀", "ééx"][..],
            ),
        ] {
            let mut decoders = vec![json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
            decoders.extend(stages.as_array().unwrap().iter().cloned());
            let tokenizer = self::tokenizer(json!({"type":"Sequence","decoders":decoders}), &[]);
            let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                .unwrap()
                .unwrap();
            for &text in texts {
                let expected = tokenizer
                    .inner()
                    .get_decoder()
                    .unwrap()
                    .decode(vec![text.into()])
                    .unwrap();
                // Ordinary complete-scalar deltas exercise the live insertion
                // state, rather than delaying every input until fallback EOF.
                let mut state = contract.new_state();
                let mut output = Vec::new();
                for scalar in text.chars() {
                    let mut encoded = [0; 4];
                    output.extend_from_slice(
                        &state
                            .step(
                                scalar.encode_utf8(&mut encoded).as_bytes(),
                                BytePieceKind::Text,
                                4096,
                            )
                            .unwrap(),
                    );
                    assert!(
                        expected.as_bytes().starts_with(&output),
                        "{stages} {text:?}"
                    );
                }
                output.extend(state.finish(4096).unwrap());
                assert_eq!(output, expected.as_bytes(), "{stages} {text:?}");
            }
        }
        // Empty/overlapping two-sided Strip has no canonical oracle in this
        // tokenizers revision: it can panic on subtraction or reversed slices.
        // Keep independent nxrt safety/semantic expectations instead of calling
        // that oracle, catching its panic and skipping genuine mismatches.
        for (stages, cases) in [
            (
                json!([{"type":"Strip","content":"x","start":2,"stop":2},{"type":"Replace","pattern":{"String":""},"content":"|"}]),
                &[
                    ("", ""),
                    ("x", ""),
                    ("xx", ""),
                    ("xxx", ""),
                    ("xxxx", ""),
                    ("xxxxx", "|x|"),
                    ("xéx", "|é|"),
                    ("xxéxx", "|é|"),
                    ("xxéxxx", "|é|x|"),
                ][..],
            ),
            (
                json!([{"type":"Replace","pattern":{"String":""},"content":"é"},{"type":"Strip","content":"é","start":1,"stop":1}]),
                &[("", ""), ("x", "x"), ("é", "é"), ("😀", "😀")][..],
            ),
        ] {
            let mut decoders = vec![json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
            decoders.extend(stages.as_array().unwrap().iter().cloned());
            let tokenizer = self::tokenizer(json!({"type":"Sequence","decoders":decoders}), &[]);
            let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                .unwrap()
                .unwrap();
            for &(text, expected) in cases {
                for fallback in [false, true] {
                    let mut state = contract.new_state();
                    let mut output = Vec::new();
                    if fallback {
                        for byte in text.as_bytes() {
                            output.extend_from_slice(
                                &state
                                    .step(&[*byte], BytePieceKind::FallbackBytes, 4096)
                                    .unwrap(),
                            );
                            assert!(
                                expected.as_bytes().starts_with(&output),
                                "bounded nxrt contract {stages} {text:?}"
                            );
                        }
                    } else {
                        for scalar in text.chars() {
                            let mut encoded = [0; 4];
                            output.extend_from_slice(
                                &state
                                    .step(
                                        scalar.encode_utf8(&mut encoded).as_bytes(),
                                        BytePieceKind::Text,
                                        4096,
                                    )
                                    .unwrap(),
                            );
                            assert!(
                                expected.as_bytes().starts_with(&output),
                                "bounded nxrt contract {stages} {text:?}"
                            );
                        }
                    }
                    output.extend(state.finish(4096).unwrap());
                    assert_eq!(
                        output,
                        expected.as_bytes(),
                        "independent nxrt contract {stages} {text:?} fallback={fallback}"
                    );
                    assert!(state.finish(4096).unwrap().is_empty());
                }
            }
        }
    }

    #[test]
    fn empty_replace_rejection_preserves_initial_boundary_and_charges_intermediate_expansion() {
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"xx"},{"type":"Replace","pattern":{"String":"x"},"content":""}]}),
            &[],
        );
        let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        let before = state.clone();
        let error = state.step(b"a", BytePieceKind::Text, 4).unwrap_err();
        assert!(error.is::<ByteStreamBufferExceeded>(), "{error:#}");
        assert!(
            state == before,
            "failed expansion must not consume the initial boundary"
        );
        assert_eq!(&*state.step(b"a", BytePieceKind::Text, 5).unwrap(), b"a");
        let mut fresh = contract.new_state();
        let mut work = StreamWork::new(0);
        assert!(
            fresh
                .step_with_work(b"a", BytePieceKind::Text, 4096, &mut work)
                .unwrap_err()
                .is::<StreamWorkExceeded>()
        );
        assert!(fresh == before);
        let started = state.clone();
        assert!(
            started != before,
            "zero-width boundary state must participate in viability equality"
        );
        assert_eq!(&*fresh.step(b"a", BytePieceKind::Text, 5).unwrap(), b"a");
        assert!(fresh == started);
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"x".repeat(2048)},{"type":"Replace","pattern":{"String":"x"},"content":""}]}),
            &[],
        );
        let contract = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
            .unwrap()
            .unwrap();
        let mut state = contract.new_state();
        let before = state.clone();
        let error = state
            .step_with_work(
                b"a",
                BytePieceKind::Text,
                8192,
                &mut StreamWork::new(10_000),
            )
            .unwrap_err();
        assert!(error.is::<StreamWorkExceeded>(), "{error:#}");
        assert!(
            state == before,
            "intermediate expansion cannot be hidden by later deletion or consume the initial boundary"
        );
        assert_eq!(&*state.step(b"a", BytePieceKind::Text, 8192).unwrap(), b"a");
    }

    #[test]
    fn empty_replace_specification_limit_and_unresolved_regex_remain_explicit() {
        for pattern in [json!({"String":""}), json!({"Regex":"a+"})] {
            let tokenizer = self::tokenizer(
                json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":pattern,"content":"x".repeat(4*1024*1024)}]}),
                &[],
            );
            let error = ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip)
                .err()
                .expect("oversized or unproved stage must fail before allocating a plan");
            let text = format!("{error:#}");
            assert!(text.contains("tokenizer.decoder"), "{text}");
            assert!(
                text.contains("4 MiB") || text.contains("regex Replace"),
                "{text}"
            );
        }
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Replace","pattern":{"String":""},"content":"x"}]}),
            &[],
        );
        assert!(
            ByteStreamContract::resolve(&tokenizer, SpecialTokenHandling::Skip).is_err(),
            "empty insertion must not guess token-local scope without Fuse"
        );
    }
    #[test]
    fn empty_replace_workspace_enforces_process_quota_and_publisher_clone_lifetime()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor as _, ProcessMemoryLimits,
            ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 32 * 1024 * 1024,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            128 * 1024 * 1024,
            0,
        )));
        let scope = crate::ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let tokenizer = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"b"}]}),
            &[],
        );
        let options = crate::GenerateOptions {
            max_constraint_bytes: 32,
            ..Default::default()
        };
        let blocker =
            scope.allocate::<u8>(16 * 1024 * 1024, crate::ProcessorAllocationRole::Scratch)?;
        let before = books.used(Tier::Host);
        let capacity = manager.process_used(Tier::Host);
        let error = reserve_workspace(&tokenizer, &options, &scope)
            .err()
            .context(
                "workspace should be denied by process capacity despite remaining authority budget",
            )?;
        assert!(
            format!("{error:#}").contains("bounded contextual literal decoder"),
            "{error:#}"
        );
        assert_eq!(
            books.used(Tier::Host),
            before,
            "denied process admission must roll back authority grant"
        );
        assert_eq!(manager.process_used(Tier::Host), capacity);
        drop(blocker);
        let workspace = reserve_workspace(&tokenizer, &options, &scope)?
            .context("literal fixture must reserve its actual workspace")?;
        let bytes = workspace.bytes();
        assert!(bytes > 24 * 1024 * 1024);
        assert_eq!(books.used(Tier::Host), bytes);
        assert_eq!(manager.process_used(Tier::Host), bytes);
        drop(workspace);
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer, &options, &scope, None,
        )?
        .context("literal fixture needs its admitted publication preparation")?;
        let mut decoder = crate::tokenization::TokenTextDecoder::with_preserved_tokens(
            &Default::default(),
            &scope,
        );
        decoder.bind_preparation(preparation);
        let retained = decoder.try_clone()?;
        drop(decoder);
        drop(scope);
        drop(tokenizer);
        assert!(
            manager.process_used(Tier::Host) > bytes,
            "publisher fork retains the old catalogue envelope plus a genuinely distinct admitted mutable workspace"
        );
        drop(retained);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }

    #[test]
    fn shared_contract_caches_reuse_by_tokenizer_identity_and_isolate_distinct_instances()
    -> anyhow::Result<()> {
        let tok_a = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]}),
            &[],
        );
        let tok_b = self::tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]}),
            &[],
        );
        let preserved = std::collections::BTreeSet::new();
        let first = ByteStreamContract::resolve_output_shared(&tok_a, &preserved)?
            .context("expected ByteStreamContract for tok_a")?;
        let second = ByteStreamContract::resolve_output_shared(&tok_a, &preserved)?
            .context("expected cached ByteStreamContract for tok_a")?;
        assert!(Arc::ptr_eq(&first, &second));
        let other = ByteStreamContract::resolve_output_shared(&tok_b, &preserved)?
            .context("expected ByteStreamContract for tok_b")?;
        assert!(!Arc::ptr_eq(&first, &other));
        Ok(())
    }
}
