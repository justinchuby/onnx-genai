//! Decoder stages shared by ordinary, incremental and grammar decoding.
//! Standard operations use tokenizers 1.0. Replace retains the exact bounded
//! matcher inspected by request admission and cancellation.
use serde::Deserialize;
use std::sync::Arc;
use tokenizers::{
    Result,
    decoders::{
        BPEDecoder, ByteFallback, ByteLevelDecoder, CTC, Decode, Fuse, MetaspaceDecoder, Strip,
        WordPiece,
    },
    piece_normalizers::PrependScheme,
};

#[derive(Debug, Clone)]
pub enum DecodeStage {
    BPE(BPEDecoder),
    ByteLevel(ByteLevelDecoder),
    ByteFallback(ByteFallback),
    WordPiece(WordPiece),
    Metaspace(MetaspaceDecoder),
    CTC(CTC),
    Fuse(Fuse),
    Strip(Strip),
    Sequence(Vec<DecodeStage>),
    Replace(Replace),
}

#[derive(Clone, Debug, Deserialize)]
pub enum ReplacePattern {
    String(String),
    Regex(#[serde(deserialize_with = "deserialize_regex")] String),
}

// Split and Replace share the same bounded matcher in every pipeline stage.
// A legacy string uses that matcher implicitly. A canonical pattern names its
// dialect, which must not silently change when loading the tokenizer.
fn deserialize_regex<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<String, D::Error> {
    #[derive(Deserialize)]
    #[serde(
        untagged,
        expecting = "a tokenizer Regex string or an object with string fields pattern and syntax (fancy_regex)"
    )]
    enum Regex {
        Legacy(String),
        Canonical { pattern: String, syntax: String },
    }
    match Regex::deserialize(d)? {
        Regex::Legacy(pattern) => Ok(pattern),
        Regex::Canonical { pattern, syntax } if syntax == "fancy_regex" => Ok(pattern),
        Regex::Canonical { syntax, .. } => Err(serde::de::Error::custom(format!(
            "unsupported tokenizer regex syntax {syntax:?} for bounded matching; export a fancy_regex pattern or use a literal String"
        ))),
    }
}

#[derive(Clone, Debug)]
pub struct Replace {
    pattern: ReplacePattern,
    pub content: String,
    regex: Arc<fancy_regex::Regex>,
}
impl Replace {
    pub fn new(pattern: ReplacePattern, content: String) -> Result<Self> {
        let expression = match &pattern {
            ReplacePattern::Regex(text) => std::borrow::Cow::Borrowed(text.as_str()),
            ReplacePattern::String(text) => std::borrow::Cow::Owned(regex::escape(text)),
        };
        let regex = fancy_regex::Regex::new_reusable(&expression)?;
        Ok(Self {
            pattern,
            content,
            regex,
        })
    }
    pub fn pattern(&self) -> &ReplacePattern {
        &self.pattern
    }
    pub fn compiled_regex(&self) -> &Arc<fancy_regex::Regex> {
        &self.regex
    }
    pub(crate) fn apply(&self, text: String) -> Result<String> {
        // Empty token events have no match boundaries. Insert replacement
        // text literally, including '$' sequences and zero-width matches.
        if text.is_empty() {
            return Ok(text);
        }
        let mut matches = self.regex.find_iter(&text).peekable();
        if matches.peek().is_none() {
            return Ok(text);
        }
        let mut result = String::with_capacity(text.len());
        let mut start = 0;
        for m in matches {
            let m = m?;
            result.push_str(&text[start..m.start()]);
            result.push_str(&self.content);
            start = m.end();
        }
        result.push_str(&text[start..]);
        Ok(result)
    }
}

impl Decode for DecodeStage {
    fn decode_chain(&self, mut tokens: Vec<String>) -> Result<Vec<String>> {
        match self {
            Self::BPE(d) => d.decode_chain(tokens),
            Self::ByteLevel(d) => d.decode_chain(tokens),
            Self::ByteFallback(d) => d.decode_chain(tokens),
            Self::WordPiece(d) => d.decode_chain(tokens),
            Self::Metaspace(d) => d.decode_chain(tokens),
            Self::CTC(d) => d.decode_chain(tokens),
            Self::Fuse(d) => d.decode_chain(tokens),
            Self::Strip(d) => d.decode_chain(tokens),
            Self::Replace(d) => tokens.into_iter().map(|text| d.apply(text)).collect(),
            Self::Sequence(stages) => {
                for stage in stages {
                    tokens = stage.decode_chain(tokens)?;
                }
                Ok(tokens)
            }
        }
    }
}

pub(crate) fn prepend_scheme(
    scheme: Option<&str>,
    add_prefix_space: Option<bool>,
) -> Result<PrependScheme> {
    match (scheme, add_prefix_space) {
        (Some("never"), _) | (None, Some(false)) => Ok(PrependScheme::Never),
        (Some("always") | None, None | Some(true)) => Ok(PrependScheme::Always),
        (Some("first"), None | Some(true)) => Ok(PrependScheme::First),
        _ => Err(format!(
            "invalid Metaspace prepend_scheme {scheme:?} and add_prefix_space {add_prefix_space:?}; select always, first or never with a matching prefix flag"
        ).into()),
    }
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum Wire {
    BPEDecoder {
        suffix: String,
    },
    ByteLevel,
    ByteFallback,
    WordPiece {
        prefix: String,
        cleanup: bool,
    },
    Metaspace {
        replacement: char,
        prepend_scheme: Option<String>,
        add_prefix_space: Option<bool>,
    },
    #[serde(rename = "CTC")]
    Ctc {
        pad_token: String,
        word_delimiter_token: String,
        cleanup: bool,
    },
    Fuse,
    Strip {
        content: char,
        start: usize,
        stop: usize,
    },
    Sequence {
        decoders: Vec<DecodeStage>,
    },
    Replace {
        pattern: ReplacePattern,
        content: String,
    },
}

impl<'de> Deserialize<'de> for DecodeStage {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        Ok(match Wire::deserialize(d)? {
            Wire::BPEDecoder { suffix } => Self::BPE(BPEDecoder::new(suffix)),
            Wire::ByteLevel => Self::ByteLevel(ByteLevelDecoder::new()),
            Wire::ByteFallback => Self::ByteFallback(ByteFallback::new()),
            Wire::WordPiece { prefix, cleanup } => Self::WordPiece(WordPiece::new(prefix, cleanup)),
            Wire::Metaspace {
                replacement,
                prepend_scheme: scheme,
                add_prefix_space,
            } => Self::Metaspace(MetaspaceDecoder::new(
                replacement,
                prepend_scheme(scheme.as_deref(), add_prefix_space).map_err(D::Error::custom)?,
            )),
            Wire::Ctc {
                pad_token,
                word_delimiter_token,
                cleanup,
            } => Self::CTC(CTC::new(pad_token, word_delimiter_token, cleanup)),
            Wire::Fuse => Self::Fuse(Fuse::new()),
            Wire::Strip {
                content,
                start,
                stop,
            } => Self::Strip(Strip::new(content, start, stop)),
            Wire::Sequence { decoders } => Self::Sequence(decoders),
            Wire::Replace { pattern, content } => {
                Self::Replace(Replace::new(pattern, content).map_err(D::Error::custom)?)
            }
        })
    }
}
