//! GGUF can explicitly restrict added-token stripping to ASCII whitespace.
//! Ordinary added tokens retain their Unicode whitespace policy.
use serde::Deserialize;

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Whitespace {
    #[default]
    Unicode,
    Ascii,
}

#[derive(Debug, thiserror::Error)]
#[error(
    "added token ID {id} ASCII {side} failed: {source}; shorten the whitespace run or increase the tokenizer work budget"
)]
struct StripError {
    id: u32,
    side: &'static str,
    #[source]
    source: fancy_regex::Error,
}

impl Whitespace {
    pub fn left(self, text: &str, id: u32) -> tokenizers::Result<&str> {
        match self {
            Self::Unicode => Ok(text.trim_end()),
            Self::Ascii => {
                let n = scan(
                    text.as_bytes().rchunks(64).map(|bytes| bytes.iter().rev()),
                    id,
                    "lstrip",
                )?;
                Ok(&text[..text.len() - n])
            }
        }
    }
    pub fn right(self, text: &str, id: u32) -> tokenizers::Result<&str> {
        match self {
            Self::Unicode => Ok(text.trim_start()),
            Self::Ascii => {
                let n = scan(
                    text.as_bytes().chunks(64).map(|bytes| bytes.iter()),
                    id,
                    "rstrip",
                )?;
                Ok(&text[n..])
            }
        }
    }
}

fn scan<'a>(
    chunks: impl Iterator<Item = impl ExactSizeIterator<Item = &'a u8>>,
    id: u32,
    side: &'static str,
) -> tokenizers::Result<usize> {
    let mut count = 0;
    for mut chunk in chunks {
        fancy_regex::budget::charge_external_work(chunk.len()).map_err(|source| StripError {
            id,
            side,
            source,
        })?;
        let width = chunk.len();
        if let Some(n) = chunk.position(|b| !matches!(*b, b' ' | b'\t'..=b'\r')) {
            return Ok(count + n);
        }
        count += width;
    }
    Ok(count)
}
