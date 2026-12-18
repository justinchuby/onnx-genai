//! Ordered split and normalization adapters for legacy tokenizer documents.
use crate::tokenizer::decoder::{Replace, ReplacePattern, prepend_scheme};
use serde_json::Value;
use std::sync::Arc;
use tokenizers::{
    Result,
    piece_normalizers::PrependScheme,
    pipeline::{PreTokenize, PreTokenizerScratch, normalize_all},
};

#[derive(Clone)]
pub(super) struct Stages(Arc<[Stage]>);
enum Stage {
    Native(tokenizers::Tokenizer),
    Replace(Replace),
    GgufWordPiece {
        lowercase: bool,
        strip_accents: bool,
    },
    Prefix(String),
    Split(Arc<fancy_regex::Regex>, String, bool),
    PrefixSpace,
    GgufWordStart,
    ByteLevel,
    Metaspace {
        symbol: char,
        scheme: PrependScheme,
        replace: bool,
        split: bool,
    },
}

impl Stages {
    pub(super) fn validate_wordpiece(&self, has_policy: bool) -> Result<()> {
        let mut starts = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, stage)| matches!(stage, Stage::GgufWordStart));
        let valid = match starts.next() {
            Some((index, _)) => has_policy && index + 1 == self.0.len(),
            None => !has_policy,
        };
        if !valid {
            return Err("GGUF WordPiece needs both a final GgufWordStart stage and its gguf_wordpiece decoding policy; restore the complete tokenizer document".into());
        }
        Ok(())
    }

    pub fn normalizer(doc: &Value) -> Result<Self> {
        let mut steps = Vec::new();
        compile(doc, true, &mut steps)?;
        Ok(Self(steps.into()))
    }
    pub fn pre_tokenizer(piece: &Value, doc: &Value) -> Result<Self> {
        let mut steps = Vec::new();
        if !piece.is_null() {
            steps.push(match piece["type"].as_str() {
                Some("PrefixSpace") => Stage::PrefixSpace,
                Some("Metaspace") if piece["whitespace_match"] == "only_space" => Stage::Metaspace {
                    symbol: serde_json::from_value(piece["replacement"].clone())?,
                    scheme: prepend_scheme(piece["prepend"].as_str(), None)?,
                    replace: true,
                    split: false,
                },
                _ => return Err("unsupported piece_normalizer for extended tokenizer; use PrefixSpace or Metaspace with only_space whitespace matching".into()),
            });
        }
        compile(doc, false, &mut steps)?;
        Ok(Self(steps.into()))
    }
    pub fn normalize(&self, text: &str, raw: bool) -> Result<String> {
        let mut text = text.to_owned();
        for stage in self.0.iter() {
            match stage {
                Stage::Native(t) => text = normalize_all(t.get_normalizers(), &text)?.into_owned(),
                Stage::GgufWordPiece {
                    lowercase,
                    strip_accents,
                } => crate::tokenizer::gguf::vocabulary::normalize_wordpiece(
                    &mut text,
                    *lowercase,
                    *strip_accents,
                ),
                Stage::Replace(r) => text = r.apply(text)?,
                Stage::Prefix(s) if !raw && !text.is_empty() => text.insert_str(0, s),
                _ => {}
            }
        }
        Ok(text)
    }
    pub fn split(&self, text: &str, first: bool, raw: bool) -> Result<Vec<String>> {
        if raw && matches!(self.0.last(), Some(Stage::GgufWordStart)) {
            // The grammar encoder must not invent a prefix. Remember explicit
            // boundaries before WhitespaceSplit discards them. Only the first
            // piece of a run follows the space, even when punctuation splits it.
            let mut parts = Vec::new();
            for (index, word) in text.split(char::is_whitespace).enumerate() {
                if word.is_empty() {
                    continue;
                }
                let mut pieces = self.split_stages(word, first && parts.is_empty(), raw)?;
                if index != 0
                    && let Some(start) = pieces.first_mut()
                {
                    start.insert(0, '▁');
                }
                parts.extend(pieces);
            }
            return Ok(parts);
        }
        self.split_stages(text, first, raw)
    }

    fn split_stages(&self, text: &str, first: bool, raw: bool) -> Result<Vec<String>> {
        let mut parts = vec![text.to_owned()];
        for stage in self.0.iter() {
            let mut next = Vec::new();
            for (index, mut part) in parts.into_iter().enumerate() {
                match stage {
                    Stage::Native(t) => {
                        let mut spans = Vec::new();
                        t.get_pre_tokenizer().pre_tokenize(
                            &part,
                            &mut PreTokenizerScratch::default(),
                            &mut spans,
                        )?;
                        next.extend(
                            spans
                                .into_iter()
                                .map(|s| part[s.start as usize..s.end as usize].to_owned()),
                        );
                    }
                    Stage::GgufWordStart => {
                        // A literal U+2581 in the input is still part of the word.
                        if !raw {
                            part.insert(0, '▁');
                        }
                        next.push(part);
                    }
                    Stage::PrefixSpace => {
                        if !raw && !part.starts_with(' ') {
                            part.insert(0, ' ');
                        }
                        next.push(part);
                    }
                    Stage::ByteLevel => {
                        next.push(
                            part.bytes()
                                .map(crate::tokenizer::alphabet_symbol)
                                .collect(),
                        );
                    }
                    Stage::Metaspace {
                        symbol,
                        scheme,
                        replace,
                        split,
                    } => {
                        let marker = symbol.to_string();
                        if *replace {
                            part = part.replace(' ', &marker);
                        }
                        let prepend = match scheme {
                            PrependScheme::First => first && index == 0,
                            PrependScheme::Always => true,
                            _ => false,
                        };
                        if !raw && prepend && !part.starts_with(*symbol) {
                            part.insert(0, *symbol);
                        }
                        if *split {
                            let mut start = 0;
                            for (at, _) in part.match_indices(*symbol) {
                                if start < at {
                                    next.push(part[start..at].to_owned());
                                }
                                start = at;
                            }
                            next.push(part[start..].to_owned());
                        } else {
                            next.push(part);
                        }
                    }
                    Stage::Split(regex, behavior, invert) => {
                        split_regex(&part, regex, behavior, *invert, &mut next)?
                    }
                    _ => unreachable!(),
                }
            }
            parts = next;
        }
        Ok(parts)
    }
}
fn compile(doc: &Value, normalizer: bool, out: &mut Vec<Stage>) -> Result<()> {
    if doc.is_null() {
        return Ok(());
    }
    let stage = match (normalizer, doc["type"].as_str()) {
        (_, Some("Sequence")) => {
            let key = if normalizer {
                "normalizers"
            } else {
                "pretokenizers"
            };
            for child in doc[key]
                .as_array()
                .ok_or("missing tokenizer Sequence stages")?
            {
                compile(child, normalizer, out)?;
            }
            return Ok(());
        }
        (true, Some("GgufWordPieceNormalizer")) => Stage::GgufWordPiece {
            lowercase: doc["lowercase"]
                .as_bool()
                .ok_or("GgufWordPieceNormalizer requires a boolean lowercase setting")?,
            strip_accents: doc["strip_accents"]
                .as_bool()
                .ok_or("GgufWordPieceNormalizer requires a boolean strip_accents setting")?,
        },
        (true, Some("Prepend")) => Stage::Prefix(serde_json::from_value(doc["prepend"].clone())?),
        (true, Some("Replace")) => Stage::Replace(Replace::new(
            serde_json::from_value(doc["pattern"].clone())?,
            serde_json::from_value(doc["content"].clone())?,
        )?),
        (false, Some("GgufWordStart")) => Stage::GgufWordStart,
        (false, Some("ByteLevel")) => {
            let prefix = doc["add_prefix_space"] != false;
            if prefix {
                out.push(Stage::PrefixSpace);
            }
            if doc["use_regex"] != false {
                let gpt = serde_json::json!({"type":"Split","pattern":{"Regex":bitcannon::regexes::GPT2},"behavior":"Isolated","invert":false});
                compile(&gpt, false, out)?;
            }
            Stage::ByteLevel
        }
        (false, Some("Metaspace")) => Stage::Metaspace {
            symbol: serde_json::from_value(doc["replacement"].clone())?,
            scheme: prepend_scheme(
                doc["prepend_scheme"].as_str(),
                doc["add_prefix_space"].as_bool(),
            )?,
            replace: doc["replace_space"] != false,
            split: doc["split"] != false,
        },
        (false, Some("Split")) if super::extended_stage(doc, true, false) => {
            let pattern: ReplacePattern = serde_json::from_value(doc["pattern"].clone())?;
            let regex = match pattern {
                ReplacePattern::Regex(s) => s,
                ReplacePattern::String(s) => regex::escape(&s),
            };
            let behavior = doc["behavior"].as_str().ok_or("missing Split behavior")?;
            if !matches!(
                behavior,
                "Removed" | "Isolated" | "Contiguous" | "MergedWithPrevious" | "MergedWithNext"
            ) {
                return Err(format!("unknown Split behavior {behavior}").into());
            }
            Stage::Split(
                fancy_regex::Regex::new_reusable(&regex)?,
                behavior.to_owned(),
                doc["invert"] == true,
            )
        }
        _ => {
            let mut spec = super::components();
            spec[if normalizer {
                "normalizer"
            } else {
                "pre_tokenizer"
            }] = doc.clone();
            Stage::Native(tokenizers::from_str(&spec.to_string())?)
        }
    };
    out.push(stage);
    Ok(())
}
fn split_regex(
    text: &str,
    regex: &fancy_regex::Regex,
    behavior: &str,
    invert: bool,
    out: &mut Vec<String>,
) -> Result<()> {
    let mut cursor = 0;
    let mut previous = None;
    let mut emit = |part: &str, delimiter: bool| {
        if part.is_empty() {
            return;
        }
        if delimiter && behavior == "Removed" {
            return;
        }
        if previous == Some(true)
            && (behavior == "MergedWithNext" && !delimiter || behavior == "Contiguous" && delimiter)
            || previous == Some(false) && delimiter && behavior == "MergedWithPrevious"
        {
            out.last_mut().unwrap().push_str(part);
        } else {
            out.push(part.to_owned());
        }
        previous = Some(delimiter);
    };
    for hit in regex.find_iter(text) {
        let hit = hit?;
        emit(&text[cursor..hit.start()], invert);
        emit(hit.as_str(), !invert);
        cursor = hit.end();
    }
    emit(&text[cursor..], invert);
    Ok(())
}
