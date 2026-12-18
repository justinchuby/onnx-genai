//! One immutable encoding authority per model. Standard programs use upstream
//! inference. Model I/O owns custom models and grammar prefix policy.
use super::TokenizationOptions;
use super::decoder::{DecodeStage, ReplacePattern};
mod extended;
mod stages;
use extended::Extended;
use serde::{Serialize, Serializer};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};
use tokenizers::{decoders::Decode, vocab::AddedToken};

#[derive(Clone)]
pub struct TokenizerProgram {
    backend: Backend,
    inventory: super::TokenIdInventory,
}
#[derive(Clone)]
enum Backend {
    Upstream(Arc<Upstream>),
    Extended(Arc<Extended>),
}

#[derive(Clone)]
struct Upstream {
    tokenizer: tokenizers::Tokenizer,
    // The engine inspects the decoder to plan incremental publication.
    decoder: Option<Arc<DecodeStage>>,
    added: ahash::AHashMap<u32, AddedToken>,
    // Keep the original component dialect for portable identity and grammar tools.
    // The model, including its vocabulary and merges, lives in the encoder alone.
    components: Value,
}

impl Serialize for TokenizerProgram {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::Error;
        match &self.backend {
            Backend::Extended(program) => program.serialize(serializer),
            Backend::Upstream(program) => {
                let json = tokenizers::to_json(&program.tokenizer).map_err(S::Error::custom)?;
                let mut canonical: Value = serde_json::from_str(&json).map_err(S::Error::custom)?;
                let mut document = program.components.clone();
                document["model"] = canonical["model"].take();
                document.serialize(serializer)
            }
        }
    }
}

// Use upstream conversion for ordinary stages and templates. This tiny
// pipeline holds no copy of the real vocabulary or merge table.
fn components() -> Value {
    serde_json::json!({"version":"1.0","model":{"type":"WordLevel","vocab":{"?":0},"unk_token":"?"}})
}

// Upstream's packed models index by numeric ID. Reject gaps and aliases
// before invoking a dense builder, including u32::MAX input-only IDs.
fn dense_model(model: &Value) -> bool {
    match model["type"].as_str() {
        Some("Unigram") | None if model["vocab"].is_array() => true,
        Some("WordLevel" | "WordPiece" | "BPE") | None => {
            let Some(vocab) = model["vocab"].as_object() else {
                return false;
            };
            let mut seen = vec![false; vocab.len()];
            vocab.values().all(|id| {
                let Some(index) = id.as_u64().and_then(|n| usize::try_from(n).ok()) else {
                    return false;
                };
                seen.get_mut(index)
                    .is_some_and(|slot| !std::mem::replace(slot, true))
            })
        }
        _ => false,
    }
}

fn extended_stage(stage: &Value, legacy: bool, raw_grammar: bool) -> bool {
    // The grammar encoder must be able to turn off every automatic prefix.
    // Request-controlled regular expressions also require the loaded program's
    // budget and cancellation hooks. Recompiling a second matcher is unsafe.
    match stage["type"].as_str() {
        Some("Prepend") => legacy && raw_grammar,
        Some("ByteLevel") => raw_grammar && stage["add_prefix_space"] != false,
        Some("Metaspace") => {
            stage["replace_space"] == false || (raw_grammar && stage["prepend_scheme"] != "never")
        }
        // The legacy engine treats an empty literal as a zero-width match.
        Some("Replace" | "Split") if legacy && stage["pattern"]["String"] == "" => true,
        Some("Replace") => stage["pattern"].get("Regex").is_some(),
        Some("Split") => {
            use bitcannon::regexes::{CL100K, GPT2, KIMI_K2, O200K, TEKKEN};
            // Only native isolated scans avoid the system regex engine.
            stage["pattern"].get("Regex").is_some_and(|regex| {
                stage["behavior"] != "Isolated"
                    || stage["invert"] != false
                    || !matches!(
                        // Legacy documents store a string. The 2.0 format
                        // wraps it with the syntax in a pattern object.
                        regex.as_str().or_else(|| regex["pattern"].as_str()),
                        Some(GPT2 | CL100K | O200K | TEKKEN | KIMI_K2)
                    )
            })
        }
        Some("Sequence") => ["normalizers", "pretokenizers"].iter().any(|key| {
            stage[*key].as_array().is_some_and(|items| {
                items.iter().any(|s| {
                    (*key == "pretokenizers" && s["type"] == "Sequence")
                        || extended_stage(s, legacy, raw_grammar)
                })
            })
        }),
        _ => false,
    }
}

fn incomplete_byte_fallback(model: &Value) -> bool {
    // Unigram performs its own per-word fallback when a row is absent.
    if model["byte_fallback"] != true || !model["vocab"].is_object() {
        return false;
    }
    let vocab = &model["vocab"];
    let affixed = ["continuing_subword_prefix", "end_of_word_suffix"]
        .iter()
        .any(|key| model[*key].as_str().is_some_and(|s| !s.is_empty()));
    (0..=255u8).any(|b| {
        vocab.get(format!("<0x{b:02X}>")).is_none()
            && (affixed || !b.is_ascii() || vocab.get(char::from(b).to_string()).is_none())
    })
}

fn requires_extended(doc: &Value) -> bool {
    !dense_model(&doc["model"])
        || incomplete_byte_fallback(&doc["model"])
        || doc["model"]["dropout"]
            .as_f64()
            .is_some_and(|value| value != 0.)
        || doc["added_tokens"]
            .as_array()
            .is_some_and(|tokens| tokens.iter().any(|t| t.get("strip_whitespace").is_some()))
}

pub enum Encoding {
    Upstream(tokenizers::Encoding),
    Extended {
        ids: Vec<u32>,
        types: Vec<i64>,
        mask: Vec<i64>,
    },
}
impl Encoding {
    pub fn get_ids(&self) -> &[u32] {
        match self {
            Self::Upstream(e) => e.ids(),
            Self::Extended { ids, .. } => ids,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.get_ids().is_empty()
    }
    pub fn attention_mask(&self) -> Vec<i64> {
        match self {
            Self::Upstream(e) => e.attention_mask().map_or_else(
                || vec![1; e.len()],
                |m| m.iter().copied().map(i64::from).collect(),
            ),
            Self::Extended { mask, .. } => mask.clone(),
        }
    }
    pub fn type_ids(&self) -> Vec<i64> {
        match self {
            Self::Upstream(e) => e.type_ids().map_or_else(
                || vec![0; e.len()],
                |m| m.iter().copied().map(i64::from).collect(),
            ),
            Self::Extended { types, .. } => types.clone(),
        }
    }
}

// Only adapt the decoder view, leaving the document used for export intact.
fn adapt_decoder(stage: &mut Value) -> tokenizers::Result<()> {
    match stage["type"].as_str() {
        Some("Replace") if stage["pattern"]["Regex"].is_object() => {
            let regex = &mut stage["pattern"]["Regex"];
            if regex["syntax"] != "fancy_regex" {
                return Err("tokenizer.decoder Replace needs fancy_regex syntax for bounded matching; export a compatible pattern or use a literal String".into());
            }
            *regex = regex["pattern"].take();
        }
        Some("Sequence") => {
            if let Some(children) = stage["decoders"].as_array_mut() {
                for child in children {
                    adapt_decoder(child)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

impl TokenizerProgram {
    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> tokenizers::Result<Self> {
        let source = bytes.as_ref();
        let mut doc: Value = serde_json::from_slice(source)?;
        if !doc.is_object() || !doc["model"].is_object() {
            return Err("expected a tokenizer JSON object with a model object; supply a complete tokenizer.json".into());
        }
        // Load the decoder exactly once. Streaming, whole-output decoding and
        // regex limits must see the same Replace program, including empty literals.
        let mut decoder = doc["decoder"].clone();
        if doc["version"] == "2.0" {
            adapt_decoder(&mut decoder)?;
        }
        let decoder: Option<DecodeStage> = serde_json::from_value(decoder)?;
        let facts = byte_decoder_info(decoder.as_ref());
        // Only byte grammars need a prefix-free encoder. A plain Metaspace
        // tokenizer can keep the upstream immutable prefix stage.
        if requires_extended(&doc)
            || ["normalizer", "pre_tokenizer"].iter().any(|key| {
                extended_stage(
                    &doc[*key],
                    doc["version"] != "2.0",
                    facts.byte_level || facts.byte_fallback,
                )
            })
        {
            return Self::extended(source, doc, decoder);
        }
        let model = doc["model"].take();
        let mut input = doc.clone();
        input["model"] = model;
        input["decoder"] = Value::Null;
        use tokenizers::ConvertError;
        match tokenizers::canonicalize_value(&mut input) {
            Ok(()) => {}
            // These are valid legacy pipelines that cannot be lowered to
            // the 1.x packed layout. Other errors still reject the document.
            Err(
                ConvertError::ByteLevelOnNonBpeModel { .. }
                | ConvertError::ByteLevelNotLast { .. }
                | ConvertError::ByteLevelAddPrefixSpace
                | ConvertError::MetaspaceDropWhitespaceNoSplit
                | ConvertError::MetaspaceDropWhitespaceScheme { .. },
            ) => {
                drop(input);
                return Self::extended(source, serde_json::from_slice(source)?, decoder);
            }
            Err(error) => return Err(error.into()),
        }
        // 1.0 stores segment IDs as u8 and narrows template IDs unchecked.
        // Check the flattened template so legacy and canonical pieces agree.
        if let Some(id) = ["single", "pair"]
            .into_iter()
            .filter_map(|key| input["post_processor"][key].as_array())
            .flatten()
            .filter_map(|piece| piece.get("type_id"))
            .chain(input["padding"].get("pad_type_id"))
            .find(|id| !matches!(id.as_u64(), Some(0..=255)))
        {
            if doc["version"] == "2.0" {
                return Err(format!("tokenizer type_id {id} is outside 0..=255; export a template and padding with byte-sized segment IDs or supply the legacy tokenizer JSON").into());
            }
            drop(input);
            return Self::extended(source, serde_json::from_slice(source)?, decoder);
        }
        if input["model"]["byte_level"] == true
            && input["model"]["vocab"].as_object().is_some_and(|tokens| {
                tokens.keys().any(|text| {
                    text.chars()
                        .any(|c| crate::tokenizer::alphabet_byte(c).is_none())
                })
            })
        {
            // Packing would change literal Unicode vocabulary spellings.
            drop(input);
            return Self::extended(source, serde_json::from_slice(source)?, decoder);
        }
        let canonical = serde_json::to_string(&input)?;
        drop(input);
        let tokenizer = tokenizers::from_json(&canonical)?;
        let added = tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .collect();
        let inventory =
            super::TokenIdInventory::from_ids(tokenizer.get_vocab(true).map(|(_, id)| id));
        Ok(Self {
            backend: Backend::Upstream(Arc::new(Upstream {
                tokenizer,
                decoder: decoder.map(Arc::new),
                added,
                components: doc,
            })),
            inventory,
        })
    }

    fn extended(
        source: &[u8],
        doc: Value,
        decoder: Option<DecodeStage>,
    ) -> tokenizers::Result<Self> {
        let pipeline = Extended::new(source, doc, decoder)?;
        let vocab = pipeline.get_vocab(true);
        let inventory = super::TokenIdInventory::from_ids(vocab.into_values());
        Ok(Self {
            backend: Backend::Extended(Arc::new(pipeline)),
            inventory,
        })
    }

    /// Additional identity for behavior changes that the tokenizer JSON cannot
    /// express. Unaffected programs retain their original content identity.
    pub fn semantics_revision(&self) -> Option<&'static str> {
        match &self.backend {
            Backend::Extended(program) => program.semantics_revision(),
            Backend::Upstream(_) => None,
        }
    }

    pub fn uses_upstream_encoder(&self) -> bool {
        matches!(self.backend, Backend::Upstream(_))
    }

    #[cfg(test)]
    pub(super) fn upstream(&self) -> Option<&tokenizers::Tokenizer> {
        match &self.backend {
            Backend::Upstream(p) => Some(&p.tokenizer),
            _ => None,
        }
    }

    pub fn gguf_model(&self) -> Option<&crate::GgufModel> {
        match &self.backend {
            Backend::Extended(p) => p.gguf_model(),
            _ => None,
        }
    }

    pub fn get_decoder(&self) -> Option<&DecodeStage> {
        match &self.backend {
            Backend::Upstream(p) => p.decoder.as_deref(),
            Backend::Extended(p) => p.decoder.as_ref(),
        }
    }

    pub fn get_added_tokens_decoder(&self) -> &ahash::AHashMap<u32, AddedToken> {
        match &self.backend {
            Backend::Upstream(p) => &p.added,
            Backend::Extended(p) => &p.added,
        }
    }

    pub fn is_special_token(&self, text: &str) -> bool {
        match &self.backend {
            Backend::Upstream(p) => p
                .tokenizer
                .token_to_id(text)
                .and_then(|id| p.added.get(&id))
                .is_some_and(|token| token.special),
            Backend::Extended(p) => p
                .token_to_id(text)
                .and_then(|id| p.added.get(&id))
                .is_some_and(|t| t.special),
        }
    }
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        match &self.backend {
            Backend::Upstream(p) => p.tokenizer.id_to_token(id),
            Backend::Extended(p) => p.id_to_token(id),
        }
    }
    pub fn token_to_id(&self, text: &str) -> Option<u32> {
        match &self.backend {
            Backend::Upstream(p) => p.tokenizer.token_to_id(text),
            Backend::Extended(p) => p.token_to_id(text),
        }
    }
    pub fn get_vocab_size(&self, added: bool) -> usize {
        match &self.backend {
            Backend::Upstream(p) => p.tokenizer.get_vocab_size(added),
            Backend::Extended(p) => p.get_vocab_size(added),
        }
    }
    pub fn get_vocab(&self, added: bool) -> HashMap<String, u32> {
        match &self.backend {
            Backend::Upstream(p) => p.tokenizer.get_vocab(added).collect(),
            Backend::Extended(p) => p.get_vocab(added),
        }
    }
    pub fn inventory(&self) -> &super::TokenIdInventory {
        &self.inventory
    }
    pub fn to_string(&self, pretty: bool) -> serde_json::Result<String> {
        if pretty {
            serde_json::to_string_pretty(self)
        } else {
            serde_json::to_string(self)
        }
    }

    pub fn encode(&self, text: impl AsRef<str>, add_special: bool) -> tokenizers::Result<Encoding> {
        self.encode_options(
            text.as_ref(),
            TokenizationOptions {
                add_special,
                parse_special: true,
            },
        )
    }
    pub fn encode_pair(
        &self,
        left: &str,
        right: &str,
        add_special: bool,
    ) -> tokenizers::Result<Encoding> {
        match &self.backend {
            Backend::Upstream(p) => p.encode(
                (left, right),
                TokenizationOptions {
                    add_special,
                    parse_special: true,
                },
            ),
            Backend::Extended(p) => p.encode(
                left,
                Some(right),
                TokenizationOptions {
                    add_special,
                    parse_special: true,
                },
            ),
        }
    }
    pub(super) fn encode_options(
        &self,
        text: &str,
        options: TokenizationOptions,
    ) -> tokenizers::Result<Encoding> {
        match &self.backend {
            Backend::Upstream(p) => p.encode(text, options),
            Backend::Extended(p) => p.encode(text, None, options),
        }
    }

    pub fn into_raw_encoder(mut self) -> tokenizers::Result<Self> {
        match &mut self.backend {
            Backend::Extended(program) => Arc::make_mut(program).raw = true,
            Backend::Upstream(program) => prepare_raw_upstream(program)?,
        }
        Ok(self)
    }
    /// Decoder facts needed to project byte rows for a raw grammar.
    pub fn byte_decoder_info(&self) -> ByteDecoderInfo {
        let mut info = byte_decoder_info(self.get_decoder());
        info.byte_level |= matches!(self.gguf_model(), Some(crate::GgufModel::ByteBpe(_)));
        info
    }

    fn decode_hf(&self, ids: &[u32], skip: bool) -> tokenizers::Result<String> {
        match &self.backend {
            Backend::Upstream(p) => {
                let options = tokenizers::DecodeOptions::default().with_skip_special_tokens(skip);
                let tokens = p.tokenizer.decode_tokens(ids, &options);
                match &p.decoder {
                    Some(decoder) => decoder.decode(tokens),
                    None => Ok(tokens.join(" ")),
                }
            }
            Backend::Extended(p) => p.decode(ids, skip),
        }
    }
    /// Resolve event-level decoding without rebuilding a tokenizer or vocabulary.
    pub fn token_event_decode_contract(&self) -> Option<crate::TokenEventDecodeContract<'_>> {
        match self.gguf_model()? {
            crate::GgufModel::SentencePiece(model) => crate::TokenEventDecodeContract::new(model),
            crate::GgufModel::ByteBpe(model) => crate::TokenEventDecodeContract::new(model),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> tokenizers::Result<String> {
        self.decode_with_visibility(
            ids,
            if skip_special {
                crate::SpecialTokenVisibility::Skip
            } else {
                crate::SpecialTokenVisibility::Preserve
            },
        )
    }
    pub fn decode_with_visibility(
        &self,
        ids: &[u32],
        visibility: crate::SpecialTokenVisibility<'_>,
    ) -> tokenizers::Result<String> {
        if let Some(codec) = self.token_event_decode_contract() {
            let bytes = codec
                .decode_bytes(ids, visibility)
                .map_err(tokenizers::Error::from)?;
            return Ok(match String::from_utf8(bytes) {
                Ok(text) => text,
                Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
            });
        }
        match visibility {
            crate::SpecialTokenVisibility::Skip => self.decode_hf(ids, true),
            crate::SpecialTokenVisibility::Preserve => self.decode_hf(ids, false),
            crate::SpecialTokenVisibility::Selected(preserved) => {
                let added = self;
                let visible: Vec<_> = ids
                    .iter()
                    .copied()
                    .filter(|id| {
                        preserved.contains(id)
                            || !added
                                .get_added_tokens_decoder()
                                .get(id)
                                .is_some_and(|token| added.is_special_token(&token.content))
                    })
                    .collect();
                self.decode_hf(&visible, false)
            }
        }
    }
}

impl Upstream {
    fn encode(
        &self,
        input: impl Into<tokenizers::Inputs>,
        options: TokenizationOptions,
    ) -> tokenizers::Result<Encoding> {
        let opts = tokenizers::EncodeOptions::default()
            .with_add_special_tokens(options.add_special)
            .with_encode_special_tokens(!options.parse_special);
        let rows = self.tokenizer.encode(input, &opts).wait()?;
        let count = rows.len();
        let [row] = <[_; 1]>::try_from(rows).map_err(|_| {
            format!("single tokenizer request returned {count} rows; verify its postprocessor")
        })?;
        Ok(Encoding::Upstream(row))
    }
}

// In canonical JSON, ByteLevel and Metaspace prefixes live outside
// pre_tokenizer. The 1.0 pipeline is immutable. Rebuild only the encoder
// whose prefix actually changes, sharing the admitted decoder and ID inventory.
fn prepare_raw_upstream(program: &mut Arc<Upstream>) -> tokenizers::Result<()> {
    fn remove_prepend(stage: &mut Value) {
        match stage["type"].as_str() {
            Some("Prepend") => *stage = Value::Null,
            Some("Sequence") => {
                if let Some(items) = stage["normalizers"].as_array_mut() {
                    items.iter_mut().for_each(remove_prepend);
                    items.retain(|s| !s.is_null());
                }
            }
            _ => {}
        }
    }
    let doc = &program.components;
    if doc["version"] != "2.0" {
        return Ok(());
    }
    let mut normalizer = doc["normalizer"].clone();
    remove_prepend(&mut normalizer);
    let mut piece = doc["piece_normalizer"].clone();
    match piece["type"].as_str() {
        Some("PrefixSpace") => piece = Value::Null,
        Some("Metaspace") => piece["prepend"] = "never".into(),
        _ => {}
    }
    if normalizer == doc["normalizer"] && piece == doc["piece_normalizer"] {
        return Ok(());
    }
    let mut input: Value = serde_json::from_str(&tokenizers::to_json(&program.tokenizer)?)?;
    input["normalizer"] = normalizer;
    input["piece_normalizer"] = piece;
    let raw = Arc::make_mut(program);
    raw.tokenizer = tokenizers::from_json(&serde_json::to_string(&input)?)?;
    raw.components["normalizer"] = input["normalizer"].take();
    raw.components["piece_normalizer"] = input["piece_normalizer"].take();
    Ok(())
}

pub struct ByteDecoderInfo {
    pub byte_level: bool,
    pub byte_fallback: bool,
    pub space: char,
}
fn byte_decoder_info(decoder: Option<&DecodeStage>) -> ByteDecoderInfo {
    fn visit(d: &DecodeStage, facts: &mut ByteDecoderInfo) {
        match d {
            DecodeStage::ByteFallback(_) => facts.byte_fallback = true,
            DecodeStage::ByteLevel(_) => facts.byte_level = true,
            DecodeStage::Replace(r) if r.content == " " => {
                if let ReplacePattern::String(s) = r.pattern() {
                    let mut chars = s.chars();
                    if let (Some(c), None) = (chars.next(), chars.next()) {
                        facts.space = c;
                    }
                }
            }
            DecodeStage::Sequence(seq) => {
                for d in seq {
                    visit(d, facts)
                }
            }
            _ => {}
        }
    }
    let mut facts = ByteDecoderInfo {
        byte_level: false,
        byte_fallback: false,
        space: ' ',
    };
    if let Some(d) = decoder {
        visit(d, &mut facts);
    }
    facts
}
