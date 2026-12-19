//! Compatibility at the boundary of the packed 1.0 encoder. Keep declared
//! IDs, request-scoped regex work and split order outside the packed model.
use super::{DecodeStage, Encoding, TokenizationOptions, components, stages::Stages};
use crate::tokenizer::gguf::{GgufModel, Whitespace};
use ahash::AHashMap;
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};
use tokenizers::{Result, decoders::Decode, vocab::AddedToken};

#[derive(Clone)]
pub(super) struct Extended {
    source: Arc<str>,
    model: Arc<Model>,
    pub decoder: Option<DecodeStage>,
    pub(super) wordpiece_events: Option<Arc<crate::tokenizer::gguf::WordPieceEvents>>,
    pub added: AHashMap<u32, AddedToken>,
    names: HashMap<String, u32>,
    normalizers: Stages,
    splits: Stages,
    original: Matchers,
    normalized: Matchers,
    processor: tokenizers::Tokenizer,
    segments: Vec<i64>,
    pub raw: bool,
}

impl serde::Serialize for Extended {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::Error;
        let components: Value = serde_json::from_str(&self.source).map_err(S::Error::custom)?;
        if let Some(model) = self.gguf_model() {
            #[derive(serde::Serialize)]
            struct Document<'a> {
                #[serde(flatten)]
                components: Value,
                model: &'a GgufModel,
            }
            Document { components, model }.serialize(serializer)
        } else {
            components.serialize(serializer)
        }
    }
}

enum Model {
    Gguf(GgufModel),
    Packed {
        core: tokenizers::Tokenizer,
        // The allocator never sees a user-supplied sparse ID.
        fallback: Option<Box<PartialBytes>>,
        ids: Vec<u32>,
        local: HashMap<u32, u32>,
    },
}
impl Model {
    fn load(mut model: Value) -> Result<Self> {
        if matches!(
            model["type"].as_str(),
            Some("SentencePieceBPE" | "GgufByteBPE")
        ) {
            return Ok(Self::Gguf(serde_json::from_value(model)?));
        }
        let mut ids = Vec::new();
        let mut local = HashMap::new();
        if !super::dense_model(&model) {
            let vocab = model["vocab"]
                .as_object_mut()
                .ok_or("expected a tokenizer model with a vocabulary")?;
            for value in vocab.values_mut() {
                let id = serde_json::from_value::<u32>(value.take())?;
                let row = u32::try_from(ids.len())?;
                local.insert(id, row);
                ids.push(id);
                *value = row.into();
            }
        }
        let fallback = if super::incomplete_byte_fallback(&model) {
            let fallback = PartialBytes::new(&mut model)?;
            model["byte_fallback"] = false.into();
            fallback.map(Box::new)
        } else {
            None
        };
        let core = crate::tokenizer::model_encoder(model)?;
        Ok(Self::Packed {
            core,
            ids,
            local,
            fallback,
        })
    }
    fn encode(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        match self {
            Self::Gguf(m) => m.encode_into(text, out),
            Self::Packed {
                core,
                ids,
                fallback,
                ..
            } => {
                let mut tokens = Vec::new();
                let opts = tokenizers::EncodeOptions::no_specials();
                if let Some(table) = fallback {
                    table.encode(core, text, &opts, &mut tokens)?;
                } else {
                    core.encode_into(text, &opts, &mut tokens)?;
                }
                out.extend(tokens.into_iter().map(|t| declared(ids, t.id())));
                Ok(())
            }
        }
    }
    fn token_to_id(&self, name: &str) -> Option<u32> {
        match self {
            Self::Gguf(m) => m.token_to_id(name),
            Self::Packed { core, ids, .. } => core.token_to_id(name).map(|id| declared(ids, id)),
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Gguf(m) => m.get_vocab_size(),
            Self::Packed { core, .. } => core.get_vocab_size(false),
        }
    }
}
fn declared(ids: &[u32], id: u32) -> u32 {
    ids.get(id as usize).copied().unwrap_or(id)
}

impl Extended {
    pub fn new(source: &[u8], mut doc: Value, decoder: Option<DecodeStage>) -> Result<Self> {
        if let Some(version) = doc.get("version")
            && version != "1.0"
            && version != "2.0"
        {
            return Err(
                format!("unsupported tokenizer version {version}; supply 1.0 or 2.0 JSON").into(),
            );
        }
        if doc.get("gguf_wordpiece").is_some() {
            crate::tokenizer::gguf::WordPieceEvents::validate_model(&doc["model"])?;
        }
        let model = Arc::new(Model::load(doc["model"].take())?);
        let wordpiece_events = if let Some(policy) = doc.get("gguf_wordpiece") {
            let Model::Packed { core, ids, .. } = model.as_ref() else {
                return Err("gguf_wordpiece requires a packed WordPiece vocabulary; remove the conflicting model".into());
            };
            if decoder.is_some() || !ids.is_empty() {
                return Err("gguf_wordpiece requires dense WordPiece IDs and no separate decoder; restore the GGUF vocabulary".into());
            }
            Some(Arc::new(crate::tokenizer::gguf::WordPieceEvents::new(
                core,
                serde_json::from_value(policy.clone())?,
                &doc["added_tokens"],
            )?))
        } else {
            None
        };
        // GGUF models can reproduce the vocabulary and merges from their
        // loaded facts. Only legacy layouts need the original sparse aliases.
        let source: Arc<str> = match model.as_ref() {
            Model::Gguf(_) => {
                doc.as_object_mut()
                    .ok_or("expected a GGUF tokenizer document")?
                    .remove("model");
                serde_json::to_string(&doc)?.into()
            }
            Model::Packed { .. } => std::str::from_utf8(source)?.into(),
        };
        let normalizers = Stages::normalizer(&doc["normalizer"])?;
        let splits = Stages::pre_tokenizer(&doc["piece_normalizer"], &doc["pre_tokenizer"])?;
        splits.validate_wordpiece(wordpiece_events.is_some())?;
        let mut spec = components();
        for k in ["post_processor", "padding", "truncation"] {
            spec[k] = doc[k].take();
        }
        tokenizers::canonicalize_value(&mut spec)?;
        let segments = segment_table(&mut spec, doc["version"] == "2.0")?;
        let processor = tokenizers::from_json(&spec.to_string())?;
        if let Some(events) = &wordpiece_events {
            events.validate_processor(&processor)?;
        }
        let mut added = AHashMap::new();
        let mut names = HashMap::new();
        let mut patterns = [Vec::new(), Vec::new()];
        let mut next = model.len();
        for item in doc["added_tokens"].as_array().into_iter().flatten() {
            let name = item["content"]
                .as_str()
                .ok_or("missing added token content")?;
            if name.is_empty() || names.contains_key(name) {
                continue;
            }
            let id = if let Some(id) = model.token_to_id(name) {
                id
            } else {
                // Sparse model IDs are independent of the packed row count.
                // Never let an addition shadow a declared model row.
                if let Model::Packed { local, .. } = model.as_ref()
                    && !local.is_empty()
                {
                    let id = serde_json::from_value::<u32>(item["id"].clone()).map_err(|_| {
                        format!("sparse tokenizer added token {name:?} needs a numeric id")
                    })?;
                    if local.contains_key(&id) || added.contains_key(&id) {
                        return Err(format!("sparse tokenizer added token {name:?} reuses id {id}; assign an unused token id").into());
                    }
                    id
                } else {
                    let id = u32::try_from(next)?;
                    next += 1;
                    id
                }
            };
            let special = item["special"] == true;
            let normalized = item["normalized"].as_bool().unwrap_or(!special);
            let token = AddedToken::from(name, special)
                .normalized(normalized)
                .single_word(item["single_word"] == true)
                .lstrip(item["lstrip"] == true)
                .rstrip(item["rstrip"] == true);
            let pattern = if normalized {
                normalizers.normalize(name, false)?
            } else {
                name.to_owned()
            };
            if !pattern.is_empty() {
                patterns[usize::from(normalized)].push((
                    pattern,
                    id,
                    special,
                    item.get("strip_whitespace")
                        .cloned()
                        .map(serde_json::from_value)
                        .transpose()?
                        .unwrap_or_default(),
                ));
            }
            names.insert(name.to_owned(), id);
            added.insert(id, token);
        }
        Ok(Self {
            model,
            wordpiece_events,
            decoder,
            source,
            added,
            names,
            normalizers,
            splits,
            processor,
            segments,
            original: Matchers::new(&patterns[0])?,
            normalized: Matchers::new(&patterns[1])?,
            raw: false,
        })
    }
    pub(super) fn semantics_revision(&self) -> Option<&'static str> {
        // Older extended encoders rounded long sequences up even when they
        // already exceeded the rounded fixed padding target.
        if let Some(pad) = self.processor.get_padding()
            && matches!(pad.strategy, tokenizers::PaddingStrategy::Fixed(_))
            && pad.pad_to_multiple_of.is_some_and(|m| m > 1)
        {
            return Some("nxrt.extended.fixed-padding.v1");
        }
        match self.model.as_ref() {
            Model::Packed {
                fallback: Some(table),
                ..
            } if table.ignore_merges => Some("nxrt.partial-bpe.whole-word.v1"),
            _ => None,
        }
    }

    pub fn gguf_model(&self) -> Option<&GgufModel> {
        if let Model::Gguf(m) = self.model.as_ref() {
            Some(m)
        } else {
            None
        }
    }
    pub fn token_to_id(&self, name: &str) -> Option<u32> {
        self.names
            .get(name)
            .copied()
            .or_else(|| self.model.token_to_id(name))
    }
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        if let Some(t) = self.added.get(&id) {
            return Some(t.content.clone());
        }
        match self.model.as_ref() {
            Model::Gguf(m) => m.id_to_token(id),
            Model::Packed { core, local, .. } => core.id_to_token(if local.is_empty() {
                id
            } else {
                *local.get(&id)?
            }),
        }
    }
    pub fn get_vocab(&self, added: bool) -> HashMap<String, u32> {
        let mut vocab = match self.model.as_ref() {
            Model::Gguf(m) => m.get_vocab(),
            Model::Packed { core, ids, .. } => core
                .get_vocab(false)
                .map(|(t, id)| (t, declared(ids, id)))
                .collect(),
        };
        if added {
            vocab.extend(self.names.clone());
        }
        vocab
    }
    pub fn get_vocab_size(&self, added: bool) -> usize {
        self.model.len()
            + if added {
                self.names
                    .keys()
                    .filter(|t| self.model.token_to_id(t).is_none())
                    .count()
            } else {
                0
            }
    }
    pub fn decode(&self, ids: &[u32], skip: bool) -> Result<String> {
        let tokens: Vec<_> = ids
            .iter()
            .filter(|id| !skip || !self.added.get(id).is_some_and(|t| t.special))
            .filter_map(|&id| self.id_to_token(id))
            .collect();
        match &self.decoder {
            Some(d) => d.decode(tokens),
            None => Ok(tokens.join(" ")),
        }
    }
    fn sequence(&self, text: &str, parse: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.original
            .split(text, parse, &self.added, &mut ids, |part, first, out| {
                let text = self.normalizers.normalize(part, self.raw)?;
                self.normalized
                    .split(&text, parse, &self.added, out, |segment, at_start, out| {
                        for word in self.splits.split(segment, first && at_start, self.raw)? {
                            if let Some(events) = &self.wordpiece_events {
                                events.admit_word(word.len())?;
                            }
                            self.model.encode(&word, out)?;
                        }
                        Ok(())
                    })
            })?;
        Ok(ids)
    }
    pub fn encode(
        &self,
        left: &str,
        right: Option<&str>,
        opt: TokenizationOptions,
    ) -> Result<Encoding> {
        let post = self.processor.get_post_processor();
        let template = if right.is_some() {
            post.pair()
        } else {
            post.single()
        };
        let mut a = self.sequence(left, opt.parse_special)?;
        let mut b = right
            .map(|text| self.sequence(text, opt.parse_special))
            .transpose()?;
        let mut ids = Vec::new();
        let mut types = Vec::new();
        if let Some(truncation) = self.processor.get_truncation() {
            let special = if opt.add_special {
                template.n_special()
            } else {
                0
            };
            truncate(&mut a, b.as_mut(), truncation, special)?;
        }
        let mut add = |run: &[(tokenizers::Token, u8)], seq: &[u32], kind: u8| {
            if opt.add_special {
                for &(id, ty) in run {
                    ids.push(id.id());
                    types.push(self.segments[usize::from(ty)]);
                }
            }
            ids.extend_from_slice(seq);
            types.resize(ids.len(), self.segments[usize::from(kind)]);
        };
        add(&template.prefix, &a, template.a_type_id);
        if let Some(b) = b {
            add(&template.infix, &b, template.b_type_id.unwrap_or(1));
        }
        add(&template.suffix, &[], 0);
        let mut mask = vec![1; ids.len()];
        if let Some(pad) = self.processor.get_padding() {
            let mut length = match pad.strategy {
                tokenizers::PaddingStrategy::Fixed(n) => n,
                _ => ids.len(),
            };
            if let Some(mult) = pad.pad_to_multiple_of.filter(|&m| m > 1) {
                length = length
                    .checked_next_multiple_of(mult)
                    .ok_or("tokenizer padding length overflows after rounding; reduce the padding target or pad_to_multiple_of")?;
            }
            // Fixed padding only extends shorter encodings. A zero multiple
            // disables rounding, as it does in tokenizers::pad_encodings.
            length = length.max(ids.len());
            let extra = length - ids.len();
            ids.try_reserve(extra)?;
            types.try_reserve(extra)?;
            mask.try_reserve(extra)?;
            ids.resize(length, pad.pad_id);
            types.resize(length, self.segments[usize::from(pad.pad_type_id)]);
            mask.resize(length, 0);
            if matches!(pad.direction, tokenizers::PaddingDirection::Left) {
                ids.rotate_right(extra);
                types.rotate_right(extra);
                mask.rotate_right(extra);
            }
        }
        Ok(Encoding::Extended { ids, types, mask })
    }
}

type Pattern = (String, u32, bool, Whitespace);
#[derive(Clone)]
struct Matchers([Option<Arc<Matcher>>; 2]);
struct Matcher {
    matcher: aho_corasick::AhoCorasick,
    tokens: Vec<(u32, Whitespace)>,
}
impl Matchers {
    fn new(entries: &[Pattern]) -> Result<Self> {
        let build = |include_special: bool| -> Result<_> {
            let patterns = entries
                .iter()
                .filter(|p| include_special || !p.2)
                .collect::<Vec<_>>();
            if patterns.is_empty() {
                return Ok(None);
            }
            let matcher = aho_corasick::AhoCorasick::builder()
                .match_kind(aho_corasick::MatchKind::LeftmostLongest)
                .build(patterns.iter().map(|p| p.0.as_str()))?;
            Ok(Some(Arc::new(Matcher {
                matcher,
                tokens: patterns.iter().map(|p| (p.1, p.3)).collect(),
            })))
        };
        Ok(Self([build(false)?, build(true)?]))
    }
    fn split(
        &self,
        text: &str,
        parse: bool,
        added: &AHashMap<u32, AddedToken>,
        out: &mut Vec<u32>,
        mut plain: impl FnMut(&str, bool, &mut Vec<u32>) -> Result<()>,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let Some(m) = &self.0[usize::from(parse)] else {
            return plain(text, true, out);
        };
        let mut cursor = 0;
        for hit in m.matcher.find_iter(text) {
            let (id, whitespace) = m.tokens[hit.pattern().as_usize()];
            let t = &added[&id];
            let word = regex_syntax::is_word_character;
            if hit.start() < cursor
                || t.single_word
                    && (text[..hit.start()].ends_with(word) || text[hit.end()..].starts_with(word))
            {
                continue;
            }
            let mut before = &text[cursor..hit.start()];
            if t.lstrip {
                before = whitespace.left(before, id)?;
            }
            if !before.is_empty() {
                plain(before, cursor == 0, out)?;
            }
            out.push(id);
            cursor = hit.end();
            if t.rstrip {
                cursor = text.len() - whitespace.right(&text[cursor..], id)?.len();
            }
        }
        if cursor < text.len() {
            plain(&text[cursor..], cursor == 0, out)?;
        }
        Ok(())
    }
}

// The 1.0 template stores type IDs in bytes. Intern legacy labels before
// passing them through the reader, then restore the full values on output.
fn segment_table(spec: &mut Value, canonical: bool) -> Result<Vec<i64>> {
    let mut labels = vec![0, 1];
    let mut intern = |id: &mut Value| -> Result<()> {
        let value = serde_json::from_value::<u32>(id.take())?;
        if canonical && value > 255 {
            return Err(format!("tokenizer type_id {value} is outside 0..=255").into());
        }
        let slot = labels
            .iter()
            .position(|&x| x == i64::from(value))
            .unwrap_or_else(|| {
                labels.push(i64::from(value));
                labels.len() - 1
            });
        *id = u8::try_from(slot)
            .map_err(|_| "too many distinct tokenizer type_id values for a packed template")?
            .into();
        Ok(())
    };
    for k in ["single", "pair"] {
        for piece in spec["post_processor"]
            .get_mut(k)
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if let Some(id) = piece.get_mut("type_id") {
                intern(id)?;
            }
        }
    }
    if let Some(id) = spec["padding"].get_mut("pad_type_id") {
        intern(id)?;
    }
    Ok(labels)
}

fn truncate(
    a: &mut Vec<u32>,
    mut b: Option<&mut Vec<u32>>,
    params: &tokenizers::TruncationParams,
    special: usize,
) -> Result<()> {
    use tokenizers::TruncationStrategy::*;
    let limit = params.max_length.saturating_sub(special);
    let (x, y) = (a.len(), b.as_ref().map_or(0, |b| b.len()));
    if x + y <= limit {
        return Ok(());
    }
    let left = match params.strategy {
        _ if limit == 0 => 0,
        OnlyFirst if y < limit => limit - y,
        OnlySecond if x < limit && b.is_some() => x,
        // The shorter sequence gets at most half the budget. On a tie,
        // upstream gives the odd token to the second sequence.
        LongestFirst if x > y => limit - y.min(limit / 2),
        LongestFirst => x.min(limit / 2),
        OnlySecond if b.is_none() => return Err("OnlySecond truncation requires a second sequence; supply a pair or use LongestFirst".into()),
        _ => return Err(format!(
            "tokenizer {:?} truncation would remove the entire selected sequence or more (lengths {x}, {y}, budget {limit}); increase max_length or use LongestFirst",
            params.strategy,
        ).into()),
    };
    let trim = |ids: &mut Vec<u32>, keep: usize| {
        if matches!(params.direction, tokenizers::TruncationDirection::Left) {
            let remove = ids.len() - keep;
            ids.rotate_left(remove);
        }
        ids.truncate(keep);
    };
    trim(a, left);
    if let Some(ids) = b.as_mut() {
        trim(ids, limit - left);
    }
    Ok(())
}

// 1.0 requires a total fallback table. Complete it only in a private merge
// encoder. The public vocabulary and unknown handling stay with the original
// model, and no synthetic row may escape into an encoding.
struct PartialBytes {
    merge: tokenizers::Tokenizer,
    ignore_merges: bool,
    present: [bool; 256],
    affixed: bool,
}

impl PartialBytes {
    fn new(model: &mut Value) -> Result<Option<Self>> {
        let mut complete = model.clone();
        let vocab = complete["vocab"]
            .as_object_mut()
            .ok_or("missing BPE vocabulary")?;
        let mut present = [false; 256];
        for (byte, exists) in present.iter_mut().enumerate() {
            let token = format!("<0x{byte:02X}>");
            *exists = vocab.contains_key(&token);
            if !*exists {
                vocab.insert(token, u32::try_from(vocab.len())?.into());
            }
        }
        if !present.contains(&true) {
            return Ok(None);
        }
        // Exact vocabulary hits apply to the original whole word only. Never
        // fold a synthetic byte spelling or a run split at an unknown scalar.
        let ignore_merges = model["ignore_merges"] == true;
        if ignore_merges {
            model["ignore_merges"] = false.into();
            complete["ignore_merges"] = false.into();
        }
        Ok(Some(Self {
            merge: crate::tokenizer::model_encoder(complete)?,
            ignore_merges,
            present,
            affixed: ["continuing_subword_prefix", "end_of_word_suffix"]
                .iter()
                .any(|k| model[*k].as_str().is_some_and(|v| !v.is_empty())),
        }))
    }

    fn encode(
        &self,
        core: &tokenizers::Tokenizer,
        text: &str,
        opts: &tokenizers::EncodeOptions,
        out: &mut Vec<tokenizers::Token>,
    ) -> Result<()> {
        if self.ignore_merges
            && let Some(id) = core.token_to_id(text)
        {
            out.push(id.into());
            return Ok(());
        }
        let original_len = core.get_vocab_size(false);
        self.merge.encode_into(text, opts, out)?;
        if out.iter().all(|id| (id.id() as usize) < original_len) {
            return Ok(());
        }
        out.clear();
        if self.affixed {
            // Splitting this word would reapply its prefix or suffix at an
            // artificial boundary. Do not silently change model input IDs.
            return Err("incomplete BPE byte fallback for an affixed word; provide all byte rows for the decorated characters".into());
        }
        // Only split at scalars missing one or more byte rows. Runs of
        // representable scalars retain their joint BPE merge order.
        let mut start = 0;
        let mut covered = true;
        for (at, c) in text.char_indices() {
            let scalar = &text[at..at + c.len_utf8()];
            let available = core.token_to_id(scalar).is_some()
                || scalar.bytes().all(|b| self.present[b as usize]);
            if available != covered {
                if start < at {
                    let encoder = if covered { &self.merge } else { core };
                    encoder.encode_into(&text[start..at], opts, out)?;
                }
                start = at;
                covered = available;
            }
        }
        let encoder = if covered { &self.merge } else { core };
        encoder.encode_into(&text[start..], opts, out)?;
        if out.iter().any(|id| (id.id() as usize) >= original_len) {
            return Err(
                "BPE fallback emitted a missing byte row; provide a complete byte table".into(),
            );
        }
        Ok(())
    }
}
