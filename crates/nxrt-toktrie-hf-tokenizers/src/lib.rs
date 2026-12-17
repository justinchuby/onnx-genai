//! Integration of the HuggingFace [`tokenizers`] library with [`toktrie`],
//! providing byte-level tokenization support. This crate wraps HuggingFace
//! tokenizers and adapts them for use with the `toktrie` token trie
//! infrastructure.

use anyhow::{anyhow, bail, Context, Result};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};
use tokenizers::{
    models::ModelWrapper, normalizers, pre_tokenizers, DecoderWrapper, Model, NormalizerWrapper,
    PostProcessorWrapper, PreTokenizerWrapper, Tokenizer, TokenizerImpl,
};
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// toktrie's 8:24 node format reserves the all-ones 24-bit ID as NO_TOKEN.
/// This backend format limit is checked before constructing dense header rows.
pub const TOKTRIE_TOKEN_CAPACITY: usize = 0x00ff_ffff;
pub fn validate_toktrie_extent(sampled_extent: usize, recognizer_cells: usize) -> Result<usize> {
    anyhow::ensure!(
        sampled_extent > 0,
        "grammar sampled output extent must be nonzero; declare the actual logits shape"
    );
    let total=sampled_extent.checked_add(recognizer_cells).context("grammar sampled extent plus recognizer cells overflows Host addressing; reduce the output extent or existing prefix")?;
    anyhow::ensure!(total<=TOKTRIE_TOKEN_CAPACITY,"grammar sampled extent {sampled_extent} plus {recognizer_cells} recognizer cells requires {total} rows, exceeding toktrie's 24-bit capacity {TOKTRIE_TOKEN_CAPACITY}; reduce the explicit output extent or prefix to the grammar backend's supported range");
    Ok(total)
}
#[cfg(test)]
thread_local! {static DENSE_PROJECTIONS:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};}

/// Occupied rows in sorted original-ID order and explicit role facts resolved by the model loader.
pub struct DecodedVocabulary {
    pub ids: tokenizers::TokenIdInventory,
    pub token_bytes: Vec<Vec<u8>>,
    pub roles: DecodedTokenRoles,
}

/// Original-ID role facts, independent of inventory row count or output extent.
#[derive(Clone, Copy, Debug)]
pub struct DecodedTokenRoles {
    pub tok_eos: TokenId,
    pub tok_bos: Option<TokenId>,
    pub tok_pad: Option<TokenId>,
    pub tok_unk: Option<TokenId>,
    pub tok_end_of_turn: Option<TokenId>,
}
impl Default for DecodedTokenRoles {
    fn default() -> Self {
        Self {
            tok_eos: toktrie::INVALID_TOKEN,
            tok_bos: None,
            tok_pad: None,
            tok_unk: None,
            tok_end_of_turn: None,
        }
    }
}

/// Dense downstream projection with explicit occupancy. The empty Vec in an
/// absent slot is internal storage only; `ids` is authoritative membership.
pub struct DecodedProjection {
    pub token_bytes: Vec<Vec<u8>>,
    pub ids: tokenizers::TokenIdInventory,
    pub info: TokRxInfo,
}

/// A HuggingFace tokenizer adapted for byte-level token processing.
///
/// The constructor ([`ByteTokenizer::from_tokenizer`]) automatically applies several fixes
/// to the underlying tokenizer:
/// - Removes `Prepend` normalizers
/// - Disables input-prefix insertion in the cloned raw grammar pre-tokenizer
/// - Detects whether the decoder is `ByteLevel` or `ByteFallback`
/// - Identifies special tokens (EOS, end-of-turn, UNK, PAD) from added tokens
pub type ModelTokenizer<M> =
    TokenizerImpl<M, NormalizerWrapper, PreTokenizerWrapper, PostProcessorWrapper, DecoderWrapper>;

/// Consume either the public HF wrapper or an already resolved model program.
pub trait IntoModelTokenizer<M> {
    fn into_model_tokenizer(self) -> ModelTokenizer<M>;
}
impl<M> IntoModelTokenizer<M> for ModelTokenizer<M> {
    fn into_model_tokenizer(self) -> Self {
        self
    }
}
impl IntoModelTokenizer<ModelWrapper> for Tokenizer {
    fn into_model_tokenizer(self) -> ModelTokenizer<ModelWrapper> {
        self.into_inner()
    }
}

pub struct ByteTokenizer<M = ModelWrapper> {
    /// Name or identifier of the HuggingFace model.
    pub hf_model: String,
    /// The underlying HuggingFace [`Tokenizer`] instance.
    hf_tokenizer: ModelTokenizer<M>,
    roles: DecodedTokenRoles,
    token_bytes: Vec<Vec<u8>>,
    inventory: tokenizers::TokenIdInventory,
    eos_tokens_extra: Vec<TokenId>,
}

// useful when debugging this: https://www.cogsci.ed.ac.uk/~richard/utf-8.cgi

fn is_self_mapped(c: char) -> bool {
    matches!(c, '!'..='~' | '\u{00A1}'..='\u{00AC}' | '\u{00AE}'..='\u{00FF}')
}

fn build_char_map() -> HashMap<char, u8> {
    let mut res = HashMap::default();
    let mut k = 0x100u32;
    for byte in 0..=255u8 {
        let c = byte as char;
        if is_self_mapped(c) {
            res.insert(c, byte);
        } else {
            res.insert(char::from_u32(k).unwrap(), byte);
            k += 1;
        }
    }
    res
}

impl ByteTokenizer<ModelWrapper> {
    /// Loads a tokenizer from a `tokenizer.json` file on disk.
    pub fn from_file(name: impl AsRef<Path>) -> Result<ByteTokenizer> {
        let name_str = name.as_ref().display().to_string();
        let tok = Tokenizer::from_file(name)
            .map_err(|e| anyhow!("error loading tokenizer: {}: {}", name_str, e))?;
        ByteTokenizer::from_tokenizer(tok)
    }

    /// Loads a tokenizer from raw JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<ByteTokenizer> {
        let tok =
            Tokenizer::from_bytes(bytes).map_err(|e| anyhow!("error loading tokenizer: {}", e))?;
        ByteTokenizer::from_tokenizer(tok)
    }
}

impl<M: Model + Clone + serde::Serialize + Send + Sync + 'static> ByteTokenizer<M> {
    fn prepare_raw_program(hft: &mut ModelTokenizer<M>) -> Result<()> {
        // remove the "Prepend space" normalizer if present
        fn remove_prepend_normalizer(n: NormalizerWrapper) -> Option<NormalizerWrapper> {
            match n {
                NormalizerWrapper::Prepend(_) => None,
                NormalizerWrapper::Sequence(x) => {
                    let filtered: Vec<_> = x
                        .as_ref()
                        .iter()
                        .filter_map(|n| remove_prepend_normalizer(n.clone()))
                        .collect();
                    if filtered.is_empty() {
                        None
                    } else {
                        Some(NormalizerWrapper::Sequence(normalizers::Sequence::new(
                            filtered,
                        )))
                    }
                }
                _ => Some(n),
            }
        }

        let norm = hft.get_normalizer().cloned();
        if let Some(n) = norm {
            hft.with_normalizer(remove_prepend_normalizer(n))
                .map_err(anyhow::Error::from_boxed)
                .context("grammar tokenizer cannot refresh normalized added tokens after fixing tokenizer.normalizer Prepend stages; check normalizer/added_tokens metadata and restore request work/cancellation headroom before retrying")?;
        }

        // fix pre-tokenizers that prepend spaces (e.g., Metaspace with prepend_scheme: First/Always)
        fn raw_pre_tokenizer(pt: PreTokenizerWrapper) -> PreTokenizerWrapper {
            match pt {
                PreTokenizerWrapper::ByteLevel(mut bytes) => {
                    bytes.add_prefix_space = false;
                    PreTokenizerWrapper::ByteLevel(bytes)
                }
                PreTokenizerWrapper::Metaspace(ms) => {
                    let mut ms = ms.clone();
                    ms.prepend_scheme = pre_tokenizers::metaspace::PrependScheme::Never;
                    PreTokenizerWrapper::Metaspace(ms)
                }
                PreTokenizerWrapper::Sequence(x) => {
                    PreTokenizerWrapper::Sequence(pre_tokenizers::sequence::Sequence::new(
                        x.as_ref()
                            .iter()
                            .map(|pt| raw_pre_tokenizer(pt.clone()))
                            .collect(),
                    ))
                }
                _ => pt,
            }
        }

        let pretok = hft.get_pre_tokenizer().cloned();
        if let Some(pt) = pretok {
            hft.with_pre_tokenizer(Some(raw_pre_tokenizer(pt)));
        }

        Ok(())
    }
    /// Construct from authoritative decoded rows instead of spelling heuristics.
    pub fn from_tokenizer_with_vocabulary(
        hft: impl IntoModelTokenizer<M>,
        vocabulary: DecodedVocabulary,
    ) -> Result<Self> {
        let mut hft = hft.into_model_tokenizer();
        let inventory = tokenizers::TokenIdInventory::from_ids(hft.get_vocab(true).into_values());
        let count = inventory.len();
        anyhow::ensure!(
            vocabulary.token_bytes.len() == count && vocabulary.ids == inventory,
            "declared decoded vocabulary has {} rows for {count} actual model IDs; supply one byte row for each defined original ID",
            vocabulary.token_bytes.len()
        );
        for (role, id) in [
            (
                "eos",
                (vocabulary.roles.tok_eos != toktrie::INVALID_TOKEN)
                    .then_some(vocabulary.roles.tok_eos),
            ),
            ("bos", vocabulary.roles.tok_bos),
            ("pad", vocabulary.roles.tok_pad),
            ("unk", vocabulary.roles.tok_unk),
            ("end_of_turn", vocabulary.roles.tok_end_of_turn),
        ] {
            anyhow::ensure!(
                id.is_none_or(|id| inventory.contains(id)),
                "declared grammar {role} ID {id:?} is outside the {count}-entry inventory; restore explicit token-role metadata"
            );
        }
        Self::prepare_raw_program(&mut hft)?;
        Ok(Self {
            hf_model: "declared-vocabulary".to_owned(),
            hf_tokenizer: hft,
            roles: vocabulary.roles,
            token_bytes: vocabulary.token_bytes,
            inventory,
            eos_tokens_extra: Vec::new(),
        })
    }

    /// Creates a [`ByteTokenizer`] from an existing HuggingFace [`Tokenizer`],
    /// applying normalizer and pre-tokenizer fixes and extracting byte-level
    /// token representations.
    pub fn from_tokenizer(hft: impl IntoModelTokenizer<M>) -> Result<Self> {
        let hft = hft.into_model_tokenizer();
        let inventory = tokenizers::TokenIdInventory::from_ids(hft.get_vocab(true).into_values());
        Self::from_tokenizer_with_inventory(hft, inventory)
    }
    pub fn from_tokenizer_with_inventory(
        hft: impl IntoModelTokenizer<M>,
        inventory: tokenizers::TokenIdInventory,
    ) -> Result<Self> {
        let mut hft = hft.into_model_tokenizer();
        anyhow::ensure!(
            inventory
                .ids()
                .iter()
                .all(|id| hft.id_to_token(*id).is_some())
                && hft
                    .get_vocab(true)
                    .values()
                    .all(|id| inventory.contains(*id)),
            "token byte inventory does not belong to this actual tokenizer program; supply its admitted immutable inventory"
        );
        let mut is_byte_level = false;
        let mut is_byte_fallback = false;
        let mut space_ch = ' ';

        Self::prepare_raw_program(&mut hft)?;

        fn check_decoder(
            d: &DecoderWrapper,
            is_byte_fallback: &mut bool,
            is_byte_level: &mut bool,
            space_ch: &mut char,
        ) -> Result<()> {
            match d {
                DecoderWrapper::ByteFallback(_) => *is_byte_fallback = true,
                DecoderWrapper::ByteLevel(_) => *is_byte_level = true,
                DecoderWrapper::Replace(r) if r.content == " " => {
                    // Replace.pattern is private with no accessor, so serialize to extract it
                    let v = serde_json::to_value(r)?;
                    if let Some(s) = v["pattern"]["String"].as_str() {
                        let mut chars = s.chars();
                        if let (Some(ch), None) = (chars.next(), chars.next()) {
                            *space_ch = ch;
                        }
                    }
                }
                DecoderWrapper::Sequence(seq) => {
                    for d in seq.get_decoders() {
                        check_decoder(d, is_byte_fallback, is_byte_level, space_ch)?;
                    }
                }
                _ => {}
            }
            Ok(())
        }

        if let Some(d) = hft.get_decoder() {
            check_decoder(d, &mut is_byte_fallback, &mut is_byte_level, &mut space_ch)?;
        }

        if !is_byte_fallback && !is_byte_level {
            bail!("can't determine decoder type: {:?}", hft.get_decoder());
        }

        let count = inventory.len();
        let mut added = hft
            .get_added_tokens_decoder()
            .into_iter()
            .collect::<Vec<_>>();
        added.sort_by_key(|(id, _)| *id);

        let mut res = ByteTokenizer {
            hf_model: "foobar".to_string(),
            roles: DecodedTokenRoles::default(),
            token_bytes: (0..count).map(|_| Vec::new()).collect(),
            inventory,
            hf_tokenizer: hft,
            eos_tokens_extra: Vec::new(),
        };

        let mut specials = HashSet::new();

        for (id, info) in added.iter() {
            // we treat all added tokens of the form <...> as special tokens
            if info.special || (info.content.starts_with("<") && info.content.ends_with(">")) {
                match info.content.as_str() {
                    "</s>"
                    | "<|endoftext|>"
                    | "<|end_of_text|>"
                    | "<｜end▁of▁sentence｜>" // funky bars from DeepSeek tokenizer
                    | "<eos>" => res.roles.tok_eos = *id,

                    "<|end|>" | "<|eot_id|>" | "<|im_end|>" => res.roles.tok_end_of_turn = Some(*id),
                    "<unk>" | "<|unk|>" => res.roles.tok_unk = Some(*id),
                    "<pad>" | "<|pad|>" => res.roles.tok_pad = Some(*id),
                    _ => {}
                }
                specials.insert(*id);
            } else {
                let slot = res.inventory.position(*id).ok_or_else(|| {
                    anyhow!("added token ID {id} is absent from the actual inventory")
                })?;
                res.token_bytes[slot] = info.content.clone().into_bytes();
            }
        }

        let char_map = build_char_map();

        for (slot, &tok_id) in res.inventory.ids().iter().enumerate() {
            if let Some(tok_name) = res.hf_tokenizer.id_to_token(tok_id) {
                let bytes = if specials.contains(&tok_id) {
                    let mut bytes = tok_name.as_bytes().to_vec();
                    bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
                    bytes
                } else if is_byte_fallback {
                    if tok_name.len() == 6 && tok_name.starts_with("<0x") && tok_name.ends_with(">")
                    {
                        // parse hex number from tok_name
                        let hex_str = &tok_name[3..5];
                        match u8::from_str_radix(hex_str, 16) {
                            Ok(byte) => vec![byte],
                            Err(_) => tok_name.replace(space_ch, " ").into_bytes(),
                        }
                    } else {
                        let tok_name = tok_name.replace(space_ch, " ");
                        tok_name.as_bytes().to_vec()
                    }
                } else if is_byte_level {
                    let bytes: Result<Vec<u8>> = tok_name
                        .chars()
                        .map(|c| {
                            char_map
                                .get(&c)
                                .copied()
                                .ok_or_else(|| anyhow!("missing char: {}", c))
                        })
                        .collect();
                    match bytes {
                        Ok(b) => b,
                        Err(e) => {
                            log::warn!("error: {e} for {tok_name:?}");
                            continue;
                        }
                    }
                } else {
                    panic!();
                };
                res.token_bytes[slot] = bytes;
            } else {
                log::warn!("missing token: {tok_id}");
            }
        }

        Ok(res)
    }

    /// Occupied rows in original token-ID order; holes are not empty tokens.
    pub fn decoded_rows(&self) -> impl Iterator<Item = (TokenId, &[u8])> {
        self.inventory
            .ids()
            .iter()
            .copied()
            .zip(self.token_bytes.iter().map(Vec::as_slice))
    }
    pub fn inventory(&self) -> &tokenizers::TokenIdInventory {
        &self.inventory
    }
    pub fn token_piece(&self, id: TokenId) -> Result<&[u8]> {
        let slot = self.inventory.position(id).ok_or_else(|| {
            anyhow!("token ID {id} is absent from the defined tokenizer inventory")
        })?;
        Ok(&self.token_bytes[slot])
    }
    /// Dense rows only for an explicitly admitted sampled extent. Missing rows
    /// are paired with actual membership and must never become model terminals.
    pub fn projected_vocabulary(&self, width: usize) -> Result<DecodedProjection> {
        validate_toktrie_extent(width, 0)?;
        #[cfg(test)]
        DENSE_PROJECTIONS.with(|calls| calls.set(calls.get() + 1));
        let mut rows = Vec::new();
        rows.try_reserve_exact(width)?;
        rows.resize_with(width, Vec::new);
        for (id, bytes) in self.decoded_rows().filter(|(id, _)| (*id as usize) < width) {
            rows[id as usize] = bytes.to_vec();
        }
        let ids = tokenizers::TokenIdInventory::from_ids(
            self.inventory
                .ids()
                .iter()
                .copied()
                .filter(|id| (*id as usize) < width),
        );
        let mut info = TokRxInfo::new(u32::try_from(width)?, self.roles.tok_eos);
        info.tok_bos = self.roles.tok_bos;
        info.tok_pad = self.roles.tok_pad;
        info.tok_unk = self.roles.tok_unk;
        info.tok_end_of_turn = self.roles.tok_end_of_turn;
        if !ids.contains(info.tok_eos) {
            info.tok_eos = toktrie::INVALID_TOKEN;
        }
        info.tok_bos = info.tok_bos.filter(|id| ids.contains(*id));
        info.tok_pad = info.tok_pad.filter(|id| ids.contains(*id));
        info.tok_unk = info.tok_unk.filter(|id| ids.contains(*id));
        info.tok_end_of_turn = info.tok_end_of_turn.filter(|id| ids.contains(*id));
        Ok(DecodedProjection {
            token_bytes: rows,
            ids,
            info,
        })
    }

    /// Sets a single end-of-sequence token ID, clearing any previously set extra EOS tokens.
    pub fn set_eos_token(&mut self, tok_id: u32) {
        assert!(
            self.inventory.contains(tok_id),
            "EOS token ID {tok_id} is absent from the actual tokenizer inventory; use a defined original ID"
        );
        self.roles.tok_eos = tok_id;
        self.eos_tokens_extra.clear();
    }

    /// Sets multiple end-of-sequence token IDs. The first becomes the primary EOS token;
    /// the rest are extras. Panics if the slice is empty or any ID is out of range.
    pub fn set_eos_tokens(&mut self, tokens: &[TokenId]) {
        assert!(!tokens.is_empty(), "eos_tokens must not be empty");
        for &tok in tokens {
            assert!(
                self.inventory.contains(tok),
                "EOS token ID {tok} is absent from the actual tokenizer inventory; use a defined original ID"
            );
        }
        self.roles.tok_eos = tokens[0];
        self.eos_tokens_extra = tokens[1..].to_vec();
    }

    /// Returns all end-of-sequence token IDs (primary plus extras).
    pub fn eos_tokens(&self) -> Vec<TokenId> {
        let mut r = Vec::new();
        if self.inventory.contains(self.roles.tok_eos) {
            r.push(self.roles.tok_eos);
        }
        r.extend_from_slice(&self.eos_tokens_extra);
        r
    }

    /// Builds a [`TokEnv`] for the caller's explicitly admitted output extent.
    /// Inventory membership never supplies or narrows this authority implicitly.
    pub fn into_tok_env(self, sampled_extent: usize) -> Result<TokEnv> {
        let b = ByteTokenizerEnv::new(self, sampled_extent)?;
        Ok(b.to_env())
    }
}

/// Combines a [`ByteTokenizer`] with a [`TokTrie`] and implements the [`TokenizerEnv`] trait.
pub struct ByteTokenizerEnv<M = ModelWrapper> {
    /// The wrapped [`ByteTokenizer`].
    tokenizer: ByteTokenizer<M>,
    /// The token trie built from the tokenizer's vocabulary.
    tok_trie: TokTrie,
    generated_inventory: tokenizers::TokenIdInventory,
}

impl<M: Model + Clone + serde::Serialize + Send + Sync + 'static> ByteTokenizerEnv<M> {
    /// Builds a [`TokTrie`] from the tokenizer's vocabulary and metadata.
    /// `sampled_extent` is the explicit admitted output range, not an entry count.
    /// Real IDs retain identity; there is no implicit prefix or max-ID inference.
    pub fn new(tokenizer: ByteTokenizer<M>, sampled_extent: usize) -> Result<Self> {
        let projection = tokenizer.projected_vocabulary(sampled_extent)?;
        let eos_tokens = tokenizer
            .eos_tokens()
            .into_iter()
            .filter(|id| projection.ids.contains(*id))
            .collect::<Vec<_>>();
        let mut tok_trie = TokTrie::from(&projection.info, &projection.token_bytes);
        if eos_tokens.len() > 1 {
            tok_trie = tok_trie.with_eos_tokens(&eos_tokens);
        }
        Ok(ByteTokenizerEnv {
            tokenizer,
            tok_trie,
            generated_inventory: projection.ids,
        })
    }

    /// Defined IDs in this explicit output projection. Model-token grammar
    /// consumers must intersect their numeric ranges with this membership;
    /// the upstream `TokEnv` trait represents only trie bytes and extent.
    pub fn generated_inventory(&self) -> &tokenizers::TokenIdInventory {
        &self.generated_inventory
    }

    /// Wraps this environment in an `Arc`, returning a [`TokEnv`].
    /// Retain `generated_inventory` before erasing this concrete type when
    /// compiling numeric model-token terminals or selecting output IDs.
    pub fn to_env(self) -> TokEnv {
        Arc::new(self)
    }
}

impl<M: Model + Clone + serde::Serialize + Send + Sync + 'static> TokenizerEnv
    for ByteTokenizerEnv<M>
{
    fn tok_trie(&self) -> &TokTrie {
        &self.tok_trie
    }

    /// Tokenizes raw bytes using trie-based greedy fallback to HuggingFace encoding.
    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.tok_trie.tokenize_with_greedy_fallback(s, |s| {
            self.tokenizer
                .hf_tokenizer
                .encode(s, false)
                .expect("tokenizer error")
                .get_ids()
                .to_vec()
        })
    }

    /// Like [`tokenize_bytes`](Self::tokenize_bytes), but also recognizes special tokens registered in the trie.
    fn tokenize_bytes_special(&self, s: &[u8]) -> Vec<TokenId> {
        self.tok_trie.tokenize_with_greedy_fallback(s, |s| {
            self.tok_trie.tokenize_with_special(s, |s| {
                self.tokenizer
                    .hf_tokenizer
                    .encode(s, false)
                    .expect("tokenizer error")
                    .get_ids()
                    .to_vec()
            })
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn backend_extent_preflight_refuses_huge_compact_projection_before_dense_headers() -> Result<()>
    {
        let document = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"WordLevel","vocab":{"unknown":2,"forty":40,"input":200},"unk_token":"unknown"}}"#;
        let raw = || -> Result<_> {
            ByteTokenizer::from_tokenizer(
                Tokenizer::from_bytes(document.as_bytes())
                    .map_err(|error| anyhow!(error.to_string()))?,
            )
        };
        let model = raw()?;
        assert_eq!(model.inventory().len(), 3);
        let before = DENSE_PROJECTIONS.with(std::cell::Cell::get);
        let error = model
            .projected_vocabulary(u32::MAX as usize)
            .err()
            .expect("explicit unsupported extent must not allocate dense headers");
        assert!(error.to_string().contains("24-bit"));
        let error = ByteTokenizerEnv::new(raw()?, u32::MAX as usize)
            .err()
            .expect("public environment must preflight before projection");
        assert!(error.to_string().contains("24-bit"));
        assert_eq!(DENSE_PROJECTIONS.with(std::cell::Cell::get), before);
        assert_eq!(
            validate_toktrie_extent(TOKTRIE_TOKEN_CAPACITY, 0)?,
            TOKTRIE_TOKEN_CAPACITY
        );
        assert!(validate_toktrie_extent(TOKTRIE_TOKEN_CAPACITY, 1).is_err());
        for width in [41, 64] {
            let projected = model.projected_vocabulary(width)?;
            assert_eq!(projected.ids.ids(), &[2, 40]);
            assert_eq!(projected.token_bytes[40], b"forty");
        }
        assert_eq!(
            ByteTokenizerEnv::new(raw()?, 64)?
                .generated_inventory()
                .ids(),
            &[2, 40]
        );
        Ok(())
    }

    use super::*;
    use std::str::FromStr;
    use tokenizers::Tokenizer;

    #[test]
    fn raw_environment_disables_bytelevel_prefix_without_mutating_canonical_encoder() {
        let document = serde_json::json!({"version":"1.0", "truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,"post_processor":null,
            "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":false},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model":{"type":"BPE","vocab":{"Ġ":0,"a":1},"merges":[],"byte_fallback":false}});
        let original = Tokenizer::from_bytes(serde_json::to_vec(&document).unwrap()).unwrap();
        assert_eq!(original.encode("a", false).unwrap().get_ids(), &[0, 1]);
        let raw = ByteTokenizer::from_tokenizer(original.clone()).unwrap();
        assert_eq!(raw.hf_tokenizer.encode("a", false).unwrap().get_ids(), &[1]);
        let env = ByteTokenizerEnv::new(raw, 2).unwrap();
        assert_eq!(env.tokenize_bytes(b"a"), vec![1]);
        assert_eq!(original.encode("a", false).unwrap().get_ids(), &[0, 1]);
    }

    #[test]
    fn sparse_environment_requires_explicit_extent_and_roles_do_not_imply_row_count() -> Result<()>
    {
        let document = serde_json::json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,"post_processor":null,
            "pre_tokenizer":{"type":"WhitespaceSplit"},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"c":2,"":4,"b":12,"z":40},"unk_token":"[UNK]"}});
        let raw = || ByteTokenizer::from_json_bytes(&serde_json::to_vec(&document).unwrap());
        let wide = ByteTokenizerEnv::new(raw()?, 41)?;
        assert_eq!(wide.generated_inventory().ids(), &[0, 1, 2, 4, 12, 40]);
        assert!(
            wide.generated_inventory().contains(4),
            "actual empty piece is defined"
        );
        assert!(
            !wide.generated_inventory().contains(5),
            "absent row is not empty token"
        );
        assert_eq!(
            wide.tokenize_bytes(b"z"),
            vec![40],
            "explicit output extent retains sparse high language"
        );
        let narrow = ByteTokenizerEnv::new(raw()?, 7)?;
        assert_eq!(narrow.generated_inventory().ids(), &[0, 1, 2, 4]);
        assert!(!narrow.generated_inventory().contains(12));
        assert_eq!(
            narrow
                .tokenizer
                .hf_tokenizer
                .encode("b", false)
                .unwrap()
                .get_ids(),
            &[12],
            "narrow output does not crop input encoder"
        );
        let erased = raw()?.into_tok_env(41)?;
        assert_eq!(erased.tokenize_bytes(b"z"), vec![40]);
        assert!(ByteTokenizerEnv::new(raw()?, 0).is_err());

        let model = raw()?;
        let ids = model.inventory().clone();
        let token_bytes = model
            .decoded_rows()
            .map(|(_, bytes)| bytes.to_vec())
            .collect();
        let declared = ByteTokenizer::from_tokenizer_with_vocabulary(
            model.hf_tokenizer,
            DecodedVocabulary {
                ids,
                token_bytes,
                roles: DecodedTokenRoles {
                    tok_eos: 40,
                    tok_bos: Some(12),
                    ..DecodedTokenRoles::default()
                },
            },
        )?;
        assert_eq!(
            declared.inventory().len(),
            6,
            "compact row count is not a numeric ID bound"
        );
        assert_eq!(declared.eos_tokens(), vec![40]);
        let full = declared.projected_vocabulary(41)?;
        assert_eq!(full.info.vocab_size, 41);
        assert_eq!(full.info.tok_eos, 40);
        assert_eq!(full.info.tok_bos, Some(12));
        let small = declared.projected_vocabulary(7)?;
        assert_eq!(small.info.vocab_size, 7);
        assert_eq!(small.info.tok_eos, toktrie::INVALID_TOKEN);
        assert_eq!(small.info.tok_bos, None);
        assert_eq!(declared.token_piece(40)?, b"z");
        Ok(())
    }

    const MINIMAL_TOKENIZER_JSON: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "vocab": {
                "a": 0
            },
            "merges": []
        }
    }"#;

    #[test]
    fn tokenize_special_respects_toktrie_specials() {
        let hf_tokenizer = Tokenizer::from_str(MINIMAL_TOKENIZER_JSON).unwrap();
        let roles = DecodedTokenRoles {
            tok_eos: 0,
            ..DecodedTokenRoles::default()
        };
        let mut token_bytes = vec![b"a".to_vec()];
        let mut special_bytes = Vec::new();
        special_bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
        special_bytes.extend_from_slice(b"<|end|>");
        token_bytes.push(special_bytes);
        let tokenizer = ByteTokenizer {
            hf_model: "test".to_string(),
            hf_tokenizer: hf_tokenizer.into_inner(),
            roles,
            token_bytes,
            inventory: tokenizers::TokenIdInventory::from_ids([0, 1]),
            eos_tokens_extra: Vec::new(),
        };
        let env = ByteTokenizerEnv::new(tokenizer, 2).unwrap();
        let special_id = env.tok_trie().get_special_token("<|end|>").unwrap();
        assert_eq!(env.tokenize("<|end|>"), Vec::<TokenId>::new());
        let tokens = env.tokenize_special("<|end|>");
        assert_eq!(
            tokens,
            vec![special_id],
            "got: {:?}, want: {:?}",
            tokens,
            vec![special_id]
        );
    }

    use rstest::rstest;

    #[rstest]
    #[case::metaspace_always_top_level(
        r#"null"#,
        r#"{
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "always",
            "split": false
        }"#
    )]
    #[case::metaspace_always_nested_in_sequence(
        r#"null"#,
        r#"{
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": "always",
                    "split": false
                }
            ]
        }"#
    )]
    #[case::metaspace_first_top_level(
        r#"null"#,
        r#"{
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "first",
            "split": false
        }"#
    )]
    #[case::metaspace_first_nested_in_sequence(
        r#"null"#,
        r#"{
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": "first",
                    "split": false
                }
            ]
        }"#
    )]
    #[case::prepend_normalizer_top_level(
        r#"{
            "type": "Prepend",
            "prepend": "▁"
        }"#,
        r#"null"#
    )]
    #[case::prepend_normalizer_nested_in_sequence(
        r#"{
            "type": "Sequence",
            "normalizers": [
                {
                    "type": "Prepend",
                    "prepend": "▁"
                }
            ]
        }"#,
        r#"null"#
    )]
    fn test_tokenizer_fixes(#[case] normalizer: &str, #[case] pre_tokenizer: &str) {
        let tokenizer_json = format!(
            r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": {normalizer},
            "pre_tokenizer": {pre_tokenizer},
            "post_processor": null,
            "decoder": {{
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true
            }},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "vocab": {{
                    "▁a": 0,
                    "▁>": 1,
                    "a": 2,
                    ">": 3,
                    "▁": 4
                }},
                "merges": [
                    "▁ a",
                    "▁ >"
                ]
            }}
        }}"#
        );

        let hf_tokenizer = Tokenizer::from_str(&tokenizer_json).unwrap();

        // Before fix: tokenizer would add unwanted ▁ prefix
        let before_encoded = hf_tokenizer.encode("a>", false).unwrap();
        let before_ids = before_encoded.get_ids();
        assert_eq!(before_ids, vec![0, 3], "Before fix: expected [▁a, >]");

        // Create ByteTokenizer which should apply the fixes
        let tokenizer = ByteTokenizer::from_tokenizer(hf_tokenizer).unwrap();

        // After fix: tokenizer should NOT add unwanted prefixes
        let after_encoded = tokenizer.hf_tokenizer.encode("a>", false).unwrap();
        let after_ids = after_encoded.get_ids();
        assert_eq!(after_ids, vec![2, 3], "After fix: expected [a, >]");
    }

    #[rstest]
    #[case::byte_level_top_level(
        r#"{
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": true,
        "use_regex": true
    }"#
    )]
    #[case::byte_level_in_sequence(
        r#"{
        "type": "Sequence",
        "decoders": [{
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        }]
    }"#
    )]
    #[case::byte_fallback_top_level(
        r#"{
        "type": "ByteFallback"
    }"#
    )]
    #[case::byte_fallback_in_sequence(
        r#"{
        "type": "Sequence",
        "decoders": [
            { "type": "ByteFallback" },
            { "type": "Fuse" }
        ]
    }"#
    )]
    #[case::byte_fallback_in_nested_sequence(
        r#"{
        "type": "Sequence",
        "decoders": [{
            "type": "Sequence",
            "decoders": [
                { "type": "ByteFallback" },
                { "type": "Fuse" }
            ]
        }]
    }"#
    )]
    fn test_decoder_detection(#[case] decoder: &str) {
        let tokenizer_json = format!(
            r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {{
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true
            }},
            "post_processor": null,
            "decoder": {decoder},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "vocab": {{
                    "a": 0
                }},
                "merges": []
            }}
        }}"#
        );

        let hf_tokenizer = Tokenizer::from_str(&tokenizer_json).unwrap();
        ByteTokenizer::from_tokenizer(hf_tokenizer).expect("decoder type should be detected");
    }

    #[rstest]
    #[case::replace_space_top_level(
        r#"{
        "type": "Sequence",
        "decoders": [
            { "type": "ByteFallback" },
            { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
            { "type": "Fuse" }
        ]
    }"#
    )]
    #[case::replace_space_in_nested_sequence(
        r#"{
        "type": "Sequence",
        "decoders": [{
            "type": "Sequence",
            "decoders": [
                { "type": "ByteFallback" },
                { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
                { "type": "Fuse" }
            ]
        }]
    }"#
    )]
    fn test_decoder_space_char(#[case] decoder: &str) {
        let tokenizer_json = format!(
            r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {{
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true
            }},
            "post_processor": null,
            "decoder": {decoder},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "vocab": {{
                    "▁hello": 0
                }},
                "merges": []
            }}
        }}"#
        );

        let hf_tokenizer = Tokenizer::from_str(&tokenizer_json).unwrap();
        let bt =
            ByteTokenizer::from_tokenizer(hf_tokenizer).expect("decoder type should be detected");
        assert_eq!(
            bt.token_bytes[0], b" hello",
            "space_ch replacement should convert ▁ to space"
        );
    }
}
