//! Minimal Hugging Face tokenizer adapter.

use std::{path::Path, sync::Arc};
pub use tokenizers::TokenIdInventory;

use crate::{ModelIoError, Result};
use serde_json::Value;
#[path = "tokenizer_string_bound.rs"]
mod string_bound;

/// Executable tokenizer program with the runtime's explicit model registry.
type TokenizerPipeline = tokenizers::TokenizerImpl<
    super::tokenizer_model::RuntimeModel,
    tokenizers::NormalizerWrapper,
    tokenizers::PreTokenizerWrapper,
    tokenizers::PostProcessorWrapper,
    tokenizers::DecoderWrapper,
>;

/// Model program plus its declared token-event decode semantics.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct TokenizerProgram(TokenizerPipeline);
impl AsRef<TokenizerPipeline> for TokenizerProgram {
    fn as_ref(&self) -> &TokenizerPipeline {
        &self.0
    }
}
impl std::ops::Deref for TokenizerProgram {
    type Target = TokenizerPipeline;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::ops::DerefMut for TokenizerProgram {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl TokenizerProgram {
    /// Resolve event-level decoding without rebuilding a tokenizer or vocabulary.
    pub fn token_event_decode_contract(&self) -> Option<crate::TokenEventDecodeContract<'_>> {
        match self.0.get_model() {
            crate::RuntimeModel::SentencePiece(model) => {
                crate::TokenEventDecodeContract::new(model)
            }
            crate::RuntimeModel::GgufByteBpe(model) => crate::TokenEventDecodeContract::new(model),
            _ => None,
        }
    }

    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> tokenizers::Result<Self> {
        TokenizerPipeline::from_bytes(bytes).map(Self)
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
            crate::SpecialTokenVisibility::Skip => self.0.decode(ids, true),
            crate::SpecialTokenVisibility::Preserve => self.0.decode(ids, false),
            crate::SpecialTokenVisibility::Selected(preserved) => {
                let added = self.0.get_added_vocabulary();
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
                self.0.decode(&visible, false)
            }
        }
    }
}

/// Independent controls for inserted and recognized special tokens.
#[derive(Debug, Clone, Copy)]
pub struct TokenizationOptions {
    /// Apply the tokenizer's BOS/EOS post-processing.
    pub add_special: bool,
    /// Recognize special-token spellings in input instead of treating them as text.
    pub parse_special: bool,
}
impl Default for TokenizationOptions {
    fn default() -> Self {
        Self {
            add_special: false,
            parse_special: true,
        }
    }
}

/// Shared immutable HuggingFace tokenizer and its cached source facts. Wrapper
/// clones share the physical vocabulary/model; changing a per-request encode
/// policy still explicitly forks the third-party tokenizer through Cow. This
/// avoids repeated model copies, not a fully managed tokenizer-load/RSS claim.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Arc<TokenizerProgram>,
    identity: Arc<()>,
    legacy_eos_token_ids: Vec<u32>,
    maximum_stored_string_bytes: usize,
    canonical_serialized_bytes: u64,
    token_id_inventory: tokenizers::TokenIdInventory,
}

/// Only invoked at immutable tokenizer construction. A BPE serializer can
/// materialize merge ordering internally; never call it from request preflight.
fn canonical_size(inner: &TokenizerProgram) -> serde_json::Result<u64> {
    struct Counter(u64);
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0=self.0.checked_add(u64::try_from(bytes.len()).map_err(std::io::Error::other)?).ok_or_else(||std::io::Error::other("canonical tokenizer serialized size exceeds u64; reduce the vocabulary/merge table"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    serde_json::to_writer(&mut counter, inner)?;
    Ok(counter.0)
}

impl Tokenizer {
    /// Load a tokenizer from a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let source = std::fs::read(path).map_err(|error| {
            ModelIoError::Tokenizer(format!(
                "read tokenizer JSON at {}: {error}; verify this file is readable",
                path.display()
            ))
        })?;
        let origin = format!("at {}", path.display());
        let inner = Self::parse_json(&source, &origin)?;
        let legacy_eos_token_ids = load_legacy_eos_token_ids(path, &inner)?;
        Self::from_parsed_json(&source, inner, legacy_eos_token_ids, &origin)
    }

    /// Construct from admitted in-memory HF tokenizer JSON without filesystem
    /// reads or temporary files. `source_label` identifies the container/key
    /// in load errors. The model declares numeric special-token facts separately;
    /// this source has no file-side legacy EOS inference.
    ///
    /// Parsing owns the resulting model. The borrowed source can be dropped or
    /// changed after construction; clones share the immutable parsed model and
    /// its cached facts. Third-party load/serialization scratch remains the same
    /// opaque load boundary as file construction, not full managed RSS.
    pub fn from_json_bytes(source: &[u8], source_label: &str) -> Result<Self> {
        if source_label.trim().is_empty() {
            return Err(ModelIoError::InvalidArgument(
                "tokenizer JSON source_label is empty; identify the container and metadata key"
                    .into(),
            ));
        }
        let origin = format!("from {source_label}");
        let inner = Self::parse_json(source, &origin)?;
        Self::from_parsed_json(source, inner, Vec::new(), &origin)
    }

    fn parse_json(source: &[u8], origin: &str) -> Result<TokenizerProgram> {
        TokenizerProgram::from_bytes(source).map_err(|error| {
            ModelIoError::Tokenizer(format!(
                "parse tokenizer JSON {origin}: {error}; repair the tokenizer configuration or use a matching tokenizers format"
            ))
        })
    }

    fn from_parsed_json(
        source: &[u8],
        inner: TokenizerProgram,
        legacy_eos_token_ids: Vec<u32>,
        origin: &str,
    ) -> Result<Self> {
        let maximum_stored_string_bytes = string_bound::maximum(source);
        let canonical_serialized_bytes = canonical_size(&inner).map_err(|error| {
            ModelIoError::Tokenizer(format!(
                "count exact canonical tokenizer JSON {origin} during load: {error}; repair the tokenizer or reduce its vocabulary/merge table"
            ))
        })?;
        let token_id_inventory =
            tokenizers::TokenIdInventory::from_ids(inner.get_vocab(true).into_values());
        Ok(Self {
            token_id_inventory,
            maximum_stored_string_bytes,
            canonical_serialized_bytes,
            inner: Arc::new(inner),
            identity: Arc::new(()),
            legacy_eos_token_ids,
        })
    }

    /// Stable process-local identity token for this loaded immutable tokenizer.
    /// Clones share the same identity; caches retain only a weak handle so
    /// unloaded tokenizers are never aliased or leaked.
    pub fn program_identity(&self) -> (usize, std::sync::Weak<()>) {
        (
            Arc::as_ptr(&self.identity) as usize,
            Arc::downgrade(&self.identity),
        )
    }

    /// Largest prefix `0..N` in which every token ID has a vocabulary spelling.
    /// Aliases do not enlarge it; sparse input-only IDs do not create holes in
    /// a model's smaller output head. Computed during immutable tokenizer load
    /// (the existing opaque third-party load boundary); reading it allocates
    /// no vocabulary strings or metadata on a request path.
    pub fn contiguous_token_id_prefix_len(&self) -> usize {
        self.token_id_inventory.contiguous_prefix_len()
    }

    /// Actual defined IDs, shared by clones. Count is never an ID upper bound.
    pub fn token_id_inventory(&self) -> &tokenizers::TokenIdInventory {
        &self.token_id_inventory
    }
    pub fn maximum_token_id(&self) -> Option<u32> {
        self.token_id_inventory.maximum_id()
    }

    /// Upper bound on one raw vocabulary/added-token String clone. Computed
    /// once from the exact canonical JSON source when this tokenizer loads.
    pub fn maximum_stored_string_bytes(&self) -> usize {
        self.maximum_stored_string_bytes
    }

    /// Exact canonical JSON size, including defaults and escaping. Computed
    /// once while loading the immutable tokenizer; reading this fact allocates
    /// nothing. The third-party serializer's one-time merge-ordering scratch
    /// remains part of the opaque tokenizer-load boundary, not a fully managed
    /// load/RSS claim.
    pub fn canonical_serialized_bytes(&self) -> u64 {
        self.canonical_serialized_bytes
    }

    /// Encode text with an explicit special-token policy without mutating shared state.
    pub fn encode_with_options(
        &self,
        content: &str,
        options: TokenizationOptions,
    ) -> Result<Vec<u32>> {
        let mut tokenizer = std::borrow::Cow::Borrowed(self.inner.as_ref());
        let treat_special_as_text = !options.parse_special;
        // Cow borrows the actual immutable tokenizer, never an Arc which could
        // be shallow-cloned and then mutated. A differing policy deep-clones
        // only this request's third-party workspace and leaves shared facts valid.
        if tokenizer.get_encode_special_tokens() != treat_special_as_text {
            tokenizer
                .to_mut()
                .set_encode_special_tokens(treat_special_as_text);
        }
        tokenizer
            .encode(content, options.add_special)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|err| {
                ModelIoError::Tokenizer(format!(
                    "text encoding with add_special={} and parse_special={} failed: {err}",
                    options.add_special, options.parse_special
                ))
            })
    }

    /// Encode a prompt to token ids, including model-defined special tokens.
    ///
    /// Chat templates usually emit `bos_token` themselves, while the tokenizer's
    /// post-processor prepends the same token again. Feeding a duplicated BOS to
    /// the model corrupts the very first attention step and derails generation,
    /// so drop the extra copy when the post-processor produced one.
    pub fn encode(&self, prompt: &str) -> Result<Vec<u32>> {
        let ids = self.encode_inner(prompt, true)?;
        if ids.len() < 2 || ids[0] != ids[1] {
            return Ok(ids);
        }
        let plain = self.encode_inner(prompt, false)?;
        if plain.first() == ids.first() && ids.len() == plain.len() + 1 {
            return Ok(plain);
        }
        Ok(ids)
    }

    fn encode_inner(&self, prompt: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(prompt, add_special_tokens)
            .map_err(|err| ModelIoError::Tokenizer(err.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Encode a prompt to `i64` ids for ORT `input_ids` tensors.
    pub fn encode_i64(&self, prompt: &str) -> Result<Vec<i64>> {
        self.encode(prompt)
            .map(|ids| ids.into_iter().map(i64::from).collect())
    }

    /// Decode token ids to text, skipping special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, true)
            .map_err(|err| ModelIoError::Tokenizer(err.to_string()))
    }

    /// Decode token ids to text, preserving special tokens such as ChatML tags.
    pub fn decode_with_special_tokens(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|err| ModelIoError::Tokenizer(err.to_string()))
    }

    /// Decode with selected visible special IDs without discarding token events.
    pub fn decode_with_preserved_tokens(
        &self,
        ids: &[u32],
        preserved: &std::collections::BTreeSet<u32>,
    ) -> Result<String> {
        self.inner.decode_with_visibility(ids,crate::SpecialTokenVisibility::Selected(preserved)).map_err(|error|ModelIoError::Tokenizer(format!("decode token history with selected special IDs: {error}; provide vocabulary-valid IDs and the complete decoder metadata")))
    }

    /// Decode `i64` ORT token ids to text, skipping special tokens.
    pub fn decode_i64(&self, ids: &[i64]) -> Result<String> {
        let ids = ids
            .iter()
            .map(|&id| {
                u32::try_from(id).map_err(|_| {
                    ModelIoError::InvalidArgument(format!("token id out of u32 range: {id}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.decode(&ids)
    }

    /// Decode `i64` ORT token ids to text, preserving special tokens.
    pub fn decode_i64_with_special_tokens(&self, ids: &[i64]) -> Result<String> {
        let ids = ids
            .iter()
            .map(|&id| {
                u32::try_from(id).map_err(|_| {
                    ModelIoError::InvalidArgument(format!("token id out of u32 range: {id}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.decode_with_special_tokens(&ids)
    }

    /// Look up any token string in the tokenizer vocabulary.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// EOS ids inferred for inference-metadata documents predating v1.2.
    ///
    /// New packages declare numeric token facts in inference metadata. This
    /// compatibility value exists only so older packages retain their original
    /// generation behavior while they are migrated.
    pub fn legacy_eos_token_ids(&self) -> &[u32] {
        &self.legacy_eos_token_ids
    }

    /// Access the underlying tokenizer for advanced callers.
    pub fn inner(&self) -> &TokenizerProgram {
        self.inner.as_ref()
    }
}

fn load_legacy_eos_token_ids(path: &Path, tokenizer: &TokenizerProgram) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    let model_dir = path.parent().unwrap_or_else(|| Path::new("."));

    let generation_config = model_dir.join("generation_config.json");
    if generation_config.is_file() {
        let value = read_json_file(&generation_config)?;
        collect_generation_eos_ids(value.get("eos_token_id"), &mut ids);
    }

    let tokenizer_config = model_dir.join("tokenizer_config.json");
    if tokenizer_config.is_file() {
        let value = read_json_file(&tokenizer_config)?;
        if let Some(token) = value.get("eos_token").and_then(eos_token_string) {
            push_unique_token_id(&mut ids, tokenizer, token);
        }
    }

    if ids.is_empty() {
        for token in ["<|endoftext|>", "</s>", "<eos>", "[EOS]"] {
            push_unique_token_id(&mut ids, tokenizer, token);
        }
    }

    Ok(ids)
}

fn read_json_file(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|source| ModelIoError::Context {
        operation: format!(
            "read tokenizer metadata JSON at {}; verify the sidecar exists and is readable",
            path.display()
        ),
        source: Box::new(ModelIoError::Io(source)),
    })?;
    serde_json::from_str(&text).map_err(|err| {
        ModelIoError::InvalidArgument(format!("invalid JSON in {}: {err}", path.display()))
    })
}

fn collect_generation_eos_ids(value: Option<&Value>, ids: &mut Vec<u32>) {
    match value {
        Some(Value::Number(number)) => {
            if let Some(id) = number.as_u64().and_then(|id| u32::try_from(id).ok()) {
                push_unique_id(ids, id);
            }
        }
        Some(Value::Array(values)) => {
            for value in values {
                collect_generation_eos_ids(Some(value), ids);
            }
        }
        _ => {}
    }
}

fn eos_token_string(value: &Value) -> Option<&str> {
    match value {
        Value::String(token) => Some(token),
        Value::Object(map) => map.get("content").and_then(Value::as_str),
        _ => None,
    }
}

fn push_unique_token_id(ids: &mut Vec<u32>, tokenizer: &TokenizerProgram, token: &str) {
    if let Some(id) = tokenizer.token_to_id(token) {
        push_unique_id(ids, id);
    }
}

fn push_unique_id(ids: &mut Vec<u32>, id: u32) {
    if !ids.contains(&id) {
        ids.push(id);
    }
}

#[cfg(test)]
mod tokenization_policy_tests {
    use super::*;
    #[test]
    fn wrapper_clones_share_physical_immutable_tokenizer_and_cached_facts()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let tokenizer = Tokenizer::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        ))?;
        let expected = tokenizer.decode(&[4, 5])?;
        let serialized = tokenizer.canonical_serialized_bytes();
        let maximum = tokenizer.maximum_stored_string_bytes();
        let clone = tokenizer.clone();
        assert!(Arc::ptr_eq(&tokenizer.inner, &clone.inner));
        assert!(
            std::ptr::eq(tokenizer.inner().get_model(), clone.inner().get_model()),
            "the actual model/vocabulary must be shared, not just a wrapper identity"
        );
        assert_eq!(clone.canonical_serialized_bytes(), serialized);
        assert_eq!(clone.maximum_stored_string_bytes(), maximum);
        assert_eq!(
            clone.legacy_eos_token_ids(),
            tokenizer.legacy_eos_token_ids()
        );
        drop(tokenizer);
        assert_eq!(clone.decode(&[4, 5])?, expected);
        assert_eq!(clone.canonical_serialized_bytes(), serialized);
        Ok(())
    }

    #[test]
    fn cached_canonical_size_includes_defaults_escaping_and_survives_source_change()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let scratch = tempfile::tempdir()?;
        let path = scratch.path().join("tokenizer.json");
        let source = serde_json::to_vec(
            &serde_json::json!({"version":"1.0","added_tokens":[],"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"a\n\"":3},"merges":[["a","b"]]}}),
        )?;
        std::fs::write(&path, &source)?;
        let tokenizer = Tokenizer::from_file(&path)?;
        let actual = serde_json::to_vec(tokenizer.inner())?;
        assert_eq!(
            tokenizer.canonical_serialized_bytes(),
            u64::try_from(actual.len())?
        );
        assert_ne!(
            actual.len(),
            source.len(),
            "canonical defaults make source length an invalid substitute for the exact count"
        );
        std::fs::write(&path, b"not valid JSON")?;
        for _ in 0..100 {
            assert_eq!(
                tokenizer.canonical_serialized_bytes(),
                u64::try_from(actual.len())?
            );
        }
        let cloned = tokenizer.clone();
        assert_eq!(
            cloned.canonical_serialized_bytes(),
            u64::try_from(serde_json::to_vec(cloned.inner())?.len())?
        );
        Ok(())
    }

    #[test]
    fn inserted_and_parsed_special_tokens_are_independent_and_request_local() {
        let mut json: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        json["added_tokens"] = serde_json::json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        let inner = TokenizerProgram::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
        let tokenizer = Tokenizer {
            token_id_inventory: tokenizers::TokenIdInventory::from_ids(
                inner.get_vocab(true).into_values(),
            ),
            maximum_stored_string_bytes: string_bound::maximum(&serde_json::to_vec(&json).unwrap()),
            canonical_serialized_bytes: canonical_size(&inner).unwrap(),
            inner: Arc::new(inner),
            identity: Arc::new(()),
            legacy_eos_token_ids: vec![3],
        };
        let clone = tokenizer.clone();
        assert!(
            Arc::ptr_eq(&tokenizer.inner, &clone.inner),
            "wrapper clones must share the physical immutable tokenizer/model"
        );
        assert!(std::ptr::eq(tokenizer.inner(), clone.inner()));
        assert_eq!(
            clone.canonical_serialized_bytes(),
            tokenizer.canonical_serialized_bytes()
        );
        assert_eq!(
            clone.maximum_stored_string_bytes(),
            tokenizer.maximum_stored_string_bytes()
        );
        let text = "hellotok31world";
        assert_eq!(
            tokenizer
                .encode_with_options(text, TokenizationOptions::default())
                .unwrap(),
            vec![4, 31, 5]
        );
        assert_eq!(
            tokenizer
                .encode_with_options(
                    text,
                    TokenizationOptions {
                        parse_special: false,
                        ..Default::default()
                    }
                )
                .unwrap(),
            vec![1]
        );
        assert_eq!(
            tokenizer
                .encode_with_options(
                    text,
                    TokenizationOptions {
                        add_special: true,
                        ..Default::default()
                    }
                )
                .unwrap(),
            vec![2, 4, 31, 5, 3]
        );
        std::thread::scope(|threads| {
            let literal = clone.clone();
            threads.spawn(move || {
                for _ in 0..16 {
                    assert_eq!(
                        literal
                            .encode_with_options(
                                text,
                                TokenizationOptions {
                                    parse_special: false,
                                    ..Default::default()
                                }
                            )
                            .unwrap(),
                        [1]
                    );
                }
            });
            let recognized = clone.clone();
            threads.spawn(move || {
                for _ in 0..16 {
                    assert_eq!(
                        recognized
                            .encode_with_options(text, TokenizationOptions::default())
                            .unwrap(),
                        [4, 31, 5]
                    );
                }
            });
        });
        assert!(Arc::ptr_eq(&tokenizer.inner, &clone.inner));
        assert!(!clone.inner.get_encode_special_tokens());
        assert_eq!(
            clone.decode(&[4, 31, 5]).unwrap(),
            tokenizer.decode(&[4, 31, 5]).unwrap()
        );
        assert!(!tokenizer.inner.get_encode_special_tokens());
        assert_eq!(
            tokenizer
                .encode_with_options(text, TokenizationOptions::default())
                .unwrap(),
            vec![4, 31, 5]
        );
    }
    #[test]
    fn cached_token_id_prefix_handles_aliases_and_input_only_sparse_ids() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        let mut json = serde_json::json!({"version":"1.0","added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"zero":0,"alias":0,"one":1,"input-only":10},"unk_token":"zero"}});
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        let first = Tokenizer::from_file(&path).unwrap();
        let clone = first.clone();
        assert_eq!(first.contiguous_token_id_prefix_len(), 2);
        assert_eq!(clone.contiguous_token_id_prefix_len(), 2);
        assert!(Arc::ptr_eq(&first.inner, &clone.inner));
        json["model"]["vocab"]["two"] = serde_json::json!(2);
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        let reloaded = Tokenizer::from_file(path).unwrap();
        assert_eq!(reloaded.contiguous_token_id_prefix_len(), 3);
        assert_eq!(
            clone.contiguous_token_id_prefix_len(),
            2,
            "a later file edit cannot rewrite the active immutable tokenizer's authority"
        );
    }
}

#[cfg(test)]
mod in_memory_source_tests {
    use super::*;

    #[test]
    fn in_memory_json_preserves_policy_and_cached_facts_after_source_drop() {
        let mut document: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        document["added_tokens"] = serde_json::json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        let mut source = serde_json::to_vec(&document).unwrap();
        let tokenizer =
            Tokenizer::from_json_bytes(&source, "model.gguf#tokenizer.huggingface.json").unwrap();
        let clone = tokenizer.clone();
        assert!(Arc::ptr_eq(&tokenizer.inner, &clone.inner));
        assert!(tokenizer.legacy_eos_token_ids().is_empty());
        assert_eq!(tokenizer.contiguous_token_id_prefix_len(), 32);
        assert_eq!(
            tokenizer.maximum_stored_string_bytes(),
            string_bound::maximum(&source)
        );
        let canonical = tokenizer.canonical_serialized_bytes();
        assert_eq!(
            canonical,
            serde_json::to_vec(tokenizer.inner()).unwrap().len() as u64
        );
        source.fill(b'?');
        drop(source);
        drop(document);
        assert_eq!(
            tokenizer
                .encode_with_options("hellotok31world", TokenizationOptions::default())
                .unwrap(),
            [4, 31, 5]
        );
        assert_eq!(
            tokenizer
                .encode_with_options(
                    "hello world",
                    TokenizationOptions {
                        add_special: true,
                        parse_special: true
                    }
                )
                .unwrap(),
            [2, 4, 5, 3]
        );
        let literal = tokenizer
            .encode_with_options(
                "hellotok31world",
                TokenizationOptions {
                    add_special: false,
                    parse_special: false,
                },
            )
            .unwrap();
        assert!(!literal.contains(&31));
        assert_eq!(
            clone
                .encode_with_options("hellotok31world", TokenizationOptions::default())
                .unwrap(),
            [4, 31, 5]
        );
        assert_eq!(clone.canonical_serialized_bytes(), canonical);
        assert!(Arc::ptr_eq(&tokenizer.inner, &clone.inner));
    }

    #[test]
    fn in_memory_json_never_uses_file_sidecars_or_legacy_eos_spellings() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        let source = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        ));
        std::fs::write(&path, source).unwrap();
        std::fs::write(
            root.path().join("generation_config.json"),
            br#"{"eos_token_id":[31,3]}"#,
        )
        .unwrap();
        let file = Tokenizer::from_file(&path).unwrap();
        assert_eq!(file.legacy_eos_token_ids(), [31, 3]);
        let bytes = Tokenizer::from_json_bytes(source, &path.display().to_string()).unwrap();
        assert!(bytes.legacy_eos_token_ids().is_empty());
        assert_eq!(
            bytes.encode("hello world").unwrap(),
            file.encode("hello world").unwrap()
        );
        assert_eq!(
            bytes.canonical_serialized_bytes(),
            file.canonical_serialized_bytes()
        );
        // A label is diagnostic context, not permission to touch a path.
        std::fs::remove_file(&path).unwrap();
        std::fs::write(root.path().join("generation_config.json"), b"invalid JSON").unwrap();
        let fresh = Tokenizer::from_json_bytes(source, &path.display().to_string()).unwrap();
        assert_eq!(fresh.encode("hello world").unwrap(), [2, 4, 5, 3]);
        assert!(!path.exists());
        assert!(fresh.legacy_eos_token_ids().is_empty());
    }

    #[test]
    fn in_memory_json_errors_name_source_and_allow_a_valid_retry() {
        let label = "broken.gguf#tokenizer.huggingface.json";
        let error = Tokenizer::from_json_bytes(b"not JSON", label)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains(label)
                && error.contains("parse tokenizer JSON")
                && error.contains("repair"),
            "{error}"
        );
        let source = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        ));
        for label in ["", " \n "] {
            let error = Tokenizer::from_json_bytes(source, label)
                .err()
                .unwrap()
                .to_string();
            assert!(
                error.contains("source_label") && error.contains("container"),
                "{error}"
            );
        }
        let valid = Tokenizer::from_json_bytes(source, label).unwrap();
        assert_eq!(valid.encode("hello world").unwrap(), [2, 4, 5, 3]);
    }

    #[test]
    fn tokenizer_sidecar_read_error_retains_path_and_original_io_cause() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("missing-generation-config.json");
        let error = read_json_file(&path).unwrap_err();
        assert!(error.to_string().contains(&path.display().to_string()));
        assert!(error.to_string().contains("readable"));
        let ModelIoError::Context { source, .. } = error else {
            panic!("path context")
        };
        let ModelIoError::Io(source) = *source else {
            panic!("original IO cause")
        };
        assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
    }
}
