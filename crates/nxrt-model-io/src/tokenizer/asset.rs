//! Explicit tokenizer representation and its actual containing artifact.
use crate::{ModelIoError, Result, Tokenizer};
use nxrt_loader::{GgufMetadataValue, gguf_index};
use nxrt_metadata::TokenizerArtifactFormat;
use std::{fs::File, io, path::PathBuf};

use super::gguf::{LoadedGgufTokenizer, vocabulary};

/// A resolved package asset; extensions never choose its parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerAsset {
    pub path: PathBuf,
    pub format: TokenizerArtifactFormat,
}

/// A tokenizer plus validated source numeric generation-role facts.
/// All EOG membership is separate from the primary EOS template selector.
pub struct PreparedGgufTokenizer {
    pub tokenizer: Tokenizer,
    pub facts: nxrt_metadata::TokenFacts,
    pub primary_eos_token_id: Option<u32>,
}
impl std::fmt::Debug for PreparedGgufTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedGgufTokenizer")
            .field("facts", &self.facts)
            .field("primary_eos_token_id", &self.primary_eos_token_id)
            .finish_non_exhaustive()
    }
}
impl TokenizerAsset {
    /// Resolve an ordinary standalone JSON file, including its legacy sidecars.
    pub fn json_file(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            format: TokenizerArtifactFormat::HuggingFaceJson,
        }
    }

    /// Load the declared representation. Header staging and third-party JSON
    /// parsing currently share the tokenizer constructor's opaque allocation
    /// boundary; this API does not claim complete Host/process accounting.
    pub fn load(&self) -> Result<Tokenizer> {
        self.load_inner().map_err(|source| ModelIoError::Context {
            operation: format!("load {:?} tokenizer asset '{}'; verify the declared format and restore its complete source", self.format, self.path.display()),
            source: Box::new(source),
        })
    }

    /// Construct from the exact admitted GGUF bytes used for facts and keyed
    /// weights. This performs no path open and applies no JSON-file sidecars.
    /// Tokenizer compiler/vocabulary allocations retain their existing opaque
    /// metadata boundary; the source's grant funds its original mapping only.
    pub fn load_from_gguf_source(
        &self,
        source: &nxrt_loader::AdmittedWeightSource,
    ) -> Result<PreparedGgufTokenizer> {
        let index = source
            .gguf_index()
            .map_err(|error| ModelIoError::BackendExecution {
                backend: "GGUF",
                operation: format!(
                    "inspect admitted tokenizer source {:?}",
                    source.source().logical_label()
                ),
                source: Box::new(error),
            })?;
        self.load_from_gguf_header(&index)
    }
    /// Reuse the canonical index already consumed by recipe-fact preparation.
    pub fn load_from_gguf_header(
        &self,
        index: &nxrt_loader::AdmittedGgufIndex<'_>,
    ) -> Result<PreparedGgufTokenizer> {
        let source = index.source();
        if self.path != source.source().path() {
            return Err(ModelIoError::InvalidArgument(format!(
                "prepared tokenizer asset '{}' does not name admitted source {:?}; construct the asset with the source's canonical path instead of reopening an alias",
                self.path.display(),
                source.source().logical_label()
            )));
        }
        source
            .verify_unchanged()
            .map_err(|error| ModelIoError::BackendExecution {
                backend: "GGUF",
                operation: "verify prepared tokenizer header source".into(),
                source: Box::new(error),
            })?;
        let loaded = self
            .load_gguf_metadata(&index.metadata, source.source().logical_label())
            .map_err(|source_error| ModelIoError::Context {
                operation: format!(
                    "load prepared {:?} tokenizer from admitted GGUF {:?}",
                    self.format,
                    source.source().logical_label()
                ),
                source: Box::new(source_error),
            })?;
        let LoadedGgufTokenizer {
            tokenizer,
            facts,
            primary_eos_token_id,
        } = loaded;
        let facts = facts.map_err(|source_error| ModelIoError::Context {
            operation: format!(
                "resolve generation token facts for admitted GGUF {:?}",
                source.source().logical_label()
            ),
            source: Box::new(source_error),
        })?;
        source
            .verify_unchanged()
            .map_err(|error| ModelIoError::BackendExecution {
                backend: "GGUF",
                operation: "verify immutable prepared tokenizer source before publication".into(),
                source: Box::new(error),
            })?;
        Ok(PreparedGgufTokenizer {
            tokenizer,
            facts,
            primary_eos_token_id,
        })
    }

    fn load_inner(&self) -> Result<Tokenizer> {
        match self.format {
            TokenizerArtifactFormat::HuggingFaceJson => Tokenizer::from_file(&self.path),
            _ => self.load_container(|facts, origin| {
                self.load_gguf_metadata(facts, origin)
                    .map(|loaded| loaded.tokenizer)
            }),
        }
    }
    fn load_gguf_metadata<'a>(
        &self,
        facts: &std::collections::BTreeMap<&'a str, GgufMetadataValue<'a>>,
        origin: &str,
    ) -> Result<LoadedGgufTokenizer> {
        match self.format {
            TokenizerArtifactFormat::HuggingFaceJson=>Err(ModelIoError::InvalidArgument("prepared GGUF source requires gguf_huggingface_json or gguf_vocabulary; standalone JSON files use their own declared asset".into())),
            TokenizerArtifactFormat::GgufHuggingFaceJson=> {
                let key = "tokenizer.huggingface.json";
                let json = match facts.get(key) {
                    Some(GgufMetadataValue::String(json)) => *json,
                    None => return Err(ModelIoError::Tokenizer(format!("GGUF metadata {key:?} is absent; provide embedded Hugging Face JSON or declare gguf_vocabulary for supported raw vocabulary profiles"))),
                    value => return Err(ModelIoError::Tokenizer(format!("GGUF metadata {key:?} must be STRING, got {value:?}; provide embedded Hugging Face JSON or declare the actual vocabulary representation"))),
                };
                let tokenizer=Tokenizer::from_json_bytes(json.as_bytes(),&format!("{origin} metadata {key}"))?;
                let (token_facts,primary_eos_token_id)=vocabulary::generation_facts_for_json(facts,&tokenizer);
                Ok(LoadedGgufTokenizer {tokenizer,facts:token_facts,primary_eos_token_id})
            },
            TokenizerArtifactFormat::GgufVocabulary=>vocabulary::load(facts,origin),
        }
    }

    fn load_container(
        &self,
        parser: impl for<'a> FnOnce(
            &std::collections::BTreeMap<&'a str, GgufMetadataValue<'a>>,
            &str,
        ) -> Result<Tokenizer>,
    ) -> Result<Tokenizer> {
        let file = File::open(&self.path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "GGUF tokenizer source must be a regular file; use a complete package-owned container",
            )
            .into());
        }
        let file_len = metadata.len();
        let header = crate::gguf_inspection::read_header(file, file_len, usize::MAX)?;
        let index =
            gguf_index(&header, file_len).map_err(|source| ModelIoError::BackendExecution {
                backend: "GGUF",
                operation: "inspect tokenizer metadata".into(),
                source: Box::new(source),
            })?;
        parser(&index.metadata, &self.path.display().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    fn string(value: &str) -> Vec<u8> {
        let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
        bytes.extend(value.as_bytes());
        bytes
    }
    fn container(kind: u32, value: &[u8]) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(string("tokenizer.huggingface.json"));
        bytes.extend(kind.to_le_bytes());
        bytes.extend(value);
        bytes
    }
    fn fixture() -> Vec<u8> {
        std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-tokenizer.json"),
        )
        .unwrap()
    }
    #[test]
    fn embedded_json_uses_declared_source_and_survives_container_removal() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("not-a-json-file.data");
        let json = fixture();
        std::fs::write(
            &path,
            container(8, &string(std::str::from_utf8(&json).unwrap())),
        )
        .unwrap();
        std::fs::write(
            root.path().join("tokenizer_config.json"),
            r#"{"eos_token":"hello"}"#,
        )
        .unwrap();
        let asset = TokenizerAsset {
            path: path.clone(),
            format: TokenizerArtifactFormat::GgufHuggingFaceJson,
        };
        let expected = Tokenizer::from_json_bytes(&json, "independent JSON control").unwrap();
        let actual = asset.load().unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            actual.encode("hello world").unwrap(),
            expected.encode("hello world").unwrap()
        );
        assert!(actual.legacy_eos_token_ids().is_empty());
    }
    #[test]
    fn malformed_embedded_metadata_errors_name_asset_and_allow_retry() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("source.gguf");
        let asset = TokenizerAsset {
            path: path.clone(),
            format: TokenizerArtifactFormat::GgufHuggingFaceJson,
        };
        let mut absent = b"GGUF".to_vec();
        absent.extend(3u32.to_le_bytes());
        absent.extend(0u64.to_le_bytes());
        absent.extend(0u64.to_le_bytes());
        for bad in [
            absent,
            container(4, &7u32.to_le_bytes()),
            container(8, &string("not JSON")),
            b"GGUF".to_vec(),
        ] {
            std::fs::write(&path, bad).unwrap();
            let error = asset
                .load()
                .err()
                .expect("malformed embedded source must fail")
                .to_string();
            assert!(error.contains("source.gguf"), "{error}");
        }
        std::fs::write(
            &path,
            container(8, &string(std::str::from_utf8(&fixture()).unwrap())),
        )
        .unwrap();
        assert!(asset.load().is_ok());
    }
    #[test]
    fn canonical_metadata_error_keeps_original_loader_cause() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("invalid-bool.gguf");
        std::fs::write(&path, container(7, &[2])).unwrap();
        let asset = TokenizerAsset {
            path,
            format: TokenizerArtifactFormat::GgufHuggingFaceJson,
        };
        let error = asset.load().err().expect("invalid GGUF bool must fail");
        let mut current: Option<&(dyn std::error::Error + 'static)> = Some(&error);
        let mut original = false;
        while let Some(cause) = current {
            original |= cause.is::<nxrt_loader::LoaderError>();
            current = cause.source();
        }
        assert!(
            original,
            "original canonical loader error must remain in the cause chain: {error}"
        );
        assert!(error.to_string().contains("invalid-bool.gguf"));
    }

    #[test]
    fn canonical_scanner_stages_header_without_reading_trailing_storage() {
        use std::io::Seek;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("container");
        let mut data = container(8, &string(std::str::from_utf8(&fixture()).unwrap()));
        let header_len = data.len();
        data.extend([0x5a; 4096]);
        std::fs::write(&path, data).unwrap();
        let mut file = File::open(&path).unwrap();
        let file_len = file.metadata().unwrap().len();
        let header = crate::gguf_inspection::read_header(&mut file, file_len, usize::MAX).unwrap();
        assert_eq!(header.len(), header_len);
        assert_eq!(file.stream_position().unwrap(), header_len as u64);
        gguf_index(&header, file_len).unwrap();
    }
    #[derive(Debug)]
    struct OpenedPolicy(std::sync::Arc<std::sync::atomic::AtomicUsize>);
    #[derive(Debug)]
    struct OpenedGrant {
        active: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        bytes: usize,
    }
    impl Drop for OpenedGrant {
        fn drop(&mut self) {
            self.active
                .fetch_sub(self.bytes, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl nxrt_memory_api::source_mapping::ExternalMappingAdmission for OpenedPolicy {
        fn reserve(
            &self,
            _: &Path,
            bytes: u64,
        ) -> std::result::Result<
            Box<dyn nxrt_memory_api::source_mapping::ExternalMappingLease>,
            Box<dyn std::error::Error + Send + Sync>,
        > {
            let bytes = usize::try_from(bytes)?;
            self.0.fetch_add(bytes, std::sync::atomic::Ordering::SeqCst);
            Ok(Box::new(OpenedGrant {
                active: std::sync::Arc::clone(&self.0),
                bytes,
            }))
        }
    }
    #[test]
    fn prepared_gguf_tokenizer_uses_original_admitted_bytes_for_json_and_raw_vocabulary() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let raw = std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/byte-bpe-default.gguf"),
        )
        .unwrap();
        for (format, bytes) in [
            (
                TokenizerArtifactFormat::GgufHuggingFaceJson,
                container(8, &string(std::str::from_utf8(&fixture()).unwrap())),
            ),
            (TokenizerArtifactFormat::GgufVocabulary, raw),
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("original.gguf");
            std::fs::write(&path, &bytes).unwrap();
            let opened = nxrt_loader::OpenedWeightSource::open_confined(
                root.path(),
                "original.gguf",
                "source.gguf",
            )
            .unwrap();
            let asset = TokenizerAsset {
                path: opened.path().to_path_buf(),
                format,
            };
            let control = asset.load().unwrap();
            let active = Arc::new(AtomicUsize::new(0));
            let source = opened
                .admit_and_map(Arc::new(OpenedPolicy(Arc::clone(&active))), || Ok(()))
                .unwrap();
            // A forbidden second pathname open would parse this different file.
            std::fs::rename(&path, root.path().join("pinned-old.gguf")).unwrap();
            std::fs::write(&path, b"not a tokenizer").unwrap();
            let header = source.gguf_index().unwrap();
            let loaded = asset.load_from_gguf_header(&header).unwrap().tokenizer;
            let direct = asset.load_from_gguf_source(&source).unwrap();
            assert_eq!(
                direct.tokenizer.encode("hello").unwrap(),
                loaded.encode("hello").unwrap()
            );
            drop(direct);
            drop(header);
            assert_eq!(active.load(Ordering::SeqCst), bytes.len());
            drop(source);
            drop(opened);
            assert_eq!(active.load(Ordering::SeqCst), 0);
            for text in ["hello world", "hello"] {
                let ids = control.encode(text).unwrap();
                assert_eq!(loaded.encode(text).unwrap(), ids);
                assert_eq!(loaded.decode(&ids).unwrap(), control.decode(&ids).unwrap());
            }
            assert_eq!(
                loaded.legacy_eos_token_ids(),
                control.legacy_eos_token_ids()
            );
        }
    }
    #[test]
    fn prepared_tokenizer_refuses_foreign_asset_or_bad_metadata_then_retries() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("source.gguf");
        let active = Arc::new(AtomicUsize::new(0));
        let valid = fixture();
        for json in ["invalid JSON", std::str::from_utf8(&valid).unwrap()] {
            std::fs::write(&path, container(8, &string(json))).unwrap();
            let opened = nxrt_loader::OpenedWeightSource::open_confined(
                root.path(),
                "source.gguf",
                "source.gguf",
            )
            .unwrap();
            let source = opened
                .admit_and_map(Arc::new(OpenedPolicy(Arc::clone(&active))), || Ok(()))
                .unwrap();
            let asset = TokenizerAsset {
                path: opened.path().to_path_buf(),
                format: TokenizerArtifactFormat::GgufHuggingFaceJson,
            };
            let wrong = TokenizerAsset {
                path: root.path().join("other.gguf"),
                format: asset.format,
            };
            assert!(
                wrong
                    .load_from_gguf_source(&source)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("does not name admitted source")
            );
            assert_eq!(
                asset.load_from_gguf_source(&source).is_ok(),
                json != "invalid JSON"
            );
            drop(source);
            drop(opened);
            assert_eq!(active.load(Ordering::SeqCst), 0);
        }
    }
    mod opened_wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../nxrt-mobius/tests/support/build_gguf_lora.rs"
        ));
    }
    fn prepared_from_bytes(bytes: &[u8], format: TokenizerArtifactFormat) -> PreparedGgufTokenizer {
        try_prepared_from_bytes(bytes, format).unwrap()
    }

    fn try_prepared_from_bytes(
        bytes: &[u8],
        format: TokenizerArtifactFormat,
    ) -> crate::Result<PreparedGgufTokenizer> {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("source.gguf"), bytes).unwrap();
        let opened = nxrt_loader::OpenedWeightSource::open_confined(
            root.path(),
            "source.gguf",
            "source.gguf",
        )
        .unwrap();
        let source = opened
            .admit_and_map(
                std::sync::Arc::new(OpenedPolicy(std::sync::Arc::new(
                    std::sync::atomic::AtomicUsize::new(0),
                ))),
                || Ok(()),
            )
            .unwrap();
        let header = source
            .gguf_index_with_limits(bytes.len(), || Ok(()))
            .unwrap();
        TokenizerAsset {
            path: opened.path().to_path_buf(),
            format,
        }
        .load_from_gguf_header(&header)
    }

    fn wordpiece_fixture(tokens: &[&str], unknown: u32) -> crate::Result<PreparedGgufTokenizer> {
        let mut vocab = 8u32.to_le_bytes().to_vec();
        vocab.extend((tokens.len() as u64).to_le_bytes());
        for token in tokens {
            vocab.extend(opened_wire::string(token));
        }
        let facts = [
            (
                "tokenizer.ggml.model".into(),
                8,
                opened_wire::string("bert"),
            ),
            ("tokenizer.ggml.tokens".into(), 9, vocab),
            (
                "tokenizer.ggml.unknown_token_id".into(),
                4,
                unknown.to_le_bytes().to_vec(),
            ),
        ];
        try_prepared_from_bytes(
            &opened_wire::container(&facts, &[]),
            TokenizerArtifactFormat::GgufVocabulary,
        )
    }

    #[test]
    fn wordpiece_normalization_preserves_unknown_continuations() {
        for (tokens, unknown) in [(["▁a", "a", "▁b"], 1u32), (["a", "▁a", "▁b"], 0)] {
            let prepared = wordpiece_fixture(&tokens, unknown).unwrap();
            let tokenizer = &prepared.tokenizer;
            assert_eq!(tokenizer.encode("a").unwrap(), [1 - unknown]);
            assert_eq!(tokenizer.encode("missing").unwrap(), [unknown]);
            assert_eq!(tokenizer.encode("ba").unwrap(), [2, unknown]);
            assert_eq!(tokenizer.decode(&[unknown]).unwrap(), "a");
            assert_eq!(tokenizer.decode(&[2, unknown]).unwrap(), " ba");
            let long = format!("b{}", "a".repeat(100));
            let mut expected = vec![unknown; 101];
            expected[0] = 2;
            assert_eq!(tokenizer.encode(&long).unwrap(), expected);
        }
    }

    #[test]
    fn wordpiece_normalization_bounds_candidate_work_and_recovers() {
        use fancy_regex::budget::{BudgetError, ExecutionBudget};
        let tokenizer = wordpiece_fixture(&["[UNK]", "▁a", "a", &"b".repeat(1024)], 0)
            .unwrap()
            .tokenizer;
        let large_word = "a".repeat(65536);
        let err = tokenizer.encode(&large_word).unwrap_err();
        assert!(err.to_string().contains("candidate bytes"), "{err}");
        let budget = ExecutionBudget::accounting(
            1 << 20,
            1 << 26,
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let err = {
            let _guard = budget.enter();
            tokenizer
                .inner()
                .encode(&"a".repeat(8192), false)
                .err()
                .expect("candidate scans must obey the entered budget")
        };
        assert!(
            matches!(
                err.downcast_ref::<fancy_regex::Error>(),
                Some(fancy_regex::Error::Budget(BudgetError::WorkExceeded { .. }))
            ),
            "{err}"
        );
        assert_eq!(tokenizer.encode("aaa").unwrap(), [1, 2, 2]);
    }

    #[test]
    fn wordpiece_normalization_preserves_distinct_spellings() {
        for tokens in [["▁##a", "a"], ["a", "▁##a"]] {
            let prepared = wordpiece_fixture(&tokens, 0).unwrap();
            for (id, token) in tokens.iter().enumerate() {
                assert_eq!(
                    prepared.tokenizer.decode(&[id as u32]).unwrap(),
                    token.replace('▁', " ")
                );
            }
        }
        let err = wordpiece_fixture(&["[UNK]", "▁a", "▁a"], 0).unwrap_err();
        assert!(err.to_string().contains("IDs 1 and 2"), "{err}");
        let err = wordpiece_fixture(&["[UNK]", "▁a"], 9).unwrap_err();
        assert!(err.to_string().contains("unknown_token_id"), "{err}");
        let err = wordpiece_fixture(&["a", "a", "▁b"], 0).unwrap_err();
        assert!(err.to_string().contains("unknown_token_id 0"), "{err}");
    }

    #[test]
    fn wordpiece_normalization_preserves_literal_markers_in_non_normal_tokens() {
        let tokens = ["<▁unk>", "▁a", "<▁x>", "<▁control>", "▁z", "[SEP]"];
        let mut vocab = 8u32.to_le_bytes().to_vec();
        vocab.extend((tokens.len() as u64).to_le_bytes());
        for token in tokens {
            vocab.extend(opened_wire::string(token));
        }
        let mut kinds = 5u32.to_le_bytes().to_vec();
        kinds.extend((tokens.len() as u64).to_le_bytes());
        for kind in [2i32, 1, 4, 3, 1, 3] {
            kinds.extend(kind.to_le_bytes());
        }
        let facts = [
            (
                "tokenizer.ggml.model".into(),
                8,
                opened_wire::string("bert"),
            ),
            ("tokenizer.ggml.tokens".into(), 9, vocab),
            ("tokenizer.ggml.add_space_prefix".into(), 7, vec![1]),
            (
                "tokenizer.ggml.eos_token_id".into(),
                4,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.seperator_token_id".into(),
                4,
                5u32.to_le_bytes().to_vec(),
            ),
            ("tokenizer.ggml.add_eos_token".into(), 7, vec![1]),
            (
                "tokenizer.ggml.bos_token_id".into(),
                4,
                3u32.to_le_bytes().to_vec(),
            ),
            ("tokenizer.ggml.token_type".into(), 9, kinds),
            (
                "tokenizer.ggml.unknown_token_id".into(),
                4,
                0u32.to_le_bytes().to_vec(),
            ),
        ];
        let original = prepared_from_bytes(
            &opened_wire::container(&facts, &[]),
            TokenizerArtifactFormat::GgufVocabulary,
        )
        .tokenizer;
        let json = serde_json::to_vec(original.inner()).unwrap();
        let restored = Tokenizer::from_json_bytes(&json, "GGUF WordPiece").unwrap();
        for tokenizer in [&original, &restored] {
            assert_eq!(tokenizer.decode(&[1]).unwrap(), "a");
            assert_eq!(tokenizer.decode(&[3, 1]).unwrap(), " a");
            let codec = tokenizer.inner().token_event_decode_contract().unwrap();
            assert_eq!(codec.eos_token_id(), Some(4));
            assert_eq!(tokenizer.decode(&[1, 4]).unwrap(), "a");
            assert_eq!(
                tokenizer.decode_with_special_tokens(&[1, 4]).unwrap(),
                "a z"
            );
            assert_eq!(tokenizer.decode(&[1, 4, 1]).unwrap(), "a z a");
            let ids = [0, 1, 2, 3];
            assert_eq!(tokenizer.decode(&ids).unwrap(), " a<▁x>");
            assert_eq!(
                tokenizer.decode_with_special_tokens(&ids).unwrap(),
                "<▁unk> a<▁x><▁control>"
            );
        }
        // SEP can be a normal word. It does not become a removable EOS.
        let mut no_eos = facts.to_vec();
        no_eos.retain(|(key, _, _)| key != "tokenizer.ggml.eos_token_id");
        let sep = no_eos
            .iter_mut()
            .find(|(key, _, _)| key == "tokenizer.ggml.seperator_token_id")
            .unwrap();
        sep.2 = 4u32.to_le_bytes().to_vec();
        let tokenizer = prepared_from_bytes(
            &opened_wire::container(&no_eos, &[]),
            TokenizerArtifactFormat::GgufVocabulary,
        )
        .tokenizer;
        assert_eq!(
            tokenizer
                .inner()
                .token_event_decode_contract()
                .unwrap()
                .eos_token_id(),
            None
        );
        assert_eq!(tokenizer.decode(&[1, 4]).unwrap(), "a z");
        let doc: serde_json::Value = serde_json::from_slice(&json).unwrap();
        for missing in ["gguf_wordpiece", "pre_tokenizer"] {
            let mut bad = doc.clone();
            bad.as_object_mut().unwrap().remove(missing);
            let err = Tokenizer::from_json_bytes(
                &serde_json::to_vec(&bad).unwrap(),
                "incomplete WordPiece",
            )
            .err()
            .expect("incomplete WordPiece metadata was accepted");
            assert!(
                err.to_string().contains("GgufWordStart"),
                "{missing}: {err}"
            );
        }
        for (key, value, field) in [
            (
                "/model/continuing_subword_prefix",
                serde_json::json!("##"),
                "continuing_subword_prefix",
            ),
            (
                "/model/unk_token",
                serde_json::json!("missing"),
                "unk_token",
            ),
            (
                "/gguf_wordpiece/prepend_scheme",
                serde_json::json!("first"),
                "prepend_scheme",
            ),
            (
                "/post_processor/special_tokens/[SEP]/ids/0",
                serde_json::json!(99),
                "post_processor",
            ),
            (
                "/padding",
                serde_json::json!({"strategy":{"Fixed":2},"direction":"Right",
                "pad_to_multiple_of":null,"pad_id":99,"pad_type_id":0,"pad_token":"[PAD]"}),
                "pad_id",
            ),
            (
                "/added_tokens/1/normalized",
                serde_json::json!("false"),
                "added_tokens",
            ),
            (
                "/added_tokens/2/special",
                serde_json::json!(false),
                "added_tokens",
            ),
            ("/added_tokens/2/id", serde_json::json!(0), "added_tokens"),
            (
                "/added_tokens/2/content",
                serde_json::json!("wrong"),
                "added_tokens",
            ),
            ("/added_tokens", serde_json::json!([]), "added_tokens"),
        ] {
            let mut bad = doc.clone();
            *bad.pointer_mut(key).unwrap() = value;
            let err =
                Tokenizer::from_json_bytes(&serde_json::to_vec(&bad).unwrap(), "conflicting rows")
                    .err()
                    .expect("invalid WordPiece metadata was accepted");
            assert!(err.to_string().contains(field), "{key}: {err}");
        }
    }

    #[test]
    fn wordpiece_normalization_uses_declared_flags_and_gguf_defaults() {
        let tokens = ["[UNK]", "▁e", "▁É", "▁E", "▁é", "▁ᄒ", "▁한", "▁i"];
        let mut vocab = 8u32.to_le_bytes().to_vec();
        vocab.extend((tokens.len() as u64).to_le_bytes());
        for token in tokens {
            vocab.extend(opened_wire::string(token));
        }
        for (lowercase, strip, expected) in [
            (None, None, 1),
            (Some(false), None, 2),
            (Some(false), Some(true), 3),
            (Some(true), Some(false), 4),
            (None, Some(false), 4),
        ] {
            let mut facts = vec![
                (
                    "tokenizer.ggml.model".into(),
                    8,
                    opened_wire::string("bert"),
                ),
                ("tokenizer.ggml.tokens".into(), 9, vocab.clone()),
                (
                    "tokenizer.ggml.unknown_token_id".into(),
                    4,
                    0u32.to_le_bytes().to_vec(),
                ),
            ];
            for (key, value) in [("lowercase", lowercase), ("strip_accents", strip)] {
                if let Some(enabled) = value {
                    facts.push((
                        format!("tokenizer.ggml.normalizer.{key}"),
                        7,
                        vec![u8::from(enabled)],
                    ));
                }
            }
            let prepared = prepared_from_bytes(
                &opened_wire::container(&facts, &[]),
                TokenizerArtifactFormat::GgufVocabulary,
            );
            assert_eq!(prepared.tokenizer.encode("absent").unwrap(), [0]);
            for whitespace in ['\u{b}', '\u{c}', '\u{85}'] {
                assert_eq!(
                    prepared
                        .tokenizer
                        .encode(&format!("e{whitespace}e"))
                        .unwrap(),
                    [1, 1]
                );
            }
            if lowercase.unwrap_or(true) {
                assert_eq!(prepared.tokenizer.encode("İ").unwrap(), [7]);
            }
            let strips = strip.unwrap_or(lowercase.unwrap_or(true));
            for format in [
                '\u{890}',
                '\u{891}',
                '\u{8e2}',
                '\u{110cd}',
                '\u{13430}',
                '\u{13431}',
                '\u{1343f}',
            ] {
                assert_eq!(
                    prepared.tokenizer.encode(&format!("e{format}")).unwrap(),
                    [1]
                );
            }
            for undefined in ['\u{1b4e}', '\u{1b4f}', '\u{1b7f}', '\u{fdd0}', '\u{10ffff}'] {
                assert_eq!(
                    prepared
                        .tokenizer
                        .encode(&format!("e{undefined}e"))
                        .unwrap(),
                    [0]
                );
            }
            // U+0897 was unassigned in 15.1. U+0898 was already a mark.
            assert_eq!(prepared.tokenizer.encode("e\u{897}").unwrap(), [0]);
            assert_eq!(
                prepared.tokenizer.encode("e\u{898}").unwrap(),
                [if strips { 1 } else { 0 }]
            );
            assert_eq!(
                prepared.tokenizer.encode("한").unwrap(),
                [if strips { 5 } else { 6 }]
            );
            assert_eq!(
                prepared.tokenizer.encode("É").unwrap(),
                [expected],
                "{lowercase:?} {strip:?}"
            );
        }
    }
    #[test]
    fn prepared_raw_gguf_exports_all_eog_and_separate_primary_without_kind_changes() {
        let mut tokens: Vec<String> = (0..=u8::MAX)
            .map(|b| crate::tokenizer::alphabet_symbol(b).to_string())
            .collect();
        tokens.extend(
            [
                "[EOS_NUMERIC]",
                "[EOT_NUMERIC]",
                "[EOM_NUMERIC]",
                "[BOS_NUMERIC]",
                "[PAD_NUMERIC]",
                "[SEP_NUMERIC]",
                "<|im_end|>",
                "<|fim_pad|>",
                "<|channel|>",
            ]
            .map(str::to_owned),
        );
        let mut array = 8u32.to_le_bytes().to_vec();
        array.extend((tokens.len() as u64).to_le_bytes());
        for token in &tokens {
            array.extend(opened_wire::string(token));
        }
        let mut kinds = 5u32.to_le_bytes().to_vec();
        kinds.extend((tokens.len() as u64).to_le_bytes());
        for id in 0..tokens.len() {
            kinds.extend((if id < 256 { 1i32 } else { 3i32 }).to_le_bytes());
        }
        let mut merges = 8u32.to_le_bytes().to_vec();
        merges.extend(0u64.to_le_bytes());
        let mut facts = vec![
            (
                "tokenizer.ggml.model".into(),
                8,
                opened_wire::string("gpt2"),
            ),
            ("tokenizer.ggml.pre".into(), 8, opened_wire::string("gpt-2")),
            ("tokenizer.ggml.tokens".into(), 9, array),
            ("tokenizer.ggml.token_type".into(), 9, kinds),
            ("tokenizer.ggml.merges".into(), 9, merges),
        ];
        for (key, id) in [
            ("eos_token_id", 256u32),
            ("eot_token_id", 257),
            ("eom_token_id", 258),
            ("bos_token_id", 259),
            ("padding_token_id", 260),
            ("seperator_token_id", 261),
        ] {
            facts.push((
                format!("tokenizer.ggml.{key}"),
                4,
                id.to_le_bytes().to_vec(),
            ));
        }
        let prepared = prepared_from_bytes(
            &opened_wire::container(&facts, &[]),
            TokenizerArtifactFormat::GgufVocabulary,
        );
        assert_eq!(prepared.facts.eos_token_id, vec![256, 257, 258, 262, 263]);
        assert_eq!(prepared.primary_eos_token_id, Some(256));
        assert_eq!(prepared.facts.eot_token_id, Some(257));
        assert_eq!(prepared.facts.bos_token_id, Some(259));
        assert_eq!(prepared.facts.pad_token_id, Some(260));
        assert_eq!(prepared.facts.sep_token_id, Some(261));
        assert_eq!(
            prepared.tokenizer.inner().id_to_token(264).as_deref(),
            Some("<|channel|>")
        );
        assert!(!prepared.facts.eos_token_id.contains(&264));
    }
    #[test]
    fn prepared_embedded_json_uses_numeric_stops_actual_sparse_input_ids_and_historical_sep_key() {
        let mut document: serde_json::Value = serde_json::from_slice(&fixture()).unwrap();
        document["model"]["vocab"]["input-only"] = 42.into();
        let json = serde_json::to_string(&document).unwrap();
        let mut facts = vec![(
            "tokenizer.huggingface.json".into(),
            8,
            opened_wire::string(&json),
        )];
        for (key, id) in [
            ("eos_token_id", 42u32),
            ("eot_token_id", 3),
            ("eom_token_id", 0),
            ("bos_token_id", 1),
            ("padding_token_id", 0),
            ("seperator_token_id", 3),
            ("separator_token_id", 2),
        ] {
            facts.push((
                format!("tokenizer.ggml.{key}"),
                4,
                id.to_le_bytes().to_vec(),
            ));
        }
        let prepared = prepared_from_bytes(
            &opened_wire::container(&facts, &[]),
            TokenizerArtifactFormat::GgufHuggingFaceJson,
        );
        assert_eq!(prepared.primary_eos_token_id, Some(42));
        assert_eq!(prepared.facts.eos_token_id, vec![0, 3, 42]);
        assert_eq!(prepared.facts.eot_token_id, Some(3));
        assert_eq!(prepared.facts.bos_token_id, Some(1));
        assert_eq!(prepared.facts.pad_token_id, Some(0));
        assert_eq!(prepared.facts.sep_token_id, Some(3));
        assert_eq!(
            prepared.tokenizer.inner().id_to_token(42).as_deref(),
            Some("input-only")
        );
        assert!(
            !prepared.facts.eos_token_id.contains(&1),
            "a special [EOS] spelling is not a guessed numeric role for a JSON-only source"
        );
    }
}
