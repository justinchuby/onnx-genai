//! Explicit tokenizer representation and its actual containing artifact.
use crate::{OrtError, Result, Tokenizer};
use onnx_genai_metadata::TokenizerArtifactFormat;
use onnx_runtime_loader::{GgufHeaderSource, GgufMetadataValue, gguf_index, scan_gguf_header};
use std::{
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};

#[path = "gguf_vocabulary.rs"]
mod vocabulary;

/// A resolved package asset; extensions never choose its parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerAsset {
    pub path: PathBuf,
    pub format: TokenizerArtifactFormat,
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
        self.load_inner().map_err(|source| OrtError::Context {
            operation: format!("load {:?} tokenizer asset '{}'; verify the declared format and restore its complete source", self.format, self.path.display()),
            source: Box::new(source),
        })
    }

    fn load_inner(&self) -> Result<Tokenizer> {
        match self.format {
            TokenizerArtifactFormat::HuggingFaceJson => Tokenizer::from_file(&self.path),
            TokenizerArtifactFormat::GgufHuggingFaceJson => self.load_container(|facts, origin| {
                let key = "tokenizer.huggingface.json";
                let json = match facts.get(key) {
                    Some(GgufMetadataValue::String(json)) => *json,
                    None => return Err(OrtError::Tokenizer(format!("GGUF metadata {key:?} is absent; provide embedded Hugging Face JSON or declare gguf_vocabulary for supported raw vocabulary profiles"))),
                    value => return Err(OrtError::Tokenizer(format!("GGUF metadata {key:?} must be STRING, got {value:?}; provide embedded Hugging Face JSON or declare the actual vocabulary representation"))),
                };
                Tokenizer::from_json_bytes(json.as_bytes(), &format!("{origin} metadata {key}"))
            }),
            TokenizerArtifactFormat::GgufVocabulary => self.load_container(vocabulary::load),
        }
    }

    fn load_container(
        &self,
        parser: impl for<'a> FnOnce(
            &std::collections::BTreeMap<&'a str, GgufMetadataValue<'a>>,
            &str,
        ) -> Result<Tokenizer>,
    ) -> Result<Tokenizer> {
        let mut source = Header::open(&self.path)?;
        scan_gguf_header(&mut source)?;
        let index = gguf_index(&source.bytes, source.file_len).map_err(|source| {
            OrtError::BackendExecution {
                backend: "GGUF",
                operation: "inspect tokenizer metadata".into(),
                source: Box::new(source),
            }
        })?;
        parser(&index.metadata, &self.path.display().to_string())
    }
}

/// Stage only the framing prefix of one opened regular file. The canonical
/// scanner supplies every read length; tensor payload and padding are skipped.
struct Header {
    file: File,
    file_len: u64,
    bytes: Vec<u8>,
}
impl Header {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "GGUF tokenizer source must be a regular file; use a complete package-owned container",
            ));
        }
        Ok(Self {
            file,
            file_len: metadata.len(),
            bytes: Vec::new(),
        })
    }
}
impl GgufHeaderSource for Header {
    fn read_exact_bytes(&mut self, length: usize) -> io::Result<&[u8]> {
        let start = self.bytes.len();
        let end = start.checked_add(length).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "GGUF tokenizer header length overflows; restore an intact container",
            )
        })?;
        if u64::try_from(end).map_err(io::Error::other)? > self.file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "GGUF tokenizer header requests byte {end} beyond opened file length {}; restore a complete container",
                    self.file_len
                ),
            ));
        }
        self.bytes.try_reserve(length).map_err(|error| io::Error::other(format!(
            "allocate GGUF tokenizer header through byte {end}: {error}; release Host memory or use a smaller header")))?;
        self.bytes.resize(end, 0);
        self.file.read_exact(&mut self.bytes[start..end])?;
        Ok(&self.bytes[start..end])
    }
    fn position(&self) -> usize {
        self.bytes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            original |= cause.is::<onnx_runtime_loader::LoaderError>();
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
        let mut source = Header::open(&path).unwrap();
        scan_gguf_header(&mut source).unwrap();
        assert_eq!(source.bytes.len(), header_len);
        assert_eq!(source.file.stream_position().unwrap(), header_len as u64);
        gguf_index(&source.bytes, source.file_len).unwrap();
    }
}
