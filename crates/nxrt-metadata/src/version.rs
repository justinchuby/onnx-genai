//! Schema version normalization and the gate that runs before typed parsing.
//!
//! Inference metadata uses a single unified `v1` core contract (`v1` / `v1.0`).
//! Optional semantic modules (task profiles, tool protocols, adapter ABIs,
//! speculative proposers) carry their own independent identity and version
//! rather than bumping a linear minor number on the core document.
//!
//! Reading `schema_version` before handing bytes to `serde` ensures a document
//! from an unsupported major/minor version fails with a clear version refusal
//! instead of a misleading `unknown field` error.

use std::fmt;
use std::path::PathBuf;

/// A `<major>.<minor>` inference-metadata schema version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SchemaVersion {
    pub major: u32,
    pub minor: u32,
}

impl SchemaVersion {
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
}

impl fmt::Display for SchemaVersion {
    /// The canonical spelling: `v<major>.<minor>`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}.{}", self.major, self.minor)
    }
}

/// Public identity of a versioned document family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaFamily {
    InferenceMetadata,
}

impl fmt::Display for SchemaFamily {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InferenceMetadata => formatter.write_str("inference-metadata"),
        }
    }
}

/// Inclusive version interval understood by this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupportedSchemaVersions {
    pub minimum: SchemaVersion,
    pub maximum: SchemaVersion,
}

/// Payload-free context identifying where an unsupported document came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaDocumentContext {
    InMemory,
    File(PathBuf),
}

/// Stable typed refusal for a well-formed document from an unsupported schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedSchemaVersion {
    pub family: SchemaFamily,
    pub observed: SchemaVersion,
    pub supported: SupportedSchemaVersions,
    pub document: SchemaDocumentContext,
}

impl fmt::Display for UnsupportedSchemaVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.observed.major != self.supported.maximum.major {
            write!(
                formatter,
                "{} document from {} declares unsupported schema version {}, and this build reads \
                 major version {} ({}). A major version is a different contract, not a longer one. \
                 The document is not malformed: use a runtime that declares {}.x support",
                self.family,
                self.document,
                self.observed,
                self.supported.maximum.major,
                self.supported.maximum,
                self.observed.major
            )
        } else {
            write!(
                formatter,
                "{} document from {} declares unsupported schema version {}, and this build reads \
                 up to {}. The document is not malformed: upgrade the runtime, or re-emit the \
                 package against {}",
                self.family,
                self.document,
                self.observed,
                self.supported.maximum,
                self.supported.maximum
            )
        }
    }
}

impl std::error::Error for UnsupportedSchemaVersion {}

impl UnsupportedSchemaVersion {
    pub fn with_document(mut self, document: SchemaDocumentContext) -> Self {
        self.document = document;
        self
    }

    fn inference_metadata(observed: SchemaVersion) -> Self {
        Self {
            family: SchemaFamily::InferenceMetadata,
            observed,
            supported: SUPPORTED_SCHEMA_VERSIONS,
            document: SchemaDocumentContext::InMemory,
        }
    }
}

impl fmt::Display for SchemaDocumentContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InMemory => formatter.write_str("an in-memory source"),
            Self::File(path) => write!(formatter, "file '{}'", path.display()),
        }
    }
}

/// Version-gate error before typed document parsing.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SchemaVersionError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Unsupported(UnsupportedSchemaVersion),
}

/// The unified v1 core schema version.
pub const SUPPORTED_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 0);

/// Every inference-metadata schema version this build reads.
pub const SUPPORTED_SCHEMA_VERSIONS: SupportedSchemaVersions = SupportedSchemaVersions {
    minimum: SUPPORTED_SCHEMA_VERSION,
    maximum: SUPPORTED_SCHEMA_VERSION,
};

/// Normalize a declared `schema_version` spelling.
///
/// Absent, `v1`, `1`, `1.0`, and `v1.0` all denote `v1.0`.
pub fn normalize(spelling: Option<&str>) -> Result<SchemaVersion, String> {
    let Some(raw) = spelling else {
        return Ok(SUPPORTED_SCHEMA_VERSION);
    };
    let trimmed = raw.trim();
    let digits = trimmed.strip_prefix('v').unwrap_or(trimmed);
    let unreadable = || {
        format!(
            "schema_version '{raw}' is not a version this reader can compare. Write it as \
             'v<major>.<minor>' or 'v1' ('{SUPPORTED_SCHEMA_VERSION}' is supported by this build)"
        )
    };
    if digits.is_empty() {
        return Err(unreadable());
    }
    let (major, minor) = match digits.split_once('.') {
        Some((major, minor)) => (major, minor),
        None => (digits, "0"),
    };
    let major: u32 = major.parse().map_err(|_| unreadable())?;
    let minor: u32 = minor.parse().map_err(|_| unreadable())?;
    Ok(SchemaVersion::new(major, minor))
}

/// Refuse a document this build does not support before `serde` sees it.
pub fn gate(spelling: Option<&str>) -> Result<SchemaVersion, SchemaVersionError> {
    let version = normalize(spelling).map_err(SchemaVersionError::Invalid)?;
    if version.major != SUPPORTED_SCHEMA_VERSION.major
        || version.minor > SUPPORTED_SCHEMA_VERSION.minor
    {
        return Err(SchemaVersionError::Unsupported(
            UnsupportedSchemaVersion::inference_metadata(version),
        ));
    }
    Ok(version)
}

/// The declared `schema_version` of an untyped document.
pub fn declared_in(document: &serde_yaml::Value) -> Result<Option<&str>, String> {
    let Some(value) = document.get("schema_version") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    match value.as_str() {
        Some(spelling) => Ok(Some(spelling)),
        None => Err(format!(
            "schema_version must be a quoted string such as 'v1' or '{SUPPORTED_SCHEMA_VERSION}'. \
             Unquoted numbers lose precision in YAML (for example 1.10 parses as 1.1)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_v1_spelling_normalizes_to_supported_version() {
        for spelling in [None, Some("v1"), Some("1"), Some("1.0"), Some("v1.0")] {
            assert_eq!(
                normalize(spelling).expect("v1 spelling normalizes"),
                SUPPORTED_SCHEMA_VERSION,
                "{spelling:?}"
            );
            assert_eq!(
                gate(spelling).expect("v1 spelling passes gate"),
                SUPPORTED_SCHEMA_VERSION,
                "{spelling:?}"
            );
        }
    }

    #[test]
    fn canonical_version_display() {
        assert_eq!(SchemaVersion::new(12, 34).to_string(), "v12.34");
        assert_eq!(SUPPORTED_SCHEMA_VERSION.to_string(), "v1.0");
    }

    #[test]
    fn unreadable_spelling_reports_expected_format() {
        let error = normalize(Some("latest")).expect_err("'latest' is not a version");
        assert!(
            error.contains("'v<major>.<minor>'")
                && error.contains(&SUPPORTED_SCHEMA_VERSION.to_string()),
            "{error}"
        );
        assert!(normalize(Some("v1.2.3")).is_err());
        assert!(normalize(Some("1.x")).is_err());
        assert!(normalize(Some("v")).is_err());
        assert!(normalize(Some("")).is_err());
    }

    #[test]
    fn unquoted_numeric_version_is_rejected() {
        let document: serde_yaml::Value =
            serde_yaml::from_str("schema_version: 1.1\n").expect("a tree");
        let error = declared_in(&document).expect_err("an unquoted version is a number");
        assert!(error.contains("quoted string"), "{error}");

        let absent: serde_yaml::Value = serde_yaml::from_str("model: {}\n").expect("a tree");
        assert_eq!(declared_in(&absent).expect("absence is readable"), None);
    }

    #[test]
    fn unsupported_minor_or_major_is_refused_before_serde() {
        let error = gate(Some("v1.1")).expect_err("v1.1 exceeds v1.0");
        assert!(error.to_string().contains("v1.1") && error.to_string().contains("v1.0"));

        let major = gate(Some("v2.0")).expect_err("v2.0 is a different major");
        assert!(matches!(
            major,
            SchemaVersionError::Unsupported(UnsupportedSchemaVersion {
                observed: SchemaVersion { major: 2, minor: 0 },
                ..
            })
        ));
    }
}
