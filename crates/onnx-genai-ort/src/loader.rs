//! Explicit ORT loading from an admitted backend-neutral model directory.
use crate::{
    Environment, GraphIo, GraphIoMetadata, Result, Session, SessionOptions, Tokenizer,
    TokenizerAsset,
};
use onnx_genai_model_io::{PipelineModelDirectory, graph_io_from_model_path};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
/// The one ORT environment a pipeline's sessions share, created on first use.
fn lazy_environment(cell: &OnceLock<Arc<Environment>>) -> Result<&Arc<Environment>> {
    if let Some(environment) = cell.get() {
        return Ok(environment);
    }
    let created = Arc::new(Environment::new("onnx-genai-pipeline")?);
    Ok(cell.get_or_init(|| created))
}

/// Loaded ORT sessions and tokenizer assets for a pipeline model directory.
pub struct PipelineModels {
    /// Component sessions, co-ownable so that anything ORT derives from a
    /// session (an `IoBinding`, a `CreateAllocator` allocator) can hold the
    /// session alive for as long as it needs it. ORT frees that derived state
    /// through the session, so `ReleaseSession` has to come last; an `Arc` makes
    /// that a refcount fact rather than a field-order convention.
    pub sessions: BTreeMap<String, Arc<Session>>,
    /// Declared graph I/O for components whose ORT [`Session`] was intentionally
    /// not built because the pipeline executes them on the native backend (an
    /// ORT session for such a component would be redundant, and a native-only
    /// operator would make ORT reject the graph at load).
    pub graph_io_metadata: BTreeMap<String, GraphIoMetadata>,
    pub tokenizers: BTreeMap<String, Tokenizer>,
    pub shared_tokenizer: Option<Tokenizer>,
    pub directory: PipelineModelDirectory,
    session_options: SessionOptions,
    /// Created on first use so a package inspected without ORT sessions never
    /// initializes the ORT runtime, while generated execution islands can still
    /// obtain the one environment their sessions share.
    environment: OnceLock<Arc<Environment>>,
}

impl PipelineModels {
    /// Resolve and load all pipeline ONNX models using default CPU session options.
    pub fn load(root: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_options(root, SessionOptions::default())
    }

    /// Resolve and load all pipeline ONNX models using caller-provided session options.
    pub fn load_with_options(root: impl AsRef<Path>, options: SessionOptions) -> Result<Self> {
        Self::load_with_ort_session_filter(root, options, |_| true)
    }

    /// Load component sessions with `component_options` while retaining
    /// `generated_options` for execution-island sessions built from those components.
    pub fn load_with_component_options(
        root: impl AsRef<Path>,
        component_options: SessionOptions,
        generated_options: SessionOptions,
    ) -> Result<Self> {
        Self::load_with_options_and_filter(root, component_options, generated_options, |_| true)
    }

    /// Load all sessions from an already resolved and admitted directory.
    ///
    /// Keeping the admitted directory authoritative prevents metadata from
    /// being re-read between runtime preflight and session construction.
    pub fn load_resolved_with_component_options(
        directory: PipelineModelDirectory,
        component_options: SessionOptions,
        generated_options: SessionOptions,
    ) -> Result<Self> {
        Self::load_resolved_with_options_and_filter(
            directory,
            component_options,
            generated_options,
            |_| true,
        )
    }

    /// Resolve and load pipeline assets, building an ORT [`Session`] only for the
    /// components for which `build_ort_session(name)` returns `true`.
    ///
    /// A component the predicate rejects is loaded as session-free
    /// [`GraphIoMetadata`] (its declared graph I/O only, read from the ONNX graph
    /// without instantiating ORT or materializing weights). This is how a
    /// pipeline whose component runs on the native backend avoids building — and
    /// having ORT reject at load — an ORT session it would never execute, while
    /// still exposing that component's I/O contract for decode resolution through
    /// the backend-neutral [`GraphIo`] seam ([`PipelineModels::graph_io`]).
    pub fn load_with_ort_session_filter(
        root: impl AsRef<Path>,
        options: SessionOptions,
        build_ort_session: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::load_with_options_and_filter(root, options.clone(), options, build_ort_session)
    }

    /// Load selected sessions from an already resolved and admitted directory.
    pub fn load_resolved_with_ort_session_filter(
        directory: PipelineModelDirectory,
        options: SessionOptions,
        build_ort_session: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::load_resolved_with_options_and_filter(
            directory,
            options.clone(),
            options,
            build_ort_session,
        )
    }

    fn load_with_options_and_filter(
        root: impl AsRef<Path>,
        component_options: SessionOptions,
        generated_options: SessionOptions,
        build_ort_session: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let directory = PipelineModelDirectory::load(root, &component_options.onnx_load_limits)?;
        Self::load_resolved_with_options_and_filter(
            directory,
            component_options,
            generated_options,
            build_ort_session,
        )
    }

    fn load_resolved_with_options_and_filter(
        directory: PipelineModelDirectory,
        component_options: SessionOptions,
        generated_options: SessionOptions,
        build_ort_session: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let mut sessions = BTreeMap::new();
        let mut graph_io_metadata = BTreeMap::new();
        let environment = OnceLock::new();
        for (name, path) in &directory.model_paths {
            if build_ort_session(name) {
                sessions.insert(
                    name.clone(),
                    Arc::new(Session::new(
                        lazy_environment(&environment)?.as_ref(),
                        path,
                        component_options.clone(),
                    )?),
                );
            } else {
                graph_io_metadata.insert(
                    name.clone(),
                    graph_io_from_model_path(path, &component_options.onnx_load_limits)?,
                );
            }
        }

        let shared_tokenizer = directory
            .tokenizer_assets
            .shared
            .as_ref()
            .map(TokenizerAsset::load)
            .transpose()?;
        let tokenizers = directory
            .tokenizer_assets
            .per_component
            .iter()
            .map(|(name, path)| Ok((name.clone(), path.load()?)))
            .collect::<Result<_>>()?;

        Ok(Self {
            sessions,
            graph_io_metadata,
            tokenizers,
            shared_tokenizer,
            directory,
            session_options: generated_options,
            environment,
        })
    }

    /// A component set for a workflow whose graphs the caller executes itself.
    ///
    /// Some workflows name a component that this process already runs through a
    /// different executor — a decoder driven by a fused decode session that owns
    /// its paged KV, above all. Building a second ORT session for that graph
    /// would load the same weights twice and give the package two answers about
    /// what its decoder is. The caller supplies the resolved directory and the
    /// tokenizer it already opened; no ONNX file is read and no ORT environment
    /// is created.
    ///
    /// The declared graph I/O of every component is still exposed, so decode
    /// resolution and diagnostics see the same contracts a loaded package would
    /// present.
    pub fn hosted(
        directory: PipelineModelDirectory,
        session_options: SessionOptions,
        shared_tokenizer: Option<Tokenizer>,
    ) -> Self {
        Self {
            sessions: BTreeMap::new(),
            graph_io_metadata: BTreeMap::new(),
            tokenizers: BTreeMap::new(),
            shared_tokenizer,
            directory,
            session_options,
            environment: OnceLock::new(),
        }
    }

    /// New program-local metadata holder. No mutable ORT Session is shared;
    /// the caller must supply its own admitted executor siblings.
    pub fn session_free_sibling(&self, directory: PipelineModelDirectory) -> Self {
        Self {
            sessions: BTreeMap::new(),
            graph_io_metadata: self.graph_io_metadata.clone(),
            tokenizers: self.tokenizers.clone(),
            shared_tokenizer: self.shared_tokenizer.clone(),
            directory,
            session_options: self.session_options.clone(),
            environment: OnceLock::new(),
        }
    }

    /// Program-local metadata holder reusing immutable `Arc<Session>` entries
    /// for components explicitly referenced by a named sibling workflow.
    pub fn shared_session_sibling(
        &self,
        directory: PipelineModelDirectory,
        components: &std::collections::BTreeSet<String>,
    ) -> Self {
        let sessions = self
            .sessions
            .iter()
            .filter(|(name, _)| components.contains(name.as_str()))
            .map(|(name, session)| (name.clone(), Arc::clone(session)))
            .collect();
        Self {
            sessions,
            graph_io_metadata: self.graph_io_metadata.clone(),
            tokenizers: self.tokenizers.clone(),
            shared_tokenizer: self.shared_tokenizer.clone(),
            directory,
            session_options: self.session_options.clone(),
            environment: OnceLock::new(),
        }
    }
    /// Return a component-specific tokenizer, falling back to the shared tokenizer.
    pub fn tokenizer_for(&self, component: &str) -> Option<&Tokenizer> {
        self.tokenizers
            .get(component)
            .or(self.shared_tokenizer.as_ref())
    }

    /// Return a loaded session by component name.
    pub fn session(&self, component: &str) -> Option<&Session> {
        self.sessions.get(component).map(Arc::as_ref)
    }

    /// Return a co-ownable handle to a loaded session.
    ///
    /// Callers that build an `IoBinding` or a session-derived `Allocator` and
    /// store it alongside (or outliving) their borrow of `PipelineModels` take
    /// the session this way, so the session cannot be released first.
    pub fn shared_session(&self, component: &str) -> Option<Arc<Session>> {
        self.sessions.get(component).map(Arc::clone)
    }

    /// Return a component's declared graph I/O through the backend-neutral
    /// [`GraphIo`] seam: the ORT session's own I/O when it was loaded on ORT,
    /// otherwise the session-free metadata captured for a native-executed
    /// component. Decode I/O, KV-layout, and state-budget resolution read the
    /// contract from here so they work identically regardless of which backend
    /// runs the component.
    pub fn graph_io(&self, component: &str) -> Option<&dyn GraphIo> {
        if let Some(session) = self.sessions.get(component) {
            return Some(session.as_ref() as &dyn GraphIo);
        }
        self.graph_io_metadata
            .get(component)
            .map(|graph| graph as &dyn GraphIo)
    }

    /// Environment shared by package sessions and generated execution islands,
    /// created on first use.
    ///
    /// A package whose components all run on the native backend never builds an
    /// ORT session, so the environment stays uncreated until an execution island
    /// actually needs one.
    pub fn environment(&self) -> Result<&Environment> {
        lazy_environment(&self.environment).map(Arc::as_ref)
    }

    #[doc(hidden)]
    pub fn environment_handle(&self) -> Option<Arc<Environment>> {
        self.environment.get().cloned()
    }

    /// Session options used to load package components.
    pub fn session_options(&self) -> SessionOptions {
        self.session_options.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-model-io/tests/support/model_assets.rs"
    ));
    #[test]
    fn pipeline_loads_declared_gguf_json_without_a_standalone_tokenizer() {
        let root = staged_pipeline("embedded-gguf", "assets/vocabulary.data");
        let metadata_path = root.join("inference_metadata.yaml");
        let mut document: serde_json::Value =
            serde_yaml::from_str(&fs::read_to_string(&metadata_path).unwrap()).unwrap();
        document["schema_version"] = serde_json::json!("v1.23");
        document["package"]["tokenizer"]["artifacts"][0]["format"] =
            serde_json::json!("gguf_hugging_face_json");
        document["pipeline"]["workflow"]["publication_mode"] = serde_json::json!("commit_only");
        for output in document["pipeline"]["workflow"]["outputs"]
            .as_object_mut()
            .unwrap()
            .values_mut()
        {
            output["family"] = serde_json::json!({"kind":"materialized"});
        }
        fs::write(&metadata_path, serde_yaml::to_string(&document).unwrap()).unwrap();
        let json = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../onnx-genai-model-io/tests/fixtures/tiny-tokenizer.json"),
        )
        .unwrap();
        let string = |value: &[u8]| {
            let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
            bytes.extend(value);
            bytes
        };
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(string(b"tokenizer.huggingface.json"));
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(string(&json));
        write_tokenizer(&root, "assets/vocabulary.data", &bytes);
        assert!(!root.join("tokenizer.json").exists());
        let directory =
            PipelineModelDirectory::load(&root, &onnx_runtime_loader::OnnxLoadLimits::default())
                .unwrap();
        assert_eq!(
            directory.tokenizer_assets.shared.as_ref().unwrap().format,
            onnx_genai_metadata::TokenizerArtifactFormat::GgufHuggingFaceJson
        );
        let models = PipelineModels::load_resolved_with_ort_session_filter(
            directory,
            SessionOptions::default(),
            |_| false,
        )
        .unwrap();
        assert_eq!(
            models
                .shared_tokenizer
                .as_ref()
                .unwrap()
                .encode("hello world")
                .unwrap(),
            [2, 3]
        );
    }
    #[test]
    fn resolved_pipeline_models_do_not_reread_metadata_after_admission() {
        let root = staged_legacy_pipeline("resolved-directory-is-authoritative");
        let directory =
            PipelineModelDirectory::load(&root, &onnx_runtime_loader::OnnxLoadLimits::default())
                .unwrap();
        fs::remove_file(
            directory
                .metadata_path
                .as_ref()
                .expect("fixture has native metadata"),
        )
        .unwrap();

        let models = PipelineModels::load_resolved_with_ort_session_filter(
            directory,
            SessionOptions::default(),
            |_| false,
        )
        .expect("resolved directory remains authoritative");
        assert!(!models.graph_io_metadata.is_empty());
    }
}
