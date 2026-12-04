//! Direct raw-GGUF Engine acceptance: actual Native forward, no ONNX/cache export.
//! Private mapping-identity observations are intentionally not fabricated here.
#![cfg(feature = "native-backend")]
use anyhow::Context;
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, ModelLoadControl,
    NativeDecodeDevice,
    pipeline::{GenerationBoundary, GenerationControl},
};
use onnx_genai_scheduler::{ResourceLimit, ResourceLimits};
use onnx_runtime_ir::DataType;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
}

fn config() -> EngineConfig {
    // Retain the default converter configuration, including no caller cache
    // configuration. A required intermediate publication cannot use Disk quota.
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        limits: ResourceLimits {
            disk_spill_limit: Some(ResourceLimit::Bytes(0)),
            ..Default::default()
        },
        ..Default::default()
    }
}
fn source() -> anyhow::Result<(tempfile::TempDir, PathBuf, oracle::Fixture)> {
    let root = tempfile::tempdir()?;
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    // No extension or model-family filename heuristic can identify this file.
    let path = root.path().join("original-container");
    std::fs::write(&path, fixture.bare_container())?;
    // Embedded GGUF tokenizer/template facts own this source. A sidecar from
    // another package must not accidentally replace them or force a file load.
    std::fs::write(
        root.path().join("tokenizer_config.json"),
        b"{invalid-sidecar",
    )?;
    Ok((root, path, fixture))
}
fn tree(root: &Path) -> anyhow::Result<BTreeMap<PathBuf, Vec<u8>>> {
    fn visit(
        root: &Path,
        path: &Path,
        output: &mut BTreeMap<PathBuf, Vec<u8>>,
    ) -> anyhow::Result<()> {
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                visit(root, &path, output)?;
            } else {
                output.insert(path.strip_prefix(root)?.to_owned(), std::fs::read(path)?);
            }
        }
        Ok(())
    }
    let mut output = BTreeMap::new();
    visit(root, root, &mut output)?;
    Ok(output)
}
fn near(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 0.0001 * (1. + expected.abs()),
            "real Native logits[{index}]={actual}, scalar oracle={expected}"
        );
    }
}
fn greedy(fixture: &oracle::Fixture, prompt: &[u32], count: usize) -> Vec<u32> {
    let mut history = prompt.iter().map(|&id| id as usize).collect::<Vec<_>>();
    let mut output = Vec::new();
    for _ in 0..count {
        let expected = fixture.reference(&history, 1., DataType::Float32.to_onnx());
        let last = &expected["logits"][(history.len() - 1) * fixture.vocab..];
        assert!(last.iter().all(|value| value.is_finite()));
        let next = (1..last.len()).fold(0, |best, index| {
            if last[index] > last[best] {
                index
            } else {
                best
            }
        });
        history.push(next);
        output.push(next as u32);
    }
    output
}
fn request(prompt: &[u32], count: usize) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.to_vec()));
    request.options.max_new_tokens = count;
    request.options.greedy = true;
    request.options.temperature = 0.;
    request.options.stop_on_eos = false;
    request
}

#[cfg(unix)]
struct ReadOnlySource {
    original: Vec<(PathBuf, std::fs::Permissions)>,
}
#[cfg(unix)]
impl ReadOnlySource {
    fn new(root: &Path) -> anyhow::Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        let mut guard = Self {
            original: Vec::new(),
        };
        for entry in std::fs::read_dir(root)? {
            let path = entry?.path();
            guard
                .original
                .push((path.clone(), std::fs::metadata(&path)?.permissions()));
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))?;
        }
        guard
            .original
            .push((root.to_owned(), std::fs::metadata(root)?.permissions()));
        std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o555))?;
        Ok(guard)
    }
}
#[cfg(unix)]
impl Drop for ReadOnlySource {
    fn drop(&mut self) {
        for (path, permissions) in self.original.drain(..).rev() {
            let _ = std::fs::set_permissions(path, permissions);
        }
    }
}

#[cfg(unix)]
#[test]
fn raw_gguf_native_engine_readonly_source_no_disk_matches_logits_and_generated_tokens()
-> anyhow::Result<()> {
    let (root, path, fixture) = source()?;
    let before = tree(root.path())?;
    let _readonly = ReadOnlySource::new(root.path())?;
    let mut engine = Engine::from_dir(&path, config())?;
    let prompt = [1, 3, 2];
    let expected = fixture.reference(&[1, 3, 2], 1., DataType::Float32.to_onnx());
    let native = engine
        .native_decode_session_mut()
        .context("explicit Native Engine owns decoder")?;
    let scored = native.decode(&prompt, 0)?;
    let actual = scored.iter().flatten().copied().collect::<Vec<_>>();
    drop(scored);
    near(&actual, &expected["logits"]);
    let rows = actual.chunks_exact(fixture.vocab).collect::<Vec<_>>();
    assert!(
        rows.windows(2).any(|rows| rows[0] != rows[1]),
        "fixture must actually produce input-dependent logits"
    );
    native.reset()?;
    let session = engine.create_session()?;
    let generated = engine.generate_in_session(session, request(&prompt, 3))?;
    assert_eq!(generated.token_ids.as_ref(), greedy(&fixture, &prompt, 3));
    assert_eq!(engine.session_token_count(session)?, prompt.len() + 3);
    assert_eq!(
        tree(root.path())?,
        before,
        "loading/generation must not publish ONNX, metadata, cache or edit the original source"
    );
    Ok(())
}

#[test]
fn one_prepared_raw_gguf_builds_independent_native_owners_and_cancelled_turn_retries()
-> anyhow::Result<()> {
    let (root, path, fixture) = source()?;
    let before = tree(root.path())?;
    let config = config();
    let prepared =
        Engine::prepare_model_source(&path, &config, None, ModelLoadControl::uncancelled())?;
    let mut primary = Engine::from_prepared(Arc::clone(&prepared), config.clone())?;
    let mut other = Engine::from_prepared(Arc::clone(&prepared), config)?;
    // Real public consumers retain one prepared capability. Private backing-ID
    // witnesses belong to Engine unit tests; identical output is NOT such proof.
    drop(prepared);
    let prompt = [1, 3, 2];
    let expected = greedy(&fixture, &prompt, 3);
    let other_session = other.create_session()?;
    let other_result = other.generate_in_session(other_session, request(&prompt, 3))?;
    assert_eq!(other_result.token_ids.as_ref(), expected);
    let session = primary.create_session()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&forwards);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            observed.fetch_add(1, Ordering::SeqCst);
        }
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let mut callbacks = 0;
    let error = primary
        .generate_in_session_with_control_callbacks(
            session,
            request(&prompt, 3),
            control,
            None,
            Some(&mut |_| {
                callbacks += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<onnx_genai_engine::pipeline::GenerationCancelled>()),
        "{error:#}"
    );
    assert!(
        forwards.load(Ordering::SeqCst) > 0,
        "cancellation must follow actual Native execution"
    );
    assert_eq!(callbacks, 0);
    assert_eq!(primary.session_token_count(session)?, 0);
    assert_eq!(
        other.session_token_count(other_session)?,
        prompt.len() + 3,
        "one owner's cancellation cannot rewind another owner"
    );
    let retry = primary.generate_in_session(session, request(&prompt, 3))?;
    assert_eq!(retry.token_ids.as_ref(), expected);
    assert_eq!(tree(root.path())?, before);
    Ok(())
}
