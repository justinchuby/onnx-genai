//! Real original public headers only; never truncate/synthesize model weights.
//! Config fixtures are explicitly DERIVED from pinned Google source facts and
//! matching original header geometry, not claimed downloaded HF config files.
use onnx_genai_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions, CompanionModelConfig},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{AdmittedWeightSource, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use std::{path::Path, sync::Arc};
#[derive(Debug)]
struct HeaderAdmission;
impl ExternalMappingAdmission for HeaderAdmission {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}
fn map(root: &Path, member: &str) -> AdmittedWeightSource {
    let source = OpenedWeightSource::open_confined(root, member, member).unwrap();
    assert!(
        source.length() < 16 * 1024 * 1024,
        "bounded original complete header/config fixtures only"
    );
    source
        .admit_and_map(Arc::new(HeaderAdmission), || Ok(()))
        .unwrap()
}
fn digest(source: &AdmittedWeightSource) -> String {
    source
        .digest()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
#[test]
#[ignore = "requires pinned original metadata+tensor-directory headers only; set NXRT_GEMMA2_REAL_HEADER_DIR and run this test explicitly with --ignored"]
fn gemma2_real_9b_27b_headers_require_matching_companion_and_construct_bounded_graphs() {
    let root=std::path::PathBuf::from(std::env::var_os("NXRT_GEMMA2_REAL_HEADER_DIR").expect("select original header fixture directory; no network or model download occurs in this test"));
    for (cohort, full_bytes, header_bytes, header_sha, config_sha, tensors) in [
        (
            "9b",
            5_761_057_728u64,
            6_056_896,
            "42f7914405ce50e95982b4ad894361fcfdc88b5aefead5554cecaf96a468bec2",
            "64f567c126bd73f3fc57de669ab46349e9cb163fe7b4dcde30f9ad1590d7587b",
            464,
        ),
        (
            "27b",
            16_645_381_632u64,
            6_059_520,
            "c7438a6a477fb12963864d03b89517b50fba7ed1e138a40c652528059af97bea",
            "31a396dd5dba036ac3e0b62d1cc1aed4b13aad2830616e0097fee8cf31663d7f",
            508,
        ),
    ] {
        let source = map(&root, &format!("{cohort}-complete-header.bin"));
        assert_eq!(source.bytes().len(), header_bytes);
        assert_eq!(digest(&source), header_sha);
        // The exact HTTP response and saved file END at the first payload offset.
        // The real full object length is used only for original directory bounds.
        let mut index = onnx_runtime_loader::gguf_index(source.bytes(), full_bytes).unwrap();
        assert_eq!(index.tensors.len(), tensors);
        assert!(!index.metadata.contains_key("gemma2.attention.scale"));
        assert!(
            !index
                .metadata
                .contains_key("gemma2.attention.query_pre_attn_scalar")
        );
        let options = BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: std::num::NonZeroUsize::new(16),
            cache_dtype: DataType::Float32,
            max_layers: 128,
            max_tensors: 4096,
            max_nodes: 100000,
            max_inline_bytes: 16 * 1024 * 1024,
        };
        let error = gguf::resolve(&index, options, None).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("missing authoritative attention scale"),
            "{cohort}: {error}"
        );
        let config_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gemma2");
        let config_source = map(&config_root, &format!("real-{cohort}-derived-config.json"));
        assert_eq!(
            digest(&config_source),
            config_sha,
            "derived facts provenance is fixed separately from original HF artifacts"
        );
        let value: serde_json::Value = serde_json::from_slice(config_source.bytes()).unwrap();
        assert_eq!(
            value["_fixture_provenance"]["kind"],
            "derived-facts-not-downloaded-HF-config"
        );
        assert_eq!(
            value["_fixture_provenance"]["original_gguf_header_sha256"],
            header_sha
        );
        let config = CompanionModelConfig::parse(
            config_source.bytes(),
            format!("{cohort}-derived-config.json"),
            1024 * 1024,
        )
        .unwrap();
        let resolved = gguf::resolve(&index, options, Some(&config)).unwrap();
        assert_eq!(resolved.source_context(), 8192);
        let product = resolved
            .build(
                options.sequence_source,
                Limits {
                    max_nodes: options.max_nodes,
                    max_inline_bytes: options.max_inline_bytes,
                },
            )
            .unwrap();
        assert_eq!(product.max_sequence_length, 16);
        assert!(
            !product.graph.initializers.is_empty(),
            "actual original tensor roles must resolve, not only metadata architecture admission"
        );
        let mut wrong = value.clone();
        wrong["max_position_embeddings"] = serde_json::json!(16);
        let wrong = CompanionModelConfig::parse(
            &serde_json::to_vec(&wrong).unwrap(),
            "counterfactual/load-cap-is-not-original-config.json",
            1024 * 1024,
        )
        .unwrap();
        assert!(
            gguf::resolve(&index, options, Some(&wrong))
                .err()
                .unwrap()
                .to_string()
                .contains("original")
        );
        index.metadata.insert(
            "gemma2.attention.scale",
            onnx_runtime_loader::GgufMetadataValue::Float32(0.5),
        );
        assert!(
            gguf::resolve(&index, options, Some(&config))
                .err()
                .unwrap()
                .to_string()
                .contains("conflicts with companion")
        );
        index.metadata.remove("gemma2.attention.scale");
        assert!(
            gguf::resolve(&index, options, Some(&config)).is_ok(),
            "healthy original source retries after both negative controls"
        );
        source.verify_unchanged().unwrap();
        config_source.verify_unchanged().unwrap();
        assert_eq!(digest(&source), header_sha);
    }
}
