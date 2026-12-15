//! Adapter intent for original ordinary GGUF coefficients, never model-name mapping.
use super::*;
use anyhow::{Context, ensure};
use onnx_genai_metadata::{
    AdapterSourceParameterIdentity, AdapterSourceParameterStorage, AdapterTargetRequest,
};
use onnx_runtime_ir::{
    DataType,
    parameter_overlay::{
        ParameterOverlayError, ParameterSource, inspect_complete_linear_parameter,
    },
};
use std::collections::BTreeMap;

const ORIGINAL_LINEAR: &str = "onnx_genai.original_gguf_linear_parameter.v1";

enum OriginalSourceAdmission {
    Eligible,
    Rejected(ParameterOverlayError),
}
/// Immutable original-source scope. Real factors still need the actual Native
/// session's worker-local executable coefficient proof before binding.
pub(super) struct ImportedAdapterProduct {
    declaration: onnx_genai_metadata::AdapterServiceContract,
    identity: [u8; 32],
    sources: BTreeMap<String, OriginalSourceAdmission>,
}
impl ImportedAdapterProduct {
    pub(super) fn prepare(
        product: &mut onnx_genai_mobius::models::decoder::BuiltModel,
        metadata: &InferenceMetadata,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        ensure!(
            capacity > 0,
            "original GGUF adapter intent needs at least one actual startup factor source"
        );
        let mut sources = BTreeMap::new();
        for binding in &product.source_bindings {
            let dense = binding.storage_dtype == DataType::Float32
                && binding.packed_format.is_none()
                && binding.storage_shape == binding.logical_shape;
            let packed = binding.storage_dtype == DataType::Uint8
                && matches!(
                    binding.packed_format.as_deref(),
                    Some("gguf:q8_0" | "gguf:q4_k")
                );
            let result = if binding.logical_shape.len() == 2 && (dense || packed) {
                inspect_complete_linear_parameter(&product.graph, &binding.name).and_then(|proof| {
                    proof.coefficient_axes()?;
                    if [proof.rows(),proof.columns()].as_slice()!=binding.logical_shape.as_slice()
                        || proof.decoded_format().map(|format|format.name())!=binding.packed_format.as_deref() {
                        return Err(ParameterOverlayError{parameter:binding.name.clone(),site:"original GGUF coefficient binding".into(),reason:format!("proved coefficient logical shape [{},{}]/encoding {:?} differs from original source binding {:?}/{:?}; preserve original logical geometry and canonical packed encoding through graph construction",proof.rows(),proof.columns(),proof.decoded_format(),binding.logical_shape,binding.packed_format)});
                    }
                    Ok(proof)
                })
            } else {
                Err(ParameterOverlayError {
                    parameter: binding.name.clone(),
                    site: "original GGUF storage".into(),
                    reason: format!(
                        "direct GGUF adapters require an original F32 rank-two complete linear parameter or a private Q8_0/Q4_K DQP29 coefficient chain with actual compiled streaming proof, got {:?}/{:?} logical {:?}; other packed layouts, narrow, embedding and expert contracts must be implemented explicitly",
                        binding.storage_dtype, binding.packed_format, binding.logical_shape
                    ),
                })
            };
            match result {
                Ok(proof) => {
                    let mut value = product.graph.value_mut(proof.initializer());
                    ensure!(
                        !value
                            .initializer_metadata_props
                            .iter()
                            .chain(value.metadata_props.iter())
                            .any(|entry| entry.key == ORIGINAL_LINEAR),
                        "original GGUF parameter {:?} already contains adapter source identity metadata; reject conflicting provenance",
                        binding.name
                    );
                    value.initializer_metadata_props_mut().push(
                        onnx_runtime_ir::onnx::StringStringEntryProto {
                            key: ORIGINAL_LINEAR.into(),
                            value: binding.name.clone(),
                        },
                    );
                    sources.insert(binding.name.clone(), OriginalSourceAdmission::Eligible);
                }
                Err(error) => {
                    sources.insert(
                        binding.name.clone(),
                        OriginalSourceAdmission::Rejected(error),
                    );
                }
            }
        }
        let eligible = sources
            .iter()
            .filter_map(|(name, admission)| {
                matches!(admission, OriginalSourceAdmission::Eligible).then_some(name)
            })
            .collect::<Vec<_>>();
        let mut service = crate::pipeline::startup_lora_declaration(metadata, capacity)?;
        let AdapterTargetRequest::Discover {
            source_identity,
            source_storage,
            ..
        } = &mut service.targets
        else {
            anyhow::bail!(
                "generated ordinary GGUF adapter product did not produce a Discover target contract"
            );
        };
        *source_identity = AdapterSourceParameterIdentity::OriginalParameterNames {
            metadata_property: ORIGINAL_LINEAR.into(),
        };
        *source_storage = AdapterSourceParameterStorage::GraphUses;
        // This is an unregistered declaration capability, deliberately not
        // inserted into valid prepared public metadata. StartupSources supplies
        // real factors and external roots before any runtime service is published.
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        crate::state_identity::part(&mut hash, b"nxrt.original-linear-source-scope.v2");
        crate::state_identity::canonical(&mut hash, &serde_json::to_value((&service, &eligible))?)?;
        Ok(Self {
            declaration: service,
            identity: hash.finalize().into(),
            sources,
        })
    }
    pub(super) fn declaration(&self) -> &onnx_genai_metadata::AdapterServiceContract {
        &self.declaration
    }
    pub(super) fn identity(&self) -> &[u8; 32] {
        &self.identity
    }
    pub(super) fn validate_capacity(&self, count: usize) -> anyhow::Result<()> {
        ensure!(
            count <= self.declaration.selection.max_adapters(),
            "prepared GGUF adapter product admits {} factor sources but {count} were requested; prepare a fresh model capability with the complete startup sources",
            self.declaration.selection.max_adapters()
        );
        Ok(())
    }
    pub(super) fn validate_requested(&self, sources: &[ParameterSource]) -> anyhow::Result<()> {
        for source in sources {
            let ParameterSource::OriginalName { property, name } = source else {
                anyhow::bail!(
                    "original GGUF adapter target {source:?} lacks its admitted original-source identity property; prepare a fresh scoped adapter product"
                );
            };
            ensure!(
                property.as_ref() == ORIGINAL_LINEAR,
                "original GGUF adapter target {name:?} has a different source-identity property; preserve the generated complete-source product"
            );
            match self.sources.get(name) {
                Some(OriginalSourceAdmission::Eligible)=>{},
                Some(OriginalSourceAdmission::Rejected(error))=>{
                    return Err(anyhow::Error::new(ParameterOverlayError {parameter:error.parameter.clone(),site:error.site.clone(),reason:error.reason.clone()})).with_context(||format!("requested original GGUF adapter parameter {name:?} is outside the complete original GGUF linear source scope"));
                },
                None=>return Err(anyhow::Error::new(ParameterOverlayError{parameter:name.clone(),site:"original GGUF source scope".into(),reason:"this exact name is not an admitted original GGUF tensor binding; use an original factor prefix from the prepared source, never a generated graph initializer or physical-name fallback".into()})),
            }
        }
        Ok(())
    }
}
