//! Cold scalar-domain admission from the actual canonical complete source group.
use super::UnvalidatedSourceValue;
use crate::{MobiusError, Result};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::AdmittedGgufGroup;

pub(super) fn admit(
    group: &AdmittedGgufGroup<'_>,
    requirements: &[UnvalidatedSourceValue],
) -> Result<()> {
    for requirement in requirements {
        let key = &requirement.original_key;
        let ordinal=*group.index().tensor_sources.get(key).ok_or_else(||MobiusError::InvalidArgument(format!("GGUF source value {key:?} has no canonical original member; rebuild the complete admitted group")))?;
        let source=group.sources().get(ordinal).ok_or_else(||MobiusError::InvalidArgument(format!("GGUF source value {key:?} refers to absent original member {ordinal}; restore every group member")))?;
        let error = |detail: String| {
            MobiusError::InvalidArgument(format!(
                "GGUF source value {key:?}, member {ordinal} {:?} at '{}': {detail}; restore or re-export a complete original plain F32 finite-positive factor vector",
                source.source().logical_label(),
                source.source().path().display()
            ))
        };
        let view = group
            .tensor_view(key)
            .map_err(|cause| error(format!("borrow original tensor payload: {cause}")))?;
        let bytes = requirement.elements.checked_mul(4).ok_or_else(|| {
            error(format!(
                "declared {} F32 elements overflow host byte indices",
                requirement.elements
            ))
        })?;
        if requirement.elements == 0
            || view.dtype != DataType::Float32
            || view.packed_format.is_some()
            || view.decoded_shape.is_some()
            || view.shape != [requirement.elements]
            || view.data.len() != bytes
        {
            return Err(error(format!(
                "requires actual plain F32 [{}] with {bytes} bytes, got dtype {:?}, shape {:?}, packed {:?}, decoded {:?}, {} bytes",
                requirement.elements,
                view.dtype,
                view.shape,
                view.packed_format,
                view.decoded_shape,
                view.data.len()
            )));
        }
        for (index, word) in view.data.chunks_exact(4).enumerate() {
            let value = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            if !value.is_finite() || value <= 0. {
                return Err(error(format!(
                    "element {index} has actual value {value:?}; each original value must be finite and strictly positive"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_loader::OpenedWeightSource;
    use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
    use std::{path::Path, sync::Arc};
    mod wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/build_gguf_lora.rs"
        ));
    }
    #[derive(Debug)]
    struct Mapping;
    impl ExternalMappingAdmission for Mapping {
        fn reserve(
            &self,
            _path: &Path,
            _bytes: u64,
        ) -> std::result::Result<
            Box<dyn ExternalMappingLease>,
            Box<dyn std::error::Error + Send + Sync>,
        > {
            Ok(Box::new(()))
        }
    }
    fn scan(short: [f32; 2], long: [f32; 2]) -> Result<()> {
        let directory = tempfile::tempdir().unwrap();
        let admission: Arc<dyn ExternalMappingAdmission> = Arc::new(Mapping);
        let mut sources = Vec::new();
        for number in [2u16, 0, 1] {
            let mut facts = vec![
                ("split.no".into(), 2, number.to_le_bytes().to_vec()),
                ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
                ("split.tensors.count".into(), 5, 2i32.to_le_bytes().to_vec()),
            ];
            if number == 0 {
                facts.extend(wire::engine_tokenizer_facts(7));
                facts.push((
                    "general.quantization_version".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ));
            }
            let tensors = if number == 0 {
                vec![]
            } else {
                let (name, values) = if number == 1 {
                    ("short.original", short)
                } else {
                    ("long.original", long)
                };
                vec![(
                    name.into(),
                    0,
                    vec![2],
                    values.into_iter().flat_map(f32::to_le_bytes).collect(),
                )]
            };
            let file = format!("original-{number}.gguf");
            std::fs::write(
                directory.path().join(&file),
                wire::container(&facts, &tensors),
            )
            .unwrap();
            sources.push(
                OpenedWeightSource::open_confined(directory.path(), &file, &file)
                    .unwrap()
                    .admit_and_map(admission.clone(), || Ok(()))
                    .unwrap(),
            );
        }
        let group = AdmittedGgufGroup::from_sources(&sources, 3, 65536, || Ok(())).unwrap();
        assert_eq!(group.index().tensor_sources["short.original"], 2);
        assert_eq!(group.index().tensor_sources["long.original"], 0);
        let requirements = [
            UnvalidatedSourceValue {
                original_key: "short.original".into(),
                elements: 2,
            },
            UnvalidatedSourceValue {
                original_key: "long.original".into(),
                elements: 2,
            },
        ];
        admit(&group, &requirements)
    }
    #[test]
    fn cold_factor_values_scan_both_original_reordered_members_and_retry_after_each_invalid_bank() {
        scan([1.25, 2.5], [3.75, 4.5]).unwrap();
        for invalid in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for bank in ["short.original", "long.original"] {
                let result = if bank == "short.original" {
                    scan([1.25, invalid], [3.75, 4.5])
                } else {
                    scan([1.25, 2.5], [3.75, invalid])
                };
                let error = result.err().unwrap().to_string();
                assert!(
                    error.contains(bank)
                        && error.contains("element 1")
                        && error.contains("finite and strictly positive")
                        && error.contains("original-"),
                    "{error}"
                );
                scan([1.25, 2.5], [3.75, 4.5]).unwrap();
            }
        }
    }
}
