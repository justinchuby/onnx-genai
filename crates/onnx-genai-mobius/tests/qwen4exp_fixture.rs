//! Structure/source closure only; these tests do not claim model execution.
#[allow(dead_code)]
mod fixture {
    include!("support/qwen4exp_fixture.rs");
}
use fixture::SyntheticQwen4Fixture;
use onnx_genai_mobius::gguf::qwen4exp_facts::{FactLimits, MixerRoles, Qwen4ExpDefinition};
use onnx_runtime_loader::{GgufMetadataValue as M, gguf_index};
fn limits() -> FactLimits {
    FactLimits {
        max_layers: 4,
        max_tensors: 256,
        max_array_values: 1024,
    }
}
#[test]
fn synthetic_qwen4exp_complete_roles_have_nonuniform_original_storage_and_independent_widths() {
    let fixture = SyntheticQwen4Fixture::new();
    let bytes = fixture.single_file();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let definition = Qwen4ExpDefinition::from_index(&index, limits()).unwrap();
    assert_eq!(definition.layers().len(), 2);
    assert!(definition.mtp().is_empty());
    assert_eq!(definition.layers()[0].moe.intermediate, 3);
    assert_eq!(definition.layers()[0].moe.shared_intermediate, 5);
    assert_eq!(definition.layers()[0].moe.selected, 2);
    assert!(definition.layers()[0].ple.is_some());
    assert!(matches!(
        definition.layers()[0].mixer,
        MixerRoles::GatedDelta { .. }
    ));
    assert!(matches!(
        definition.layers()[1].mixer,
        MixerRoles::Qsa { .. }
    ));
    assert!(!index.metadata.contains_key("qwen4exp.feed_forward_length"));
    for (name, source) in definition.sources() {
        let tensor = &index.tensors[name];
        assert_eq!(
            source.byte_range(),
            (tensor.storage.offset, tensor.storage.bytes)
        );
        let raw = &bytes[tensor.storage.offset..tensor.storage.offset + tensor.storage.bytes];
        let values = raw
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert!(values.iter().all(|v| v.is_finite()));
        if name.ends_with("ssm_a") {
            assert!(values.iter().all(|v| *v < 0.));
        }
        if name.contains("norm") {
            assert!(values.iter().any(|v| *v != 1.));
        }
    }
    assert_eq!(definition.sources().len(), fixture.tensors().len());
}
#[test]
fn synthetic_qwen4exp_metadata_only_first_shard_retains_each_real_tensor_payload() {
    let fixture = SyntheticQwen4Fixture::new();
    let single = fixture.single_file();
    let files = fixture.split_files();
    let original = gguf_index(&single, single.len() as u64).unwrap();
    let indices = files
        .iter()
        .map(|b| gguf_index(b, b.len() as u64).unwrap())
        .collect::<Vec<_>>();
    assert!(indices[0].tensors.is_empty());
    assert!(matches!(indices[0].metadata["split.no"], M::Uint16(0)));
    assert!(matches!(indices[0].metadata["split.count"], M::Uint16(3)));
    assert!(
        matches!(indices[0].metadata["split.tensors.count"],M::Int32(n) if n==fixture.tensors().len() as i32)
    );
    assert!(indices[1..].iter().all(|i| i.metadata.len() == 3));
    let mut count = 0;
    for member in 1..3 {
        for (name, tensor) in &indices[member].tensors {
            assert_eq!(fixture.tensor_member(name), Some(member));
            count += 1;
            let old = &original.tensors[name].storage;
            let new = &tensor.storage;
            assert_eq!(
                &single[old.offset..old.offset + old.bytes],
                &files[member][new.offset..new.offset + new.bytes]
            );
        }
    }
    assert_eq!(count, fixture.tensors().len());
}
