//! Header/semantic-role tests, not a Qwen4 execution or full support claim.
use onnx_genai_mobius::gguf::qwen4exp_facts::{
    FactLimits, MixerRoles, Qwen4ExpDefinition, StateGeometry, ValueHeadOrder, View,
};
use onnx_genai_mobius::nn::GatedDeltaOutputGate;
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufMetadataValue, gguf_index};
#[allow(dead_code)] // Canonical wire fixture also exposes adapter helpers unused by this header test.
mod wire {
    include!("support/build_gguf_lora.rs");
}
fn integer(key: &str, value: u32) -> wire::Fact {
    (format!("qwen4exp.{key}"), 4, value.to_le_bytes().to_vec())
}
fn real(key: &str, value: f32) -> wire::Fact {
    (format!("qwen4exp.{key}"), 6, value.to_le_bytes().to_vec())
}
fn array(key: &str, kind: u32, values: &[i64]) -> wire::Fact {
    let mut bytes = kind.to_le_bytes().to_vec();
    bytes.extend(u64::try_from(values.len()).unwrap().to_le_bytes());
    for &value in values {
        match kind {
            4 => bytes.extend(u32::try_from(value).unwrap().to_le_bytes()),
            7 => bytes.push(u8::try_from(value).unwrap()),
            11 => bytes.extend(value.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    (format!("qwen4exp.{key}"), 9, bytes)
}
fn tensor(name: &str, shape: &[usize]) -> wire::Tensor {
    let count = shape.iter().product::<usize>();
    (
        name.into(),
        0,
        shape.iter().map(|&n| u64::try_from(n).unwrap()).collect(),
        2.0_f32.to_le_bytes().repeat(count),
    )
}
fn residual(tensors: &mut Vec<wire::Tensor>, stem: &str, hidden: usize, write: bool) {
    let width = 2 * hidden;
    tensors.push(tensor(&format!("{stem}_norm.weight"), &[2, hidden]));
    tensors.push(tensor(&format!("{stem}_up.weight"), &[width, 2]));
    tensors.push(tensor(
        &format!(
            "{stem}_{}.weight",
            if write { "down_inject" } else { "down" }
        ),
        &[if write { 4 } else { 2 }, width],
    ));
}
fn fixture(hidden: usize, extra_mtp: bool, packed: bool) -> Vec<u8> {
    let stored = if extra_mtp { 3 } else { 2 };
    let mut facts = vec![
        ("general.architecture".into(), 8, wire::string("qwen4exp")),
        integer("block_count", stored),
        integer("nextn_predict_layers", u32::from(extra_mtp)),
        integer("embedding_length", u32::try_from(hidden).unwrap()),
        integer("context_length", 32),
        integer("hyper_connection.count", 2),
        integer("hyper_connection.low_rank", 2),
        real("attention.layer_norm_rms_epsilon", 0.00001),
        integer("attention.head_count", 1),
        integer("attention.head_count_kv", 1),
        integer("attention.key_length", 2),
        integer("attention.value_length", 2),
        integer("rope.dimension_count", 2),
        real("rope.freq_base", 10_000_000.0),
        array("rope.dimension_sections", 4, &[1, 0, 0]),
        integer("ssm.conv_kernel", 2),
        integer("ssm.state_size", 2),
        integer("ssm.group_count", 1),
        integer("ssm.time_step_rank", 2),
        integer("ssm.inner_size", 4),
        integer("attention.indexer.head_count", 1),
        integer("attention.indexer.key_length", 2),
        integer("attention.indexer.top_k", 4),
        array(
            "attention.compress_ratios",
            4,
            if extra_mtp { &[0, 2, 2] } else { &[0, 2] },
        ),
        array(
            "attention.recurrent_layers",
            7,
            if extra_mtp { &[1, 0, 0] } else { &[1, 0] },
        ),
        integer("expert_count", 2),
        integer("expert_used_count", 1),
        integer("expert_feed_forward_length", 2),
        integer("expert_shared_feed_forward_length", 2),
        real("expert_weights_scale", 0.75),
        array("ple.layers", 4, &[0]),
        integer("ple.ngram_size", 3),
        integer("ple.heads_per_ngram", 1),
        integer("ple.conv_kernel", 2),
        integer("ple.eos_token_id", 2),
        integer("ple.image_token_id", 0),
        integer(
            "embedding_length_per_layer_input",
            u32::try_from(hidden / 2).unwrap(),
        ),
        array(
            "ple.layer_multipliers",
            11,
            &[9_223_372_036_854_775_707, -9_223_372_036_854_775_706, 13],
        ),
        array("ple.head_offsets", 11, &[0, 3]),
        array("ple.head_vocab_sizes", 11, &[3, 5]),
    ];
    // Keep the source type strings/shape arrays real; no metadata-only tensor aliases.
    let mut tensors = vec![
        tensor("token_embd.weight", &[7, hidden]),
        tensor("per_layer_token_embd.weight", &[8, hidden / 2]),
        tensor("per_layer_token_embd.scale", &[1]),
    ];
    residual(&mut tensors, "output_hc", hidden, false);
    for layer in 0..usize::try_from(stored).unwrap() {
        let stem = format!("blk.{layer}");
        residual(&mut tensors, &format!("{stem}.hc_attn"), hidden, true);
        residual(&mut tensors, &format!("{stem}.hc_ffn"), hidden, true);
        if layer == 0 {
            tensors.extend([
                tensor(&format!("{stem}.attn_qkv_gate.weight"), &[12, hidden]),
                tensor(&format!("{stem}.ssm_beta_alpha.weight"), &[4, hidden]),
                tensor(&format!("{stem}.ssm_a"), &[2]),
                tensor(&format!("{stem}.ssm_dt.bias"), &[2]),
                tensor(&format!("{stem}.ssm_conv1d.weight"), &[8, 2]),
                tensor(&format!("{stem}.ssm_norm.weight"), &[2]),
                tensor(&format!("{stem}.ssm_out.weight"), &[hidden, 4]),
            ]);
            tensors.extend([
                tensor(&format!("{stem}.ple_key.weight"), &[2 * hidden, hidden]),
                tensor(&format!("{stem}.ple_value.weight"), &[hidden, hidden]),
                tensor(&format!("{stem}.ple_norm_key.weight"), &[2, hidden]),
                tensor(&format!("{stem}.ple_norm_query.weight"), &[2, hidden]),
                tensor(&format!("{stem}.ple_norm_conv.weight"), &[2, hidden]),
                tensor(&format!("{stem}.ple_conv1d.weight"), &[2 * hidden, 2]),
            ]);
        } else {
            for (suffix, shape) in [
                ("attn_q.weight", vec![4, hidden]),
                ("attn_k.weight", vec![2, hidden]),
                ("attn_v.weight", vec![2, hidden]),
                ("attn_output.weight", vec![hidden, 2]),
                ("attn_q_norm.weight", vec![2]),
                ("attn_k_norm.weight", vec![2]),
                ("indexer.q_proj.weight", vec![2, hidden]),
                ("indexer.k_proj.weight", vec![2, hidden]),
                ("indexer.q_norm.weight", vec![2]),
                ("indexer.k_norm.weight", vec![2]),
            ] {
                tensors.push(tensor(&format!("{stem}.{suffix}"), &shape));
            }
        }
        for (suffix, shape) in [
            ("ffn_gate_inp.weight", vec![2, hidden]),
            ("ffn_gate_up_exps.weight", vec![2, 4, hidden]),
            ("ffn_down_exps.weight", vec![2, hidden, 2]),
            ("ffn_gate_shexp.weight", vec![2, hidden]),
            ("ffn_up_shexp.weight", vec![2, hidden]),
            ("ffn_down_shexp.weight", vec![hidden, 2]),
            ("ffn_gate_inp_shexp.weight", vec![hidden]),
        ] {
            tensors.push(tensor(&format!("{stem}.{suffix}"), &shape));
        }
        if extra_mtp && layer == 2 {
            tensors.extend([
                tensor(
                    &format!("{stem}.nextn.eh_proj.weight"),
                    &[hidden, 2 * hidden],
                ),
                tensor(&format!("{stem}.nextn.enorm.weight"), &[hidden]),
                tensor(&format!("{stem}.nextn.hnorm.weight"), &[2, hidden]),
            ]);
            residual(
                &mut tensors,
                &format!("{stem}.nextn.hc_head"),
                hidden,
                false,
            );
        }
    }
    if packed {
        facts.push((
            "general.quantization_version".into(),
            4,
            2u32.to_le_bytes().to_vec(),
        ));
        assert_eq!(hidden, 32);
        let target = tensors
            .iter_mut()
            .find(|tensor| tensor.0 == "blk.0.attn_qkv_gate.weight")
            .unwrap();
        target.1 = 2;
        target.3 = vec![0; 12 * 18]; // Actual GGML Q4_0: one 32-element / 18-byte block per row.
    }
    wire::container(&facts, &tensors)
}
fn limits() -> FactLimits {
    FactLimits {
        max_layers: 16,
        max_tensors: 1024,
        max_array_values: 4096,
    }
}
#[test]
fn qwen4exp_real_index_preserves_merged_roles_exact_hashes_and_mixed_state_geometry() {
    let bytes = fixture(2, true, false);
    let index = gguf_index(&bytes, u64::try_from(bytes.len()).unwrap()).unwrap();
    let model = Qwen4ExpDefinition::from_index(&index, limits()).unwrap();
    assert_eq!(model.geometry().trunk_layers, 2);
    assert_eq!(model.geometry().stored_layers, 3);
    assert_eq!(model.geometry().rope_base, 10_000_000.);
    assert_eq!(model.geometry().rope_sections, [1, 0, 0]);
    assert_eq!(model.output().source().binding().name, "token_embd.weight");
    let MixerRoles::GatedDelta {
        qkv,
        z,
        beta,
        alpha,
        output_gate,
        stored_v,
        stored_out_v,
        ..
    } = &model.layers()[0].mixer
    else {
        panic!("actual linear layer missing")
    };
    assert_eq!(*output_gate, GatedDeltaOutputGate::Sigmoid);
    assert_eq!(*stored_v, ValueHeadOrder::TiledRepeatKey);
    assert_eq!(*stored_out_v, ValueHeadOrder::TiledRepeatKey);
    assert_eq!(qkv.source().binding().name, z.source().binding().name);
    assert_eq!(qkv.source().binding().logical_shape, [12, 2]);
    assert_eq!(qkv.shape(), [8, 2]);
    assert_eq!(z.shape(), [4, 2]);
    assert_eq!(beta.source().binding().name, alpha.source().binding().name);
    assert_eq!(
        model.layers()[0].moe.gate.source().binding().name,
        model.layers()[0].moe.up.source().binding().name
    );
    assert!(model.layers()[0].moe.normalize_selected);
    assert_eq!(model.layers()[0].moe.routed_output_scale, 0.75);
    let MixerRoles::Qsa { query, gate, .. } = &model.layers()[1].mixer else {
        panic!("actual QSA layer missing")
    };
    assert!(matches!(
        query.steps(),
        [View::InterleavedHeadHalf { half: 0, .. }]
    ));
    assert!(matches!(
        gate.steps(),
        [View::InterleavedHeadHalf { half: 1, .. }]
    ));
    let ple = model.layers()[0].ple.as_ref().unwrap();
    assert_eq!(
        ple.multipliers,
        [9_223_372_036_854_775_707, -9_223_372_036_854_775_706, 13]
    );
    assert_eq!(ple.embedding_only_token, 2);
    assert_eq!(ple.conv.shape(), [4, 2]);
    assert_eq!(model.mtp().len(), 1);
    assert!(model.layers()[2].mtp);
    assert!(model.layers()[2].ple.is_none());
    assert!(model.states().iter().any(|state| matches!(
        state,
        StateGeometry::Ple {
            token_history: 2,
            conv_history: 3,
            ..
        }
    )));
    for (name, source) in model.sources() {
        let original = &index.tensors[name];
        assert_eq!(
            source.byte_range(),
            (original.storage.offset, original.storage.bytes)
        );
        assert_eq!(source.binding().storage_shape, original.storage.shape);
    }
}
#[test]
fn qwen4exp_original_packed_storage_is_not_repacked_or_given_fake_source_shapes() {
    let bytes = fixture(32, false, true);
    let index = gguf_index(&bytes, u64::try_from(bytes.len()).unwrap()).unwrap();
    let model = Qwen4ExpDefinition::from_index(&index, limits()).unwrap();
    let MixerRoles::GatedDelta { qkv, z, .. } = &model.layers()[0].mixer else {
        panic!("missing linear layer")
    };
    assert_eq!(qkv.source().binding().storage_dtype, DataType::Uint8);
    assert!(qkv.source().binding().packed_format.is_some());
    assert_eq!(qkv.source().binding().logical_shape, [12, 32]);
    assert_eq!(qkv.source().byte_range().1, 216);
    assert_eq!(z.source().byte_range(), qkv.source().byte_range());
}
#[test]
fn qwen4exp_unknown_semantics_hadamard_missing_roles_and_limits_refuse_then_healthy_retry() {
    let bytes = fixture(2, false, false);
    for mode in [
        "unknown",
        "hadamard",
        "missing",
        "range",
        "expert_width",
        "shared_width",
    ] {
        let mut index = gguf_index(&bytes, u64::try_from(bytes.len()).unwrap()).unwrap();
        match mode {
            "expert_width" => {
                index.metadata.remove("qwen4exp.expert_feed_forward_length");
            }
            "shared_width" => {
                index
                    .metadata
                    .remove("qwen4exp.expert_shared_feed_forward_length");
            }
            "unknown" => {
                index.metadata.insert(
                    "qwen4exp.attention.unimplemented_softcap",
                    GgufMetadataValue::Float32(1.),
                );
            }
            "hadamard" => {
                index.metadata.insert(
                    "prism.hadamard.gdn_v_grouped",
                    GgufMetadataValue::Bool(true),
                );
            }
            "missing" => {
                index.tensors.remove("blk.0.ssm_a");
            }
            "range" => {
                index.tensors.get_mut("blk.0.ssm_a").unwrap().storage.offset = usize::MAX;
            }
            _ => unreachable!(),
        }
        let error = match Qwen4ExpDefinition::from_index(&index, limits()) {
            Ok(_) => panic!("{mode} must reject"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(
            message.contains(match mode {
                "expert_width" => "expert_feed_forward_length",
                "shared_width" => "expert_shared_feed_forward_length",
                "unknown" => "unimplemented_softcap",
                "hadamard" => "Hadamard",
                "missing" | "range" => "ssm_a",
                _ => unreachable!(),
            }),
            "{message}"
        );
        let healthy = gguf_index(&bytes, u64::try_from(bytes.len()).unwrap()).unwrap();
        assert!(Qwen4ExpDefinition::from_index(&healthy, limits()).is_ok());
    }
    let index = gguf_index(&bytes, u64::try_from(bytes.len()).unwrap()).unwrap();
    assert!(
        Qwen4ExpDefinition::from_index(
            &index,
            FactLimits {
                max_layers: 1,
                ..limits()
            }
        )
        .is_err()
    );
    assert!(
        Qwen4ExpDefinition::from_index(
            &index,
            FactLimits {
                max_tensors: 1,
                ..limits()
            }
        )
        .is_err()
    );
    assert!(
        Qwen4ExpDefinition::from_index(
            &index,
            FactLimits {
                max_array_values: 1,
                ..limits()
            }
        )
        .is_err()
    );
    assert!(Qwen4ExpDefinition::from_index(&index, limits()).is_ok());
}
