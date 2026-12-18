//! Synthetic NemoChonk source contract plus native CPU stateful execution.
use nxrt_ir::{DataType, ai_ggml};
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_metadata::SequenceInputKind;
use nxrt_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[path = "support/build_gguf_lora.rs"]
mod wire;

#[derive(Debug)]
struct Mapping;
impl ExternalMappingAdmission for Mapping {
    fn reserve(
        &self,
        _: &Path,
        _: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}

struct Fixture {
    facts: Vec<wire::Fact>,
    tensors: Vec<wire::Tensor>,
}
impl Fixture {
    fn new() -> Self {
        let mut f = Self {
            facts: vec![],
            tensors: vec![],
        };
        f.string("general.architecture", "nemochonk");
        f.string("general.name", "tiny-nemochonk");
        f.uint("general.quantization_version", 2);
        f.uint("nemochonk.block_count", 3);
        f.uint("nemochonk.context_length", 32);
        f.uint("nemochonk.embedding_length", 8);
        f.uint("nemochonk.vocab_size", 10);
        f.uint("nemochonk.attention.head_count", 2);
        f.uint("nemochonk.attention.key_length", 4);
        f.uint("nemochonk.attention.value_length", 4);
        f.float("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
        f.float("nemochonk.attention.layer_norm_epsilon", 1e-6);
        f.uint("nemochonk.attention.indexer.head_count", 2);
        f.uint("nemochonk.attention.indexer.key_length", 4);
        f.uint("nemochonk.attention.indexer.top_k", 2);
        f.uint("nemochonk.hyper_connection.count", 3);
        f.uint("nemochonk.ssm.group_count", 2);
        f.uint("nemochonk.ssm.state_size", 128);
        f.uint("nemochonk.ssm.inner_size", 128);
        f.uint("nemochonk.ssm.time_step_rank", 2);
        f.uint("nemochonk.ssm.conv_kernel", 4);
        f.uint("nemochonk.expert_count", 4);
        f.uint("nemochonk.expert_used_count", 2);
        f.uint("nemochonk.expert_shared_count", 1);
        f.uint("nemochonk.expert_gating_func", 2);
        f.uint("nemochonk.moe_latent_size", 32);
        f.float("nemochonk.expert_weights_scale", 3.16);
        f.facts
            .push(("nemochonk.expert_weights_norm".into(), 7, vec![1]));
        f.string("nemochonk.router_bias_space", "score");
        f.array("nemochonk.attention.head_count_kv", &[0, 1, 0]);
        f.array("nemochonk.feed_forward_length", &[12, 0, 0]);
        f.array("nemochonk.expert_feed_forward_length", &[0, 32, 32]);
        f
    }
    fn string(&mut self, k: &str, v: &str) {
        self.facts.push((k.into(), 8, wire::string(v)));
    }
    fn uint(&mut self, k: &str, v: u32) {
        self.facts.push((k.into(), 4, v.to_le_bytes().to_vec()));
    }
    fn float(&mut self, k: &str, v: f32) {
        self.facts.push((k.into(), 6, v.to_le_bytes().to_vec()));
    }
    fn array(&mut self, k: &str, v: &[u32]) {
        let mut b = 4u32.to_le_bytes().to_vec();
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for n in v {
            b.extend_from_slice(&n.to_le_bytes());
        }
        self.facts.push((k.into(), 9, b));
    }
    fn token_table(&mut self) {
        let mut table = 8u32.to_le_bytes().to_vec();
        table.extend_from_slice(&10u64.to_le_bytes());
        for id in 0..10 {
            table.extend(wire::string(&format!("token_{id}")));
        }
        self.facts.push(("tokenizer.ggml.tokens".into(), 9, table));
    }
    fn tensor(&mut self, k: &str, shape: &[usize], values: &[f32]) {
        assert_eq!(values.len(), shape.iter().product::<usize>(), "{k}");
        self.tensors.push((
            k.into(),
            0,
            shape.iter().map(|&d| d as u64).collect(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }
    fn data(&mut self, k: &str, shape: &[usize], seed: u32, scale: f32) {
        let n = shape.iter().product();
        let mut s = seed;
        let values = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect::<Vec<_>>();
        self.tensor(k, shape, &values);
    }
    fn expert_bank(&mut self, name: &str) {
        let packed = (0..128)
            .flat_map(|row| {
                let mut block = [0x12u8; 17];
                block[0] = 123;
                block[1 + row % 16] = 0x9a;
                block
            })
            .collect();
        self.tensors
            .push((name.into(), 39, vec![1, 4, 32, 32], packed));
    }
    fn ones(&mut self, k: &str, shape: &[usize]) {
        let n = shape.iter().product();
        self.tensor(k, shape, &vec![1.0; n]);
    }
    fn zeros(&mut self, k: &str, shape: &[usize]) {
        let n = shape.iter().product();
        self.tensor(k, shape, &vec![0.0; n]);
    }
    fn linear(&mut self, stem: &str, out: usize, inp: usize, seed: u32) {
        self.data(&format!("{stem}.weight"), &[out, inp], seed, 0.15);
    }
    fn norm(&mut self, stem: &str, n: usize, bias: bool) {
        self.ones(&format!("{stem}.weight"), &[n]);
        if bias {
            self.zeros(&format!("{stem}.bias"), &[n]);
        }
    }
    fn stream(&mut self, stem: &str, seed: u32) {
        self.data(&format!("{stem}_read.weight"), &[3], seed, 0.2);
        self.data(&format!("{stem}_write.weight"), &[3], seed + 1, 0.2);
        self.data(&format!("{stem}_mix.weight"), &[3, 3], seed + 2, 0.15);
    }
    fn dense(&mut self, i: usize) {
        let s = format!("blk.{i}");
        self.norm(&format!("{s}.ffn_norm"), 8, false);
        self.stream(&format!("{s}.hc_ffn"), 50);
        self.linear(&format!("{s}.ffn_up"), 12, 8, 60);
        self.linear(&format!("{s}.ffn_down"), 8, 12, 61);
    }
    fn moe(&mut self, i: usize) {
        let s = format!("blk.{i}");
        self.norm(&format!("{s}.ffn_norm"), 8, false);
        self.stream(&format!("{s}.hc_ffn"), 70);
        self.data(&format!("{s}.hc_moe_read.weight"), &[3], 75, 0.2);
        self.norm(&format!("{s}.ffn_pre_exp_norm"), 8, false);
        self.norm(&format!("{s}.ffn_routed_norm"), 32, false);
        self.linear(&format!("{s}.ffn_gate_inp"), 4, 8, 76);
        self.zeros(&format!("{s}.exp_probs_b.bias"), &[4]);
        self.linear(&format!("{s}.ffn_latent_down"), 32, 8, 77);
        self.linear(&format!("{s}.ffn_latent_up"), 8, 32, 78);
        self.expert_bank(&format!("{s}.ffn_up_exps.weight"));
        self.expert_bank(&format!("{s}.ffn_down_exps.weight"));
        self.linear(&format!("{s}.ffn_up_shexp"), 32, 8, 81);
        self.linear(&format!("{s}.ffn_down_shexp"), 8, 32, 82);
    }
    fn gdp(&mut self, i: usize) {
        let s = format!("blk.{i}");
        let steps = if i == 0 { 3 } else { 2 };
        self.linear(&format!("{s}.attn_q"), 256, 8, 10);
        self.linear(&format!("{s}.attn_k"), 256 * steps, 8, 11);
        self.linear(&format!("{s}.attn_v"), 128 * steps, 8, 12);
        self.linear(&format!("{s}.attn_gate"), 128, 8, 13);
        self.linear(&format!("{s}.attn_output"), 8, 128, 14);
        self.data(
            &format!("{s}.ssm_conv1d.weight"),
            &[256 + steps * 384, 4],
            15,
            0.04,
        );
        self.linear(&format!("{s}.ssm_alpha"), 2, 8, 16);
        self.linear(&format!("{s}.ssm_beta"), 2 * steps, 8, 17);
        self.zeros(&format!("{s}.ssm_dt.bias"), &[2]);
        self.tensor(&format!("{s}.ssm_a.weight"), &[2], &[-0.3, -0.5]);
        self.ones(&format!("{s}.ssm_norm.weight"), &[128]);
    }
    fn mqa(&mut self, i: usize) {
        let s = format!("blk.{i}");
        self.linear(&format!("{s}.attn_q"), 8, 8, 20);
        self.linear(&format!("{s}.attn_k"), 4, 8, 21);
        self.linear(&format!("{s}.attn_v"), 4, 8, 22);
        self.linear(&format!("{s}.attn_output"), 8, 8, 23);
        self.norm(&format!("{s}.indexer.q_norm"), 8, true);
        self.norm(&format!("{s}.indexer.k_norm"), 4, true);
        self.linear(&format!("{s}.indexer.attn_q_b"), 8, 8, 24);
        self.linear(&format!("{s}.indexer.attn_k"), 4, 8, 25);
        self.linear(&format!("{s}.indexer.proj"), 2, 8, 26);
    }
    fn model(&mut self) {
        self.data("token_embd.weight", &[10, 8], 1, 0.1);
        self.data("output.weight", &[10, 8], 2, 0.1);
        self.norm("output_norm", 8, false);
        self.data("hc_head_read.weight", &[3], 3, 0.2);
        for i in 0..3 {
            let s = format!("blk.{i}");
            self.norm(&format!("{s}.attn_norm"), 8, false);
            self.stream(&format!("{s}.hc_attn"), 30 + i as u32 * 3);
            if i == 1 {
                self.mqa(i);
                self.moe(i);
            } else {
                self.gdp(i);
                if i == 0 {
                    self.dense(i);
                } else {
                    self.moe(i);
                }
            }
        }
    }

    fn mtp(&mut self) {
        self.facts.retain(|(key, ..)| {
            !matches!(
                key.as_str(),
                "nemochonk.block_count"
                    | "nemochonk.attention.head_count_kv"
                    | "nemochonk.feed_forward_length"
                    | "nemochonk.expert_feed_forward_length"
            )
        });
        self.uint("nemochonk.block_count", 4);
        self.uint("nemochonk.nextn_predict_layers", 1);
        self.array("nemochonk.attention.head_count_kv", &[0, 1, 0, 1]);
        self.array("nemochonk.feed_forward_length", &[12, 0, 0, 0]);
        self.array("nemochonk.expert_feed_forward_length", &[0, 32, 32, 32]);
        self.data("token_embd.weight", &[10, 8], 1, 0.1);
        self.data("output.weight", &[10, 8], 2, 0.1);
        self.mqa(3);
        self.moe(3);
        self.tensors.retain(|(key, ..)| !key.contains(".hc_"));
        self.norm("blk.3.attn_norm", 8, false);
        self.norm("blk.3.nextn.enorm", 8, false);
        self.norm("blk.3.nextn.hnorm", 8, false);
        self.norm("blk.3.nextn.shared_head_norm", 8, false);
        self.linear("blk.3.nextn.eh_proj", 8, 16, 314);
        for (_, _, shape, _) in &mut self.tensors {
            while shape.len() < 4 {
                shape.insert(0, 1);
            }
        }
    }
    fn write(&self, dir: &Path) -> Vec<u8> {
        let b = wire::container(&self.facts, &self.tensors);
        std::fs::write(dir.join("source.gguf"), &b).unwrap();
        b
    }
}

#[test]
fn nemo_mtp_rejects_proposals_outside_the_target_token_table() {
    let mut target = Fixture::new();
    target.model();
    target.token_table();
    let mut draft = Fixture::new();
    draft.mtp();
    draft.token_table();
    let target_bytes = wire::container(&target.facts, &target.tensors);
    let target = nxrt_loader::gguf_index(&target_bytes, target_bytes.len() as u64).unwrap();
    let bytes = wire::container(&draft.facts, &draft.tensors);
    let compatible = nxrt_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    gguf::validate_nemochonk_mtp_pair(&target, &compatible).unwrap();
    draft.tensors.retain(|(name, ..)| name != "output.weight");
    draft.data("output.weight", &[11, 8], 7, 0.1);
    let bytes = wire::container(&draft.facts, &draft.tensors);
    let incompatible = nxrt_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let error = gguf::validate_nemochonk_mtp_pair(&target, &incompatible).unwrap_err();
    assert!(error.to_string().contains("MTP token ranges"));
}

#[test]
fn nemo_mtp_consumes_target_hidden_and_advances_sparse_state() {
    let dir = tempfile::tempdir().unwrap();
    let mut f = Fixture::new();
    f.mtp();
    f.write(dir.path());
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "source.gguf", "source.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, 1024 * 1024, || Ok(()))
            .unwrap();
    assert!(gguf::resolve(&group, options(), None).is_err());
    let model = gguf::build_nemochonk_mtp_sidecar(&group, options(), None).unwrap();
    let state: Vec<_> = model
        .decoder_abi()
        .state_groups
        .iter()
        .flat_map(|group| &group.ports)
        .map(|p| (p.input.clone(), p.output.clone()))
        .collect();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(model.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let empty: BTreeMap<_, _> = session
        .inputs()
        .iter()
        .filter(|p| p.name.starts_with("past_"))
        .map(|p| {
            let shape: Vec<_> = p.shape.iter().map(|d| d.as_static().unwrap_or(0)).collect();
            (p.name.clone(), Tensor::from_f32(&shape, &[]).unwrap())
        })
        .collect();
    let outputs: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
    let mut run =
        |start: usize, tokens: &[i64], hidden: &[f32], past: &BTreeMap<String, Tensor>| {
            let mut inputs: Vec<_> = past
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor))
                .collect();
            let ids = Tensor::from_i64(&[1, tokens.len()], tokens).unwrap();
            let positions: Vec<_> = (start..start + tokens.len()).map(|i| i as i64).collect();
            let positions = Tensor::from_i64(&[1, tokens.len()], &positions).unwrap();
            let hidden = Tensor::from_f32(&[1, tokens.len(), 8], hidden).unwrap();
            inputs.extend([
                ("input_ids", &ids),
                ("position_ids", &positions),
                ("hidden_states", &hidden),
            ]);
            outputs
                .iter()
                .cloned()
                .zip(session.run(&inputs).unwrap())
                .collect::<BTreeMap<_, _>>()
        };
    let h: Vec<_> = (0..32).map(|i| (i as f32 * 0.4).sin()).collect();
    let prefill = run(0, &[1, 2, 3], &h[..24], &empty);
    assert_eq!(prefill["mtp_hidden_state"].shape, [1, 3, 8]);
    let past = state
        .iter()
        .map(|(input, output)| (input.clone(), prefill[output].clone()))
        .collect();
    let decoded = run(3, &[4], &h[24..], &past);
    let whole = run(0, &[1, 2, 3, 4], &h, &empty);
    assert_eq!(decoded["present_state.0.idx_k"].shape, [1, 4, 4]);
    let next = decoded["logits"].to_vec_f32();
    for (a, b) in next.iter().zip(&whole["logits"].to_vec_f32()[30..]) {
        assert!(a.is_finite() && (a - b).abs() < 1e-4, "{a} vs {b}");
    }
    let no_hidden = run(3, &[4], &[0.0; 8], &past);
    assert!(
        next.iter()
            .zip(no_hidden["logits"].to_vec_f32())
            .any(|(a, b)| (a - b).abs() > 1e-4),
        "draft logits must depend on target hidden rows"
    );
}

fn options() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: None,
        cache_dtype: DataType::Float32,
        max_layers: 100,
        max_tensors: 4096,
        max_nodes: 16384,
        max_inline_bytes: 1024 * 1024,
    }
}

#[test]
fn nemo_wide_residual_gdp_sparse_mqa_and_latent_moe_execute_and_carry() {
    let dir = tempfile::tempdir().unwrap();
    let mut f = Fixture::new();
    f.model();
    for (_, _, shape, _) in &mut f.tensors {
        while shape.len() < 4 {
            shape.insert(0, 1);
        }
    }
    f.write(dir.path());
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "source.gguf", "source.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, 64 * 1024 * 1024, || {
            Ok(())
        })
        .unwrap();
    let resolved = gguf::resolve(&group, options(), None).unwrap();
    assert_eq!(resolved.source_context(), 32);
    let short = gguf::inspect_headers(
        &group.index().index,
        BuildOptions {
            context_limit: std::num::NonZeroUsize::new(2),
            ..options()
        },
        None,
    )
    .unwrap();
    assert_eq!(short.max_sequence_length(), 2);
    assert!(
        short
            .decoder_abi()
            .state_groups
            .iter()
            .all(|group| group.name != "dsa_indexer")
    );
    assert!(
        short
            .graph()
            .nodes()
            .values()
            .all(|n| n.op_type != ai_ggml::LIGHTNING_INDEXER)
    );
    let built = resolved
        .build_with_attention_mask_and_hybrid_extras(
            SequenceInputKind::TokenIds,
            Limits {
                max_nodes: 16384,
                max_inline_bytes: 1024 * 1024,
            },
            None,
            None,
            None,
            false,
            false,
            gguf::HybridExportExtras {
                export_mtp_hidden: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        built
            .graph
            .nodes()
            .values()
            .any(|n| n.domain() == ai_ggml::DOMAIN && n.op_type == ai_ggml::LIGHTNING_INDEXER)
    );
    assert_eq!(
        built
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "LinearAttention")
            .count(),
        2
    );
    assert_eq!(
        built
            .graph
            .nodes()
            .values()
            .filter(|n| n.domain() == "pkg.gguf" && n.op_type == "MulMatId")
            .count(),
        4
    );
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let initial = session
        .inputs()
        .iter()
        .map(|p| (p.name.clone(), p.shape.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "input_ids".into(),
        Tensor::from_i64(&[1, 3], &[1, 2, 3]).unwrap(),
    );
    inputs.insert(
        "position_ids".into(),
        Tensor::from_i64(&[1, 3], &[0, 1, 2]).unwrap(),
    );
    for (name, shape) in &initial {
        if name.starts_with("past_") {
            let dims = shape
                .iter()
                .map(|n| n.as_static().unwrap_or(0))
                .collect::<Vec<_>>();
            inputs.insert(
                name.clone(),
                Tensor::from_f32(&dims, &vec![0.0; dims.iter().product()]).unwrap(),
            );
        }
    }
    let refs = inputs
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect::<Vec<_>>();
    let outputs = session.run(&refs).unwrap();
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let map = names
        .iter()
        .zip(&outputs)
        .map(|(k, v)| (k.as_str(), v))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(map["logits"].shape, vec![1, 3, 10]);
    assert_eq!(map["mtp_hidden_state"].shape, [1, 3, 8]);
    assert!(map["logits"].to_vec_f32().iter().all(|v| v.is_finite()));
    assert!(
        map["present_state.0.gdp_ssm"]
            .to_vec_f32()
            .iter()
            .any(|&v| v != 0.0)
    );
    assert_eq!(map["present_state.0.gdp_ssm"].shape, [1, 2, 128, 64]);
    assert_eq!(map["present.1.key"].shape, vec![1, 1, 3, 4]);
    assert_eq!(map["present_state.1.idx_k"].shape, vec![1, 3, 4]);
    let mut next = BTreeMap::new();
    next.insert("input_ids".into(), Tensor::from_i64(&[1, 1], &[4]).unwrap());
    next.insert(
        "position_ids".into(),
        Tensor::from_i64(&[1, 1], &[3]).unwrap(),
    );
    for name in initial.keys().filter(|k| k.starts_with("past_")) {
        let out = name
            .replace("past_key_values.", "present.")
            .replace("past_state.", "present_state.");
        next.insert(name.clone(), map[out.as_str()].clone());
    }
    let refs = next
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect::<Vec<_>>();
    let out = session.run(&refs).unwrap();
    assert_eq!(out[0].shape, vec![1, 1, 10]);
    let decoded = out[0].to_vec_f32();
    inputs.insert(
        "input_ids".into(),
        Tensor::from_i64(&[1, 4], &[1, 2, 3, 4]).unwrap(),
    );
    inputs.insert(
        "position_ids".into(),
        Tensor::from_i64(&[1, 4], &[0, 1, 2, 3]).unwrap(),
    );
    let refs = inputs
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect::<Vec<_>>();
    let whole = session.run(&refs).unwrap()[0].to_vec_f32();
    for (a, b) in decoded.into_iter().zip(&whole[30..]) {
        assert!(a.is_finite() && (a - b).abs() < 1e-4, "{a} vs {b}");
    }
}
