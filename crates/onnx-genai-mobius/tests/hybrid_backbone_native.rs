//! Synthetic complete hybrid topology: actual Native whole/chunk state contract.
//! Independent full-model scalar acceptance remains separate, not implied here.
#[allow(dead_code)]
mod fixture {
    include!("support/qwen4exp_fixture.rs");
}
use fixture::{SyntheticQwen4Fixture, TOKENS};
use onnx_genai_mobius::{
    builder::{GraphBuilder, Input, Limits, Module, Parameter, Value},
    component::TensorBinding,
    models::hybrid::*,
    nn::*,
};
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_loader::{KeyedWeightFile, gguf_index};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;
const EPS: f32 = 1e-5;
fn parameter(f: &SyntheticQwen4Fixture, name: &str) -> Parameter {
    let t = f.tensors().iter().find(|t| t.0 == name).unwrap();
    assert_eq!(t.1, 0);
    let shape =
        t.2.iter()
            .map(|&n| usize::try_from(n).unwrap())
            .collect::<Vec<_>>();
    Parameter::new(TensorBinding {
        name: name.into(),
        storage_dtype: DataType::Float32,
        storage_shape: shape.clone(),
        logical_shape: shape,
        packed_format: None,
    })
}
fn linear(f: &SyntheticQwen4Fixture, name: &str) -> Linear {
    Linear::new(parameter(f, name), None, DataType::Float32).unwrap()
}
fn stream_mixer(f: &SyntheticQwen4Fixture, stem: &str) -> StreamMixer {
    StreamMixer::new(
        StreamGeometry::new(2, 4, 2).unwrap(),
        GroupedRmsNorm::new(
            parameter(f, &format!("{stem}_norm.weight")),
            4,
            EPS,
            ScaleConvention::Effective,
        )
        .unwrap(),
        linear(f, &format!("{stem}_down.weight")),
        linear(f, &format!("{stem}_up.weight")),
    )
    .unwrap()
}
fn residual(f: &SyntheticQwen4Fixture, stem: &str) -> GatedResidual {
    GatedResidual::from_combined(
        StreamGeometry::new(2, 4, 2).unwrap(),
        GroupedRmsNorm::new(
            parameter(f, &format!("{stem}_norm.weight")),
            4,
            EPS,
            ScaleConvention::Effective,
        )
        .unwrap(),
        linear(f, &format!("{stem}_down_inject.weight")),
        linear(f, &format!("{stem}_up.weight")),
    )
    .unwrap()
}
fn shared(f: &SyntheticQwen4Fixture, stem: &str) -> RoutedWithShared {
    let routed = RoutedMlp::new(
        linear(f, &format!("{stem}.ffn_gate_inp.weight")),
        ExpertGateUp::concatenated(
            ExpertLinear::new(parameter(f, &format!("{stem}.ffn_gate_up_exps.weight"))).unwrap(),
            3,
        )
        .unwrap(),
        ExpertLinear::new(parameter(f, &format!("{stem}.ffn_down_exps.weight"))).unwrap(),
        Activation::Silu,
        Routing {
            selected: 2,
            normalization: SelectedNormalization::Sum { floor: 1e-8 },
            output_scale: 0.75,
        },
    )
    .unwrap();
    let shared = GatedMlp::new(
        onnx_genai_mobius::nn::ProjectionPair::separate(
            linear(f, &format!("{stem}.ffn_gate_shexp.weight")),
            linear(f, &format!("{stem}.ffn_up_shexp.weight")),
        )
        .unwrap(),
        linear(f, &format!("{stem}.ffn_down_shexp.weight")),
        Activation::Silu,
    )
    .unwrap();
    RoutedWithShared::from_vector_gate(
        routed,
        shared,
        parameter(f, &format!("{stem}.ffn_gate_inp_shexp.weight")),
        DataType::Float32,
    )
    .unwrap()
}
fn model(f: &SyntheticQwen4Fixture) -> HybridBackbone {
    let geometry = StreamGeometry::new(2, 4, 2).unwrap();
    let gdn = HybridMixer::gated_delta(
        GatedDeltaMixerConfig {
            hidden: 4,
            core: GatedDeltaConfig {
                key_heads: 2,
                value_heads: 4,
                key_width: 2,
                value_width: 2,
                l2_epsilon: 1e-6,
                query_scale: 1. / 2f32.sqrt(),
                trajectory: true,
            },
            dtype: DataType::Float32,
            norm_epsilon: EPS,
            output_gate: GatedDeltaOutputGate::Sigmoid,
            stored_value_layout: ValueHeadLayout::Tiled,
            output_value_layout: ValueHeadLayout::Tiled,
        },
        GatedDeltaMixerWeights {
            qkv_gate: ProjectionPairWeights::Concatenated(parameter(
                f,
                "blk.0.attn_qkv_gate.weight",
            )),
            beta_alpha: ProjectionPairWeights::Concatenated(parameter(
                f,
                "blk.0.ssm_beta_alpha.weight",
            )),
            convolution: parameter(f, "blk.0.ssm_conv1d.weight"),
            decay: parameter(f, "blk.0.ssm_a"),
            dt_bias: parameter(f, "blk.0.ssm_dt.bias"),
            norm: parameter(f, "blk.0.ssm_norm.weight"),
            output: parameter(f, "blk.0.ssm_out.weight"),
        },
    )
    .unwrap();
    let lookup = NGramLookup::new(
        parameter(f, "per_layer_token_embd.weight"),
        NGramConfig {
            size: 3,
            heads_per_order: 1,
            eos_token: 2,
            multipliers: vec![9_223_372_036_854_775_707, -9_223_372_036_854_775_706, 13],
            head_offsets: vec![0, 3],
            head_vocab_sizes: vec![3, 5],
        },
        DataType::Float32,
    )
    .unwrap()
    .with_scale(parameter(f, "per_layer_token_embd.scale"))
    .unwrap();
    let ple = ConditionedNGram::new(
        lookup,
        ConditionedNGramWeights {
            key: parameter(f, "blk.0.ple_key.weight"),
            value: parameter(f, "blk.0.ple_value.weight"),
            norm_key: parameter(f, "blk.0.ple_norm_key.weight"),
            norm_query: parameter(f, "blk.0.ple_norm_query.weight"),
            norm_conv: parameter(f, "blk.0.ple_norm_conv.weight"),
            convolution: parameter(f, "blk.0.ple_conv1d.weight"),
        },
        2,
        4,
        EPS,
    )
    .unwrap();
    let indexed = HybridMixer::indexed(
        IndexedMixerConfig {
            hidden: 4,
            query_heads: 2,
            kv_heads: 1,
            head_width: 2,
            rotary_width: 2,
            norm_epsilon: EPS,
            attention_scale: 1. / 2f32.sqrt(),
            token_budget: 4,
            indexer: PooledKeyIndexerConfig {
                hidden: 4,
                query_heads: 1,
                head_width: 2,
                rotary_width: 2,
                group_size: 2,
                dtype: DataType::Float32,
                norm_epsilon: EPS,
                count_layout: CompressionCountLayout::Batched,
            },
        },
        IndexedMixerWeights {
            query_gate: parameter(f, "blk.1.attn_q.weight"),
            key: parameter(f, "blk.1.attn_k.weight"),
            value: parameter(f, "blk.1.attn_v.weight"),
            output: parameter(f, "blk.1.attn_output.weight"),
            query_norm: parameter(f, "blk.1.attn_q_norm.weight"),
            key_norm: parameter(f, "blk.1.attn_k_norm.weight"),
            indexer: PooledKeyIndexerWeights {
                projection: IndexProjectionWeights::Separate {
                    query: parameter(f, "blk.1.indexer.q_proj.weight"),
                    key: parameter(f, "blk.1.indexer.k_proj.weight"),
                },
                query_norm: parameter(f, "blk.1.indexer.q_norm.weight"),
                key_norm: parameter(f, "blk.1.indexer.k_norm.weight"),
            },
        },
    )
    .unwrap();
    HybridBackbone::new(
        geometry,
        parameter(f, "token_embd.weight"),
        vec![
            HybridLayer::new(
                geometry,
                residual(f, "blk.0.hc_attn"),
                gdn,
                residual(f, "blk.0.hc_ffn"),
                shared(f, "blk.0"),
                Some(ple),
            )
            .unwrap(),
            HybridLayer::new(
                geometry,
                residual(f, "blk.1.hc_attn"),
                indexed,
                residual(f, "blk.1.hc_ffn"),
                shared(f, "blk.1"),
                None,
            )
            .unwrap(),
        ],
        stream_mixer(f, "output_hc"),
    )
    .unwrap()
}
#[derive(Clone)]
struct StateValue {
    shape: Vec<usize>,
    floats: Vec<f32>,
    integers: Vec<i64>,
}
impl StateValue {
    fn zero(shape: Vec<usize>) -> Self {
        Self {
            floats: vec![0.; shape.iter().product()],
            integers: vec![],
            shape,
        }
    }
    fn tokens() -> Self {
        Self {
            shape: vec![1, 2],
            floats: vec![],
            integers: vec![2, 2],
        }
    }
    fn dtype(&self) -> DataType {
        if self.integers.is_empty() {
            DataType::Float32
        } else {
            DataType::Int64
        }
    }
    fn tensor(&self) -> Tensor {
        if self.dtype() == DataType::Int64 {
            Tensor::from_i64(&self.shape, &self.integers).unwrap()
        } else {
            Tensor::from_f32(&self.shape, &self.floats).unwrap()
        }
    }
}
fn initial() -> BTreeMap<&'static str, StateValue> {
    BTreeMap::from([
        ("gconv", StateValue::zero(vec![1, 16, 1])),
        ("grecurrent", StateValue::zero(vec![1, 4, 2, 2])),
        ("ple_tokens", StateValue::tokens()),
        ("ple_conv", StateValue::zero(vec![1, 8, 3])),
        ("key", StateValue::zero(vec![1, 1, 0, 2])),
        ("value", StateValue::zero(vec![1, 1, 0, 2])),
        ("pooled", StateValue::zero(vec![1, 0, 2])),
        ("tail", StateValue::zero(vec![1, 2, 6])),
    ])
}
fn graph_builder() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 4096,
        max_inline_bytes: 1 << 20,
    })
}
fn input_edges(
    g: &mut GraphBuilder,
    s: usize,
    old: usize,
    state: &BTreeMap<&str, StateValue>,
) -> HybridInputs {
    let ids = g
        .input("ids", DataType::Int64, vec![1usize.into(), s.into()])
        .unwrap();
    let cos = g
        .input(
            "cos",
            DataType::Float32,
            vec![1usize.into(), s.into(), 2usize.into()],
        )
        .unwrap();
    let sin = g
        .input(
            "sin",
            DataType::Float32,
            vec![1usize.into(), s.into(), 2usize.into()],
        )
        .unwrap();
    let counts = g
        .input(
            "counts",
            DataType::Int64,
            vec![1usize.into(), (old + s + 1).into()],
        )
        .unwrap();
    let mut values = BTreeMap::new();
    for (&name, value) in state {
        values.insert(
            name,
            g.input(
                name,
                value.dtype(),
                value.shape.iter().map(|&n| n.into()).collect(),
            )
            .unwrap(),
        );
    }
    HybridInputs {
        token_ids: ids,
        cos,
        sin,
        boundary_counts: counts,
        states: vec![
            HybridLayerState {
                mixer: MixerState::GatedDelta(GatedDeltaState {
                    convolution: values["gconv"].clone(),
                    recurrent: values["grecurrent"].clone(),
                }),
                ple: Some(PleState {
                    token_history: values["ple_tokens"].clone(),
                    convolution: values["ple_conv"].clone(),
                }),
            },
            HybridLayerState {
                mixer: MixerState::Indexed(IndexedState {
                    key: values["key"].clone(),
                    value: values["value"].clone(),
                    pooled_keys: values["pooled"].clone(),
                    tail: values["tail"].clone(),
                }),
                ple: None,
            },
        ],
    }
}
fn output_states(outputs: HybridOutputs) -> Vec<(&'static str, Value)> {
    let mut values = vec![("hidden", outputs.hidden)];
    for state in outputs.states {
        match state.mixer {
            MixerState::GatedDelta(s) => {
                values.push(("gconv", s.convolution));
                values.push(("grecurrent", s.recurrent));
            }
            MixerState::Indexed(s) => {
                values.extend([
                    ("key", s.key),
                    ("value", s.value),
                    ("pooled", s.pooled_keys),
                    ("tail", s.tail),
                ]);
            }
        }
        if let Some(s) = state.ple {
            values.push(("ple_tokens", s.token_history));
            values.push(("ple_conv", s.convolution));
        }
    }
    values
}
fn lower(
    model: &HybridBackbone,
    f: &SyntheticQwen4Fixture,
    s: usize,
    old: usize,
    state: &BTreeMap<&str, StateValue>,
) -> (Graph, Vec<&'static str>) {
    let mut g = graph_builder();
    let inputs = input_edges(&mut g, s, old, state);
    let outputs = model.forward(&mut g.ops(), inputs).unwrap();
    let logits = Linear::new(parameter(f, "token_embd.weight"), None, DataType::Float32)
        .unwrap()
        .forward(&mut g.ops(), outputs.hidden.clone())
        .unwrap();
    let mut values = output_states(outputs);
    values.push(("logits", logits));
    let names = values.iter().map(|x| x.0).collect();
    // Carried inputs and task outputs have distinct ABI names. Numerical
    // observation aliases below remain stable and independent of that wiring.
    for (name, value) in values {
        g.output(&format!("next_{name}"), &value).unwrap();
    }
    (g.finish().unwrap(), names)
}
struct Execution {
    hidden: Vec<f32>,
    logits: Vec<f32>,
    state: BTreeMap<&'static str, StateValue>,
    steps: Vec<serde_json::Value>,
}
fn tensor_json(t: &Tensor) -> serde_json::Value {
    serde_json::json!({"dtype":if t.dtype==DataType::Int64 {"I64"}else{"F32"},
        "shape":t.shape,"values":if t.dtype==DataType::Int64 {serde_json::json!(t.to_vec_i64())}else{serde_json::json!(t.to_vec_f32())}})
}
fn run(
    model: &HybridBackbone,
    f: &SyntheticQwen4Fixture,
    path: &std::path::Path,
    chunks: &[usize],
) -> Execution {
    assert_eq!(chunks.iter().sum::<usize>(), TOKENS.len());
    let mut state = initial();
    let mut old = 0;
    let mut hidden = vec![];
    let mut logits = vec![];
    let mut steps = vec![];
    for &s in chunks {
        let (graph, names) = lower(model, f, s, old, &state);
        let original_names = graph
            .initializers()
            .keys()
            .filter_map(|&id| graph.value(id).name.as_deref())
            .collect::<Vec<_>>();
        assert!(original_names.contains(&"blk.0.attn_qkv_gate.weight"));
        assert!(original_names.contains(&"blk.1.attn_q.weight"));
        assert!(original_names.contains(&"blk.0.ffn_gate_up_exps.weight"));
        assert!(original_names.contains(&"blk.0.ffn_gate_inp_shexp.weight"));
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(graph, vec![KeyedWeightFile::gguf(path)])
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        // R=2 gives frequency1; actual absolute positions survive chunking.
        let cos = (old..old + s)
            .flat_map(|p| [(p as f32).cos(); 2])
            .collect::<Vec<_>>();
        let sin = (old..old + s)
            .flat_map(|p| [(p as f32).sin(); 2])
            .collect::<Vec<_>>();
        let mut inputs = vec![
            (
                "ids",
                Tensor::from_i64(&[1, s], &TOKENS[old..old + s]).unwrap(),
            ),
            ("cos", Tensor::from_f32(&[1, s, 2], &cos).unwrap()),
            ("sin", Tensor::from_f32(&[1, s, 2], &sin).unwrap()),
            (
                "counts",
                Tensor::from_i64(
                    &[1, old + s + 1],
                    &(0..=old + s).map(|n| n as i64).collect::<Vec<_>>(),
                )
                .unwrap(),
            ),
        ];
        for (&name, value) in &state {
            inputs.push((name, value.tensor()));
        }
        let borrowed = inputs.iter().map(|(n, t)| (*n, t)).collect::<Vec<_>>();
        let outputs = session.run(&borrowed).unwrap();
        assert_eq!(outputs.len(), names.len());
        let actual_inputs = inputs
            .iter()
            .map(|(name, t)| ((*name).to_owned(), tensor_json(t)))
            .collect::<serde_json::Map<_, _>>();
        let actual_outputs = names
            .iter()
            .zip(&outputs)
            .map(|(name, t)| ((*name).to_owned(), tensor_json(t)))
            .collect::<serde_json::Map<_, _>>();
        steps.push(serde_json::json!({"query_start":old,"query_length":s,"inputs":actual_inputs,"outputs":actual_outputs}));
        for (name, tensor) in names.into_iter().zip(outputs) {
            if name == "hidden" {
                hidden.extend(tensor.to_vec_f32());
            } else if name == "logits" {
                logits.extend(tensor.to_vec_f32());
            } else {
                state.insert(
                    name,
                    StateValue {
                        shape: tensor.shape.clone(),
                        floats: if tensor.dtype == DataType::Int64 {
                            vec![]
                        } else {
                            tensor.to_vec_f32()
                        },
                        integers: if tensor.dtype == DataType::Int64 {
                            tensor.to_vec_i64()
                        } else {
                            vec![]
                        },
                    },
                );
            }
        }
        let initial = session
            .initializer_store()
            .named_initializer("token_embd.weight")
            .unwrap();
        assert!(
            session
                .initializer_store()
                .external_mmap_provenance(initial.weight())
                .is_some()
        );
        old += s;
    }
    Execution {
        hidden,
        logits,
        state,
        steps,
    }
}
fn near(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() < 2e-4 * (1. + a.abs()),
            "[{i}] {a} != {b}"
        );
    }
}
#[test]
fn hybrid_backbone_original_merged_sources_native_whole_vs_eos_chunks_all_outputs_and_states() {
    let fixture = SyntheticQwen4Fixture::new();
    let bytes = fixture.single_file();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    assert_eq!(
        index.tensors["blk.0.attn_qkv_gate.weight"].storage.dtype,
        DataType::Float32
    );
    let model = model(&fixture);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let whole = run(&model, &fixture, &path, &[7]);
    let chunks = run(&model, &fixture, &path, &[2, 1, 2, 2]);
    near(&whole.hidden, &chunks.hidden);
    near(&whole.logits, &chunks.logits);
    for (name, a) in &whole.state {
        let b = &chunks.state[name];
        assert_eq!(a.shape, b.shape, "{name}");
        assert_eq!(a.integers, b.integers, "{name}");
        if *name == "pooled" {
            // prepare_compression_groups retains a raw unfinished tail. Whole
            // prefill may also cache its partial pool row; chunked execution
            // can leave that unused row padded until the group completes.
            // Only complete groups are selected. Compare all actual completed
            // rows here; independent reference checks EACH full exported table.
            let completed = TOKENS.len() / 2;
            let elements = completed * 2; // one index head of width2, batch1
            assert!(a.floats.len() >= elements && b.floats.len() >= elements);
            near(&a.floats[..elements], &b.floats[..elements]);
        } else {
            near(&a.floats, &b.floats);
        }
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    if let Some(directory) = std::env::var_os("NXRT_HYBRID_ORACLE_EXPORT_DIR") {
        use std::io::Write;
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        // New artifacts only, never overwrite an earlier execution receipt.
        let source = directory.join("synthetic-qwen4exp.gguf");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        let document = serde_json::json!({"version":1,"synthetic":true,"source_gguf":source,
            "source_gguf_bytes":bytes.len(),"source_gguf_sha256":null,
            "source_hash_status":"pending stdlib finalize_export.py; raw receipt remains immutable",
            "tokens":[TOKENS],"whole":{"chunk_sizes":[7],"steps":whole.steps},
            "chunked":{"chunk_sizes":[2,1,2,2],"steps":chunks.steps}});
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join("raw-export.json"))
            .unwrap();
        file.write_all(&serde_json::to_vec_pretty(&document).unwrap())
            .unwrap();
    }
}
#[test]
fn hybrid_backbone_late_foreign_state_refuses_before_any_graph_node_or_parameter_then_retry() {
    let fixture = SyntheticQwen4Fixture::new();
    let model = model(&fixture);
    let state = initial();
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let mut input = input_edges(&mut g, 1, 0, &state);
    let ids = input.token_ids.clone();
    let mut foreign = graph_builder();
    let bad = foreign
        .input(
            "late",
            DataType::Float32,
            vec![1usize.into(), 2usize.into(), 6usize.into()],
        )
        .unwrap();
    let MixerState::Indexed(state) = &mut input.states[1].mixer else {
        unreachable!()
    };
    state.tail = bad;
    let error = match model.forward(&mut g.ops(), input) {
        Ok(_) => panic!("late foreign state accepted"),
        Err(e) => e,
    };
    assert!(error.to_string().contains("different graph"), "{error:#}");
    let identity = g
        .ops()
        .onnx("Identity", &[Input::Value(&ids)], &[])
        .unwrap();
    g.output("healthy", &identity).unwrap();
    let graph = g.finish().unwrap();
    assert_eq!(graph.nodes().len(), 1);
    assert!(graph.initializers().is_empty());
    // Same reusable model still lowers the complete actual state/parameter graph.
    let _ = lower(&model, &fixture, 1, 0, &initial());
}
