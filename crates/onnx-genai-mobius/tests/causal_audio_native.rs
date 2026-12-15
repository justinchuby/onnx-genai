use onnx_genai_metadata::TensorDimension;
use onnx_genai_mobius::{
    builder::Limits,
    gguf::causal_audio::{self, BuildOptions, EncoderSemantics},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{AdmittedGgufGroup, KeyedWeightFile};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;

#[path = "support/native_projection_inventory.rs"]
mod projection_inventory;
#[path = "support/admitted_gguf_source.rs"]
mod source;
#[path = "support/build_gguf_lora.rs"]
mod wire;

fn options() -> BuildOptions {
    BuildOptions {
        max_layers: 64,
        max_tensors: 1024,
        limits: Limits {
            max_nodes: 8192,
            max_inline_bytes: 65536,
        },
    }
}

fn fixture() -> Vec<u8> {
    let mut facts = vec![
        ("general.architecture".into(), 8, wire::string("clip")),
        ("clip.audio.projector_type".into(), 8, wire::string("lfm3a")),
        ("clip.has_audio_encoder".into(), 7, vec![1]),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            6,
            1e-5f32.to_le_bytes().to_vec(),
        ),
    ];
    for (field, n) in [
        ("block_count", 2),
        ("embedding_length", 4),
        ("projection_dim", 6),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("window_size", 2),
        ("num_mel_bins", 8),
    ] {
        facts.push((
            format!("clip.audio.{field}"),
            4,
            u32::to_le_bytes(n).to_vec(),
        ));
    }
    let mut tensors = Vec::new();
    let mut add = |name: &str, dims: &[usize], norm: bool| {
        let salt = tensors.len() as f32 + 1.;
        let data = (0..dims.iter().product())
            .map(|i| {
                let v = (i as f32 * 0.73 + salt * 0.37).sin();
                if norm { 1. + 0.1 * v } else { 0.2 * v }
            })
            .flat_map(f32::to_le_bytes)
            .collect();
        tensors.push((
            name.into(),
            0,
            dims.iter().map(|n| *n as u64).collect(),
            data,
        ));
    };
    for (ordinal, channels, input, kernel) in [
        (0, 2, 1, 3),
        (2, 2, 1, 3),
        (3, 2, 2, 1),
        (5, 2, 1, 3),
        (6, 2, 2, 1),
    ] {
        add(
            &format!("a.conv1d.{ordinal}.weight"),
            &[channels, input, kernel, kernel],
            false,
        );
        add(
            &format!("a.conv1d.{ordinal}.bias"),
            &[channels, 1, 1],
            false,
        );
    }
    add("a.pre_encode.out.weight", &[4, 2], false);
    add("a.pre_encode.out.bias", &[4], false);
    for i in 0..2 {
        for role in ["ln1", "ln2"] {
            add(&format!("a.blk.{i}.{role}.weight"), &[4], true);
        }
        for (role, shape) in [
            ("ffn_gate", [8, 4]),
            ("ffn_up", [8, 4]),
            ("ffn_down", [4, 8]),
        ] {
            add(&format!("a.blk.{i}.{role}.weight"), &shape, false);
        }
        if i == 0 {
            add("a.blk.0.conv_pw1.weight", &[12, 4], false);
            add("a.blk.0.conv_dw.weight", &[4, 3], false);
            add("a.blk.0.conv_pw2.weight", &[4, 4], false);
        } else {
            for (role, shape) in [
                ("attn_q", [4, 4]),
                ("attn_k", [2, 4]),
                ("attn_v", [2, 4]),
                ("attn_out", [4, 4]),
            ] {
                add(&format!("a.blk.1.{role}.weight"), &shape, false);
            }
            add("a.blk.1.attn_q_norm.weight", &[2], true);
            add("a.blk.1.attn_k_norm.weight", &[2], true);
        }
    }
    add("a.post_ln.weight", &[4], true);
    add("mm.a.mlp.0.weight", &[4], true);
    add("mm.a.mlp.0.bias", &[4], false);
    add("mm.a.mlp.1.weight", &[6, 4], false);
    add("mm.a.mlp.1.bias", &[6], false);
    add("mm.a.mlp.3.weight", &[6, 6], false);
    add("mm.a.mlp.3.bias", &[6], false);
    wire::container(&facts, &tensors)
}

fn run(path: &std::path::Path, packed: bool) {
    let original = source::open(path);
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&original),
        1,
        original.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let built = causal_audio::build_encoder(
        &group,
        EncoderSemantics {
            rope_base: 1e6,
            connector_epsilon: 1e-5,
            downsample_strides: vec![2, 2, 2],
        },
        options(),
    )
    .unwrap();
    let frame_count = 35;
    let mel: Vec<_> = (0..built.mel_bins * frame_count)
        .map(|n| (n as f32 * 0.39).sin() * 0.7)
        .collect();
    let initial = || {
        built
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .map(|p| {
                let shape = p
                    .initializer
                    .as_ref()
                    .unwrap()
                    .contract
                    .shape
                    .iter()
                    .map(|d| match d {
                        TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                        _ => panic!("fixed initializer"),
                    })
                    .collect();
                (
                    p.input.clone(),
                    Tensor::zeros(DataType::Float32, shape).unwrap(),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let pairs: Vec<_> = built
        .state_groups
        .iter()
        .flat_map(|g| &g.ports)
        .map(|p| (p.input.clone(), p.output.clone(), p.maximum_extent))
        .collect();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.artifact.graph,
            vec![KeyedWeightFile::gguf_source(original)],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    projection_inventory::record(if packed { "encoder" } else { "fixture_encoder" }, &session);
    if packed {
        assert!(
            session
                .graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "BlockQuantizedMatMul")
        );
        assert!(
            !session
                .graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "DequantizePacked")
        );
    }
    let names: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
    let mut execute = |chunks: &[usize], reset: bool| {
        let mut carry = initial();
        let mut features = Vec::new();
        let mut offset = 0;
        let mut position = 0;
        for &frames in chunks {
            if reset {
                carry = initial();
            }
            let data: Vec<_> = (0..built.mel_bins)
                .flat_map(|m| mel[m * frame_count + offset..][..frames].iter().copied())
                .collect();
            let input = Tensor::from_f32(&[1, 1, built.mel_bins, frames], &data).unwrap();
            let count = frames.div_ceil(built.frame_alignment);
            let positions: Vec<_> = (position..position + count).map(|n| n as i64).collect();
            let positions = Tensor::from_i64(&[1, count], &positions).unwrap();
            let mut inputs = vec![("mel", &input), ("position_ids", &positions)];
            inputs.extend(carry.iter().map(|(name, t)| (name.as_str(), t)));
            let out: BTreeMap<_, _> = names
                .iter()
                .cloned()
                .zip(session.run(&inputs).unwrap())
                .collect();
            features.extend_from_slice(out["inputs_embeds"].try_as_slice_f32().unwrap());
            for (input, output, bound) in &pairs {
                if let Some(max) = bound {
                    assert!(
                        out[output].shape[2] <= *max,
                        "{output} exceeded window {max}"
                    );
                }
                carry.insert(input.clone(), out[output].clone());
            }
            offset += frames;
            position += count;
        }
        assert_eq!(offset, frame_count);
        (features, carry)
    };
    let (whole, whole_state) = execute(&[frame_count], false);
    let (streamed, stream_state) = execute(&[8, 16, 11], false);
    assert_eq!(whole.len(), streamed.len());
    for (index, (a, b)) in whole.iter().zip(&streamed).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 0.002 * (1. + a.abs()),
            "feature {index}: {a} versus {b}"
        );
    }
    for (name, t) in whole_state {
        let a = t.try_as_slice_f32().unwrap();
        let b = stream_state[&name].try_as_slice_f32().unwrap();
        assert_eq!(a.len(), b.len(), "{name}");
        assert!(
            a.iter()
                .zip(b)
                .all(|(a, b)| (a - b).abs() <= 0.002 * (1. + a.abs())),
            "{name}"
        );
    }
    let (reset, _) = execute(&[8, 16, 11], true);
    assert!(
        whole.iter().zip(reset).any(|(a, b)| (a - b).abs() > 1e-5),
        "stream equivalence must require actual carried state"
    );
}

#[test]
fn causal_audio_original_roles_stream_across_downsample_conv_and_bounded_attention() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("audio.gguf");
    std::fs::write(&path, fixture()).unwrap();
    run(&path, false);
}

#[test]
#[ignore = "requires original Q8_0 Omni companion in LFM3_OMNI_MMPROJ"]
fn vendor_lfm3_omni_audio_encoder_streams_with_original_packed_weights() {
    let path =
        std::env::var_os("LFM3_OMNI_MMPROJ").expect("set LFM3_OMNI_MMPROJ to original companion");
    run(std::path::Path::new(&path), true);
}

fn codec_fixture() -> Vec<u8> {
    let facts = vec![
        ("general.architecture".into(), 8, wire::string("clip")),
        ("clip.has_gen_audio_encoder".into(), 7, vec![1]),
    ];
    let mut tensors = Vec::new();
    let mut add = |name: &str, dims: &[usize], norm: bool| {
        let salt = tensors.len() as f32 + 1.;
        let data = (0..dims.iter().product())
            .map(|i| {
                let v = (i as f32 * 0.73 + salt * 0.37).sin();
                if norm { 1. + 0.1 * v } else { 0.2 * v }
            })
            .flat_map(f32::to_le_bytes)
            .collect();
        tensors.push((
            name.into(),
            0,
            dims.iter().map(|n| *n as u64).collect(),
            data,
        ));
    };
    add("a.gen.wav.quant.first.codebook.weight", &[7, 2], false);
    for (stem, output, input) in [
        ("quant.first.out_proj", 3, 6),
        ("tfm.in_proj", 4, 3),
        ("tfm.out_proj", 10, 4),
    ] {
        add(&format!("a.gen.wav.{stem}.weight"), &[output, input], false);
        add(&format!("a.gen.wav.{stem}.bias"), &[output], false);
    }
    for i in 0..2 {
        let stem = format!("a.gen.wav.tfm.blk.{i}");
        for role in ["ln1", "ln2", "attn_post_norm", "ffn_post_norm"] {
            add(&format!("{stem}.{role}.weight"), &[4], true);
        }
        for (role, shape) in [
            ("ffn_gate", [8, 4]),
            ("ffn_up", [8, 4]),
            ("ffn_down", [4, 8]),
        ] {
            add(&format!("{stem}.{role}.weight"), &shape, false);
        }
        if i == 0 {
            add(&format!("{stem}.conv_pw1.weight"), &[12, 4], false);
            add(&format!("{stem}.conv_dw.weight"), &[4, 3], false);
            add(&format!("{stem}.conv_pw2.weight"), &[4, 4], false);
        } else {
            for (role, shape) in [
                ("attn_q", [4, 4]),
                ("attn_k", [2, 4]),
                ("attn_v", [2, 4]),
                ("attn_out", [4, 4]),
                ("attn_gate", [2, 4]),
            ] {
                add(&format!("{stem}.{role}.weight"), &shape, false);
            }
            add(&format!("{stem}.attn_q_norm.weight"), &[2], true);
            add(&format!("{stem}.attn_k_norm.weight"), &[2], true);
        }
    }
    add("a.gen.wav.tfm.output_norm.weight", &[4], true);
    wire::container(&facts, &tensors)
}

fn run_codec(path: &std::path::Path, packed: bool) {
    use onnx_genai_mobius::gguf::audio_codec::{CodecSemantics, build_codec};
    use onnx_genai_preprocess::audio::{
        AnalysisWindow, StreamingIstft, StreamingIstftConfig, WindowFunction, WindowSampling,
    };
    let original = source::open(path);
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&original),
        1,
        original.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let built = build_codec(
        &group,
        CodecSemantics {
            rope_base: 1e6,
            epsilon: 1e-5,
            attention_heads: if packed { 8 } else { 2 },
            kv_heads: if packed { 2 } else { 1 },
            window: if packed { 30 } else { 3 },
            frame_stack: if packed { 6 } else { 2 },
        },
        options(),
    )
    .unwrap();
    let pairs: Vec<_> = built.state_groups.iter().flat_map(|g| &g.ports).collect();
    let initial = || {
        pairs
            .iter()
            .map(|p| {
                let shape = p
                    .initializer
                    .as_ref()
                    .unwrap()
                    .contract
                    .shape
                    .iter()
                    .map(|d| match d {
                        TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                        _ => panic!("fixed initializer"),
                    })
                    .collect();
                (
                    p.input.clone(),
                    Tensor::zeros(DataType::Float32, shape).unwrap(),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let frame_count = 9;
    let codes: Vec<_> = (0..frame_count * built.codebooks)
        .map(|i| (i * 13 % built.vocabulary) as i64)
        .collect();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.artifact.graph,
            vec![KeyedWeightFile::gguf_source(original)],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    projection_inventory::record(if packed { "codec" } else { "fixture_codec" }, &session);
    if packed {
        assert!(
            session
                .graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "BlockQuantizedMatMul")
        );
        assert!(
            !session
                .graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "DequantizePacked")
        );
    }
    let names: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
    let mut execute = |chunks: &[usize], reset: bool| {
        let mut state = initial();
        let mut offset = 0;
        let mut polar = Vec::new();
        let n_fft = if packed { 1280 } else { 8 };
        let hop = n_fft / 4;
        assert_eq!(built.spectrum_bins, n_fft / 2 + 1);
        let mut synthesis = StreamingIstft::new(StreamingIstftConfig {
            n_fft,
            hop_length: hop,
            window: AnalysisWindow {
                function: WindowFunction::Hann,
                sampling: WindowSampling::Periodic,
            },
            trim_start: (n_fft - hop) / 2,
            trim_end: (n_fft - hop) / 2,
            max_frames_per_call: std::num::NonZeroUsize::new(
                frame_count * built.positions_per_frame,
            )
            .unwrap(),
        })
        .unwrap();
        let mut pcm = Vec::new();
        for &frames in chunks {
            if reset {
                state = initial();
            }
            let input = Tensor::from_i64(
                &[1, frames, built.codebooks],
                &codes[offset * built.codebooks..][..frames * built.codebooks],
            )
            .unwrap();
            let count = frames * built.positions_per_frame;
            let position = offset * built.positions_per_frame;
            let position: Vec<_> = (position..position + count).map(|p| p as i64).collect();
            let position = Tensor::from_i64(&[1, count], &position).unwrap();
            let mut inputs = vec![("codes", &input), ("position_ids", &position)];
            inputs.extend(state.iter().map(|(k, v)| (k.as_str(), v)));
            let output: BTreeMap<_, _> = names
                .iter()
                .cloned()
                .zip(session.run(&inputs).unwrap())
                .collect();
            let spectrum = output["polar"].try_as_slice_f32().unwrap();
            polar.extend_from_slice(spectrum);
            pcm.extend(synthesis.push(spectrum, false).unwrap());
            for p in &pairs {
                if let Some(max) = p.maximum_extent {
                    assert!(output[&p.output].shape[2] <= max);
                }
                state.insert(p.input.clone(), output[&p.output].clone());
            }
            offset += frames;
        }
        assert_eq!(offset, frame_count);
        assert_eq!(
            polar.len(),
            frame_count * built.positions_per_frame * built.spectrum_bins * 2
        );
        pcm.extend(synthesis.push(&[], true).unwrap());
        assert_eq!(pcm.len(), frame_count * built.positions_per_frame * hop);
        assert!(pcm.iter().all(|v| v.is_finite()));
        (polar, state, pcm)
    };
    let (whole, whole_state, whole_pcm) = execute(&[9], false);
    if packed {
        eprintln!(
            "original codec waveform: samples={}, peak={}",
            whole_pcm.len(),
            whole_pcm.iter().map(|v| v.abs()).fold(0., f32::max)
        );
        if let Some(dir) = std::env::var_os("LFM3_OMNI_OUTPUT_DIR") {
            let dir = std::path::Path::new(&dir);
            for (name, values) in [("codec-polar.f32", &whole), ("codec-pcm.f32", &whole_pcm)] {
                let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(dir.join(name), bytes).unwrap();
            }
        }
    }
    for chunks in [&[1, 2, 6][..], &[1, 1, 1, 1, 1, 1, 1, 1, 1][..]] {
        let (stream, state, pcm) = execute(chunks, false);
        assert!(whole.iter().zip(stream).all(|(a, b)| a.is_finite()
            && b.is_finite()
            && (a - b).abs() < 0.003 * (1. + a.abs())));
        let max_pcm = whole_pcm.iter().map(|v| v.abs()).fold(0., f32::max);
        let max_error = whole_pcm
            .iter()
            .zip(pcm)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        assert!(
            max_error <= 0.01 * (1e-6 + max_pcm),
            "waveform chunk error {max_error} for peak {max_pcm}"
        );
        for (name, t) in &whole_state {
            assert!(
                t.try_as_slice_f32()
                    .unwrap()
                    .iter()
                    .zip(state[name].try_as_slice_f32().unwrap())
                    .all(|(a, b)| (a - b).abs() < 0.003 * (1. + a.abs())),
                "{name}"
            );
        }
    }
    let (reset, _, _) = execute(&[1, 2, 6], true);
    assert!(whole.iter().zip(reset).any(|(a, b)| (a - b).abs() > 1e-5));
}

#[test]
fn original_codec_roles_stream_with_sandwich_norms_and_bounded_hybrid_state() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("codec.gguf");
    std::fs::write(&path, codec_fixture()).unwrap();
    run_codec(&path, false);
}

#[test]
#[ignore = "requires original Q8_0 Omni companion in LFM3_OMNI_MMPROJ"]
fn vendor_lfm3_omni_codec_streams_with_original_packed_weights() {
    let path =
        std::env::var_os("LFM3_OMNI_MMPROJ").expect("set LFM3_OMNI_MMPROJ to original companion");
    run_codec(std::path::Path::new(&path), true);
}

fn depth_fixture() -> (Vec<u8>, BTreeMap<String, Vec<f32>>) {
    let mut facts = vec![
        ("general.architecture".into(), 8, wire::string("clip")),
        (
            "clip.gen.audio.projector_type".into(),
            8,
            wire::string("lfm3a_gen"),
        ),
        (
            "clip.gen.audio.attention.layer_norm_epsilon".into(),
            6,
            1e-5f32.to_le_bytes().to_vec(),
        ),
    ];
    for (field, n) in [
        ("block_count", 2),
        ("embedding_length", 4),
        ("projection_dim", 6),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
    ] {
        facts.push((
            format!("clip.gen.audio.{field}"),
            4,
            u32::to_le_bytes(n).to_vec(),
        ));
    }
    let mut values = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut add = |name: &str, dims: &[usize], norm: bool| {
        let salt = tensors.len() as f32 + 1.;
        let data: Vec<_> = (0..dims.iter().product())
            .map(|i| {
                let v = (i as f32 * 0.73 + salt * 0.37).sin();
                if norm { 1. + 0.1 * v } else { 0.2 * v }
            })
            .collect();
        values.insert(name.to_string(), data.clone());
        tensors.push((
            name.into(),
            0,
            dims.iter().map(|n| *n as u64).collect(),
            data.into_iter().flat_map(f32::to_le_bytes).collect(),
        ));
    };
    add("a.gen.code.embd.weight", &[3, 5, 4], false);
    add("a.gen.code.out_embd.weight", &[15, 6], false);
    add("a.gen.code.mask_embd", &[4], false);
    add("a.gen.code.proj_in.weight", &[12, 6], false);
    add("a.gen.code.proj_in.bias", &[12], false);
    add("a.gen.code.output_norm.weight", &[4], true);
    add("a.gen.code.head_norm.weight", &[3, 4], true);
    for i in 0..2 {
        let stem = format!("a.gen.code.blk.{i}");
        for role in ["ln1", "ln2"] {
            add(&format!("{stem}.{role}.weight"), &[4], true);
        }
        for (role, shape) in [
            ("attn_q", [4, 4]),
            ("attn_k", [2, 4]),
            ("attn_v", [2, 4]),
            ("attn_out", [4, 4]),
            ("attn_gate", [2, 4]),
            ("ffn_gate", [8, 4]),
            ("ffn_up", [8, 4]),
            ("ffn_down", [4, 8]),
        ] {
            add(&format!("{stem}.{role}.weight"), &shape, false);
        }
        for role in ["attn_q_norm", "attn_k_norm"] {
            add(&format!("{stem}.{role}.weight"), &[2], true);
        }
    }
    (wire::container(&facts, &tensors), values)
}

fn scalar_depth(weights: &BTreeMap<String, Vec<f32>>, hidden: &[f32], codes: &[i64]) -> Vec<f32> {
    let w = |name: &str| weights[name].as_slice();
    let linear = |x: &[f32], name: &str, output: usize| {
        w(name)
            .chunks_exact(x.len())
            .take(output)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect::<Vec<f32>>()
    };
    let norm = |x: &[f32], scale: &[f32]| {
        let den = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
        x.iter()
            .zip(scale)
            .map(|(v, s)| v / den * s)
            .collect::<Vec<_>>()
    };
    let mut x = linear(hidden, "a.gen.code.proj_in.weight", 12);
    for i in 0..12 {
        x[i] += w("a.gen.code.proj_in.bias")[i]
            + if codes[i / 4] < 0 {
                w("a.gen.code.mask_embd")[i % 4]
            } else {
                w("a.gen.code.embd.weight")[(i / 4 * 5 + codes[i / 4] as usize) * 4 + i % 4]
            };
    }
    for layer in 0..2 {
        let stem = format!("a.gen.code.blk.{layer}");
        let normalized: Vec<_> = x
            .chunks_exact(4)
            .map(|x| norm(x, w(&format!("{stem}.ln1.weight"))))
            .collect();
        let project = |role: &str, width| {
            normalized
                .iter()
                .map(|x| linear(x, &format!("{stem}.{role}.weight"), width))
                .collect::<Vec<_>>()
        };
        let mut q = project("attn_q", 4);
        let mut k = project("attn_k", 2);
        let v = project("attn_v", 2);
        let gates = project("attn_gate", 2);
        for (values, role, heads) in [(&mut q, "attn_q_norm", 2), (&mut k, "attn_k_norm", 1)] {
            for (p, row) in values.iter_mut().enumerate() {
                for head in 0..heads {
                    let pair = norm(&row[head * 2..][..2], w(&format!("{stem}.{role}.weight")));
                    let (s, c) = (p as f32).sin_cos();
                    row[head * 2] = pair[0] * c - pair[1] * s;
                    row[head * 2 + 1] = pair[1] * c + pair[0] * s;
                }
            }
        }
        for p in 0..3 {
            let mut context = vec![0.; 4];
            for head in 0..2 {
                let mut scores: Vec<_> = (0..3)
                    .map(|s| {
                        (q[p][head * 2] * k[s][0] + q[p][head * 2 + 1] * k[s][1]) / 2f32.sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in &mut scores {
                    *s = (*s - max).exp();
                }
                let sum = scores.iter().sum::<f32>();
                let gate = 1. / (1. + (-gates[p][head]).exp());
                for d in 0..2 {
                    context[head * 2 + d] =
                        (0..3).map(|s| scores[s] / sum * v[s][d]).sum::<f32>() * gate;
                }
            }
            let out = linear(&context, &format!("{stem}.attn_out.weight"), 4);
            for d in 0..4 {
                x[p * 4 + d] += out[d];
            }
        }
        for row in x.chunks_exact_mut(4) {
            let normalized = norm(row, w(&format!("{stem}.ln2.weight")));
            let mut gate = linear(&normalized, &format!("{stem}.ffn_gate.weight"), 8);
            let up = linear(&normalized, &format!("{stem}.ffn_up.weight"), 8);
            for (a, b) in gate.iter_mut().zip(up) {
                *a = *a / (1. + (-*a).exp()) * b;
            }
            let out = linear(&gate, &format!("{stem}.ffn_down.weight"), 4);
            for (a, b) in row.iter_mut().zip(out) {
                *a += b;
            }
        }
    }
    let mut logits = Vec::new();
    for (cb, row) in x.chunks_exact(4).enumerate() {
        let row = norm(row, w("a.gen.code.output_norm.weight"));
        let row = norm(&row, &w("a.gen.code.head_norm.weight")[cb * 4..][..4]);
        for weight in w("a.gen.code.embd.weight")[cb * 20..][..20].chunks_exact(4) {
            logits.push(weight.iter().zip(&row).map(|(a, b)| a * b).sum());
        }
    }
    logits
}

fn run_depth(path: &std::path::Path, expected: Option<&BTreeMap<String, Vec<f32>>>) {
    use onnx_genai_mobius::gguf::depthformer::{DepthformerSemantics, build_depthformer};
    let original = source::open(path);
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&original),
        1,
        original.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let built =
        build_depthformer(&group, DepthformerSemantics { rope_base: 1e6 }, options()).unwrap();
    let hidden: Vec<_> = (0..built.backbone_width)
        .map(|i| (i as f32 * 0.17).sin() * 0.1)
        .collect();
    let input = Tensor::from_f32(&[1, 1, built.backbone_width], &hidden).unwrap();
    let mut pass = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.pass.graph,
            vec![KeyedWeightFile::gguf_source(original.clone())],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    projection_inventory::record(
        if expected.is_none() {
            "depthformer"
        } else {
            "fixture_depthformer"
        },
        &pass,
    );
    if expected.is_none() {
        assert!(
            pass.graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "DequantizePackedGather")
        );
        assert!(
            pass.graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "PackedGroupedMatMul")
        );
        assert!(
            !pass
                .graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "DequantizePacked")
        );
    }
    let mut outputs = Vec::new();
    for reveal in [false, true] {
        let mut ids = vec![-1; built.codebooks];
        if reveal {
            ids[built.codebooks - 1] = 1;
        }
        let codes = Tensor::from_i64(&[1, built.codebooks], &ids).unwrap();
        let output = pass
            .run(&[("codes", &codes), ("hidden_state", &input)])
            .unwrap();
        let values = output[0].try_as_slice_f32().unwrap().to_vec();
        assert_eq!(values.len(), built.codebooks * built.vocabulary);
        assert!(values.iter().all(|v| v.is_finite()));
        if expected.is_none()
            && let Some(dir) = std::env::var_os("LFM3_OMNI_OUTPUT_DIR")
        {
            for (name, data) in [
                ("depth-hidden.f32".to_string(), &hidden),
                (format!("depth-logits-{reveal}.f32"), &values),
            ] {
                let bytes: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
            }
        }
        if let Some(weights) = expected {
            let gold = scalar_depth(weights, &hidden, &ids);
            for (a, b) in values.iter().zip(gold) {
                assert!((a - b).abs() < 2e-5, "{a} versus scalar {b}");
            }
        }
        outputs.push(values);
    }
    assert!(
        outputs[0][..built.vocabulary]
            .iter()
            .zip(&outputs[1][..built.vocabulary])
            .any(|(a, b)| (a - b).abs() > 1e-6),
        "revealing the last codebook must influence the first through bidirectional attention"
    );
    let mut feedback = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.feedback.graph,
            vec![KeyedWeightFile::gguf_source(original)],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    projection_inventory::record(
        if expected.is_none() {
            "feedback"
        } else {
            "fixture_feedback"
        },
        &feedback,
    );
    let ids: Vec<_> = (0..built.codebooks)
        .map(|i| (i % built.vocabulary) as i64)
        .collect();
    let codes = Tensor::from_i64(&[1, built.codebooks], &ids).unwrap();
    let output = feedback.run(&[("codes", &codes)]).unwrap();
    assert_eq!(output[0].shape, [1, 1, built.backbone_width]);
    assert!(
        output[0]
            .try_as_slice_f32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    if let Some(weights) = expected {
        let table = &weights["a.gen.code.out_embd.weight"];
        for (d, a) in output[0].try_as_slice_f32().unwrap().iter().enumerate() {
            let gold = (0..built.codebooks)
                .map(|i| table[(i * built.vocabulary + ids[i] as usize) * built.backbone_width + d])
                .sum::<f32>();
            assert!((a - gold).abs() < 1e-6);
        }
    }
}

#[test]
fn original_depthformer_matches_scalar_bidirectional_masked_pass_and_feedback() {
    let (bytes, weights) = depth_fixture();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("depth.gguf");
    std::fs::write(&path, bytes).unwrap();
    run_depth(&path, Some(&weights));
}

#[test]
#[ignore = "requires original Q8_0 Omni companion in LFM3_OMNI_MMPROJ"]
fn vendor_lfm3_omni_depthformer_and_feedback_keep_original_weights_packed() {
    let path =
        std::env::var_os("LFM3_OMNI_MMPROJ").expect("set LFM3_OMNI_MMPROJ to original companion");
    run_depth(std::path::Path::new(&path), None);
}
