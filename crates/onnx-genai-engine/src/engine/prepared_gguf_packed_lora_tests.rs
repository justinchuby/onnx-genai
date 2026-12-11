fn decode_packed_q_coefficient(payload: &[u8], q4: bool) -> Vec<f32> {
    let mut output = Vec::new();
    if q4 {
        assert_eq!(payload.len() % 144, 0);
        for block in payload.chunks_exact(144) {
            let d = half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let minimum = half::f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
            let scale_bytes = &block[4..16];
            let quants = &block[16..144];
            for group in 0..8 {
                let (scale, min) = if group < 4 {
                    (scale_bytes[group] & 63, scale_bytes[group + 4] & 63)
                } else {
                    (
                        (scale_bytes[group + 4] & 15) | ((scale_bytes[group - 4] >> 6) << 4),
                        (scale_bytes[group + 4] >> 4) | ((scale_bytes[group] >> 6) << 4),
                    )
                };
                for lane in 0..32 {
                    let packed = quants[(group / 2) * 32 + lane];
                    let quant = if group % 2 == 0 {
                        packed & 15
                    } else {
                        packed >> 4
                    };
                    output.push(d * f32::from(scale) * f32::from(quant) - minimum * f32::from(min));
                }
            }
        }
    } else {
        assert_eq!(payload.len() % 34, 0);
        for block in payload.chunks_exact(34) {
            let scale = half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            output.extend(block[2..].iter().map(|code| scale * f32::from(*code as i8)));
        }
    }
    output
}
// Original packed GGUF base plus real GGUF factors; independently authored bytes.
fn packed_lora_fixture(q4_k: bool) -> oracle::Fixture {
    let hidden = if q4_k { 256 } else { 32 };
    let mut fixture = oracle::Fixture::new(hidden, vec![hidden / 8]);
    let target = "blk.0.attn_q.weight";
    let raw = fixture
        .wire
        .iter_mut()
        .find(|(name, _, _, _)| name == target)
        .unwrap();
    let mut packed = Vec::new();
    let mut decoded = Vec::new();
    if q4_k {
        raw.1 = 12; // Actual GGML Q4_K, 256 values / 144 bytes.
        for block in 0..hidden * hidden / 256 {
            let d = half::f16::from_f32(1. / 4096.);
            let dmin = half::f16::from_f32(1. / 8192.);
            packed.extend(d.to_bits().to_le_bytes());
            packed.extend(dmin.to_bits().to_le_bytes());
            let scales = std::array::from_fn::<_, 8, _>(|g| ((g * 13 + block * 7) % 63 + 1) as u8);
            let minima = std::array::from_fn::<_, 8, _>(|g| ((g * 19 + block * 3 + 5) % 64) as u8);
            let mut encoded = [0u8; 12];
            for g in 0..4 {
                encoded[g] = scales[g] | ((scales[g + 4] >> 4) << 6);
                encoded[g + 4] = minima[g] | ((minima[g + 4] >> 4) << 6);
                encoded[g + 8] = (scales[g + 4] & 15) | ((minima[g + 4] & 15) << 4);
            }
            packed.extend(encoded);
            let levels =
                std::array::from_fn::<_, 256, _>(|i| ((i * 7 + block * 11 + 3) % 16) as u8);
            for chunk in 0..4 {
                for lane in 0..32 {
                    packed.push(levels[chunk * 64 + lane] | (levels[chunk * 64 + 32 + lane] << 4));
                }
            }
            // Independent numeric levels from the wire's authored group facts,
            // not runtime unpack/dequantize helpers or actual Native output.
            for (i, &level) in levels.iter().enumerate() {
                let g = i / 32;
                decoded.push(
                    d.to_f32() * f32::from(scales[g]) * f32::from(level)
                        - dmin.to_f32() * f32::from(minima[g]),
                );
            }
        }
    } else {
        raw.1 = 8; // Q8_0: f16 scale then 32 signed codes.
        for block in 0..hidden * hidden / 32 {
            let d = half::f16::from_f32(if block % 2 == 0 {
                1. / 128.
            } else {
                -1. / 256.
            });
            packed.extend(d.to_bits().to_le_bytes());
            for lane in 0..32 {
                let code = ((lane * 11 + block * 7) % 31) as i8 - 15;
                packed.push(code as u8);
                decoded.push(d.to_f32() * f32::from(code));
            }
        }
    }
    assert_eq!(decoded.len(), hidden * hidden);
    let from_bytes = decode_packed_q_coefficient(&packed, q4_k);
    near(
        &from_bytes,
        &decoded,
        "independent original packed byte decoder vs authored levels",
    );
    raw.3 = packed;
    fixture.weights.insert(target.into(), from_bytes);
    fixture
}
fn packed_lora_factors(hidden: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let a = (0..2 * hidden)
        .map(|i| ((i * 7 % 17) as f32 - 8.) * 0.01)
        .collect::<Vec<_>>();
    let b = (0..hidden * 2)
        .map(|i| ((i * 11 % 19) as f32 - 9.) * 0.015)
        .collect::<Vec<_>>();
    let facts = vec![
        ("general.type".into(), 8, bare_lora_wire::string("adapter")),
        ("adapter.type".into(), 8, bare_lora_wire::string("lora")),
        ("adapter.lora.alpha".into(), 6, 2f32.to_le_bytes().to_vec()),
    ];
    let tensors = vec![
        (
            "blk.0.attn_q.weight.lora_a".into(),
            0,
            vec![2, hidden as u64],
            a.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            "blk.0.attn_q.weight.lora_b".into(),
            0,
            vec![hidden as u64, 2],
            b.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ];
    (bare_lora_wire::container(&facts, &tensors), a, b)
}
fn packed_lora_oracle(q4: bool, a: &[f32], b: &[f32], scale: f32) -> oracle::Fixture {
    let mut fixture = packed_lora_fixture(q4);
    let h = fixture.hidden;
    let weight = fixture.weights.get_mut("blk.0.attn_q.weight").unwrap();
    for out in 0..h {
        for input in 0..h {
            weight[out * h + input] += scale
                * (0..2)
                    .map(|r| b[out * 2 + r] * a[r * h + input])
                    .sum::<f32>();
        }
    }
    fixture
}
fn assert_packed_actual(
    engine: &mut Engine,
    q4: bool,
    a: &[f32],
    b: &[f32],
    scale: f32,
    request: crate::GenerateRequest,
) {
    let scalar = packed_lora_oracle(q4, a, b, scale);
    let actual = engine.generate(request).unwrap();
    assert_eq!(actual.token_ids.len(), 2);
    let mut ids = vec![1usize, 3, 2];
    for step in 0..2 {
        let expected = scalar.reference(&ids, 1., 1);
        let row = &expected["logits"][(ids.len() - 1) * 7..ids.len() * 7];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let logz = max
            + row
                .iter()
                .map(|v| f64::from(*v - max).exp())
                .sum::<f64>()
                .ln() as f32;
        let scores = actual.logprobs.as_ref().unwrap().get(step).unwrap().top();
        assert_eq!(scores.len(), 7);
        for (id, &expected_logit) in row.iter().enumerate() {
            let got = scores
                .iter()
                .find(|(token, _)| *token == id as u32)
                .unwrap()
                .1;
            near(
                &[got],
                &[expected_logit - logz],
                "original packed GGUF LoRA full model score",
            );
        }
        let selected = (1..7).fold(0, |best, i| if row[i] > row[best] { i } else { best });
        assert_eq!(actual.token_ids[step], selected as u32);
        ids.push(selected);
    }
    assert_eq!(engine.native_decode_session_mut().unwrap().current_len(), 4);
    cache_oracle(engine, &scalar.reference(&ids[..4], 1., 1));
}
fn packed_base_gate(q4: bool) {
    let root = tempfile::tempdir().unwrap();
    let external = tempfile::tempdir().unwrap();
    let fixture = packed_lora_fixture(q4);
    let hidden = fixture.hidden;
    // This authored source always contains a version-2 block-quantized matrix.
    let mut facts = fixture.bare_facts(128);
    assert!(facts.iter().all(|(name, _, _)| name != "general.quantization_version"));
    facts.push(("general.quantization_version".into(), 4, 2u32.to_le_bytes().to_vec()));
    let original = bare_lora_wire::container(&facts, &fixture.wire);
    let base = root.path().join("base.gguf");
    std::fs::write(&base, &original).unwrap();
    let (bytes, a, b) = packed_lora_factors(hidden);
    let adapter = external.path().join("adapter.gguf");
    std::fs::write(&adapter, &bytes).unwrap();
    let before = packed_lora_oracle(q4, &a, &b, 0.).reference(&[1, 3, 2], 1., 1);
    let after = packed_lora_oracle(q4, &a, &b, 1.).reference(&[1, 3, 2], 1., 1);
    assert!(
        before["logits"]
            .iter()
            .zip(&after["logits"])
            .any(|(a, b)| (a - b).abs() > 0.0001 * (1. + b.abs())),
        "fixture must distinguish packed q-LoRA at existing Native tolerance"
    );
    let mut engine = Engine::from_dir(&base, gguf_lora_config(&adapter, true)).unwrap();
    let graph = engine.native_decode_session_mut().unwrap().compiled_graph();
    let compiled_identity = std::ptr::from_ref(graph);
    assert!(graph.model_metadata_props.iter().any(|entry| {
        entry.key == "pkg.nxrt.model_source" && entry.value == "gguf"
    }));
    let format = if q4 {
        b"gguf:q4_k".as_slice()
    } else {
        b"gguf:q8_0".as_slice()
    };
    let packed_nodes = graph
        .nodes
        .iter()
        .filter(|(_, node)| {
            node.domain == onnx_runtime_ir::RUNTIME_DOMAIN && node.op_type == "BlockQuantizedMatMul"
        })
        .map(|(_, node)| node)
        .collect::<Vec<_>>();
    assert_eq!(
        packed_nodes.len(),
        1,
        "the only original packed q-projection must survive as exactly one actual packed base"
    );
    let packed = packed_nodes[0];
    assert!(
        matches!(packed.attr("format"),Some(onnx_runtime_ir::Attribute::String(v))if v.as_slice()==format)
    );
    assert_eq!(
        packed
            .attr("_nxrt_stream_decoded_rows")
            .and_then(onnx_runtime_ir::Attribute::as_int),
        Some(1)
    );
    assert_eq!(
        onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::from_node(packed).unwrap(),
        onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::Float32
    );
    assert!(
        !graph
            .nodes
            .iter()
            .any(|(_, node)| node.op_type == "DequantizePacked"),
        "only packed q-projection exists; its full DQP must disappear from actual compiled graph"
    );
    for scale in [0., 1., -1., 0.5, 0.] {
        assert_packed_actual(
            &mut engine,
            q4,
            &a,
            &b,
            scale,
            gguf_lora_request(Some(scale)),
        );
        assert!(
            std::ptr::eq(
                compiled_identity,
                engine.native_decode_session_mut().unwrap().compiled_graph()
            ),
            "hot factor update must keep the actual compiled base graph owner"
        );
    }
    let mut invalid = gguf_lora_request(None);
    invalid.options.adapter_selection = Some(
        crate::AdapterSelection::default()
            .with_row([crate::AdapterActivation::new("unknown-packed-adapter", 1.)]),
    );
    assert!(
        format!("{:#}", engine.generate(invalid).unwrap_err()).contains("unknown-packed-adapter")
    );
    assert_packed_actual(&mut engine, q4, &a, &b, 0., gguf_lora_request(None));
    let mut active = Engine::from_dir(&base, gguf_lora_config(&adapter, false)).unwrap();
    let mut inherited = gguf_lora_request(Some(1.));
    inherited.options.adapter_selection = None;
    assert_packed_actual(&mut active, q4, &a, &b, 1., inherited);
    assert_eq!(std::fs::read(&base).unwrap(), original);
    assert_eq!(std::fs::read(&adapter).unwrap(), bytes);
}
#[test]
fn original_q8_0_gguf_lora_compiles_streamed_base_and_matches_full_scalar_cached_scores() {
    packed_base_gate(false)
}
#[test]
fn original_q4_k_gguf_lora_compiles_streamed_base_and_matches_full_scalar_cached_scores() {
    packed_base_gate(true)
}

#[test]
fn bare_q8_0_gguf_defaults_to_ggml_arithmetic_on_native_cpu() {
    use onnx_runtime_ir::packed_arithmetic::ActivationArithmetic;

    let root = tempfile::tempdir().unwrap();
    let fixture = packed_lora_fixture(false);
    let mut facts = fixture.bare_facts(128);
    facts.push((
        "general.quantization_version".into(),
        4,
        2u32.to_le_bytes().to_vec(),
    ));
    let base = root.path().join("base.gguf");
    std::fs::write(&base, bare_lora_wire::container(&facts, &fixture.wire)).unwrap();

    let mut engine = Engine::from_dir(&base, config()).unwrap();
    let graph = engine.native_decode_session_mut().unwrap().compiled_graph();
    assert!(graph.model_metadata_props.iter().any(|entry| {
        entry.key == "pkg.nxrt.model_source" && entry.value == "gguf"
    }));
    let packed = graph
        .nodes
        .iter()
        .find_map(|(_, node)| (node.op_type == "BlockQuantizedMatMul").then_some(node))
        .expect("the original Q8_0 projection must stay packed");
    assert_eq!(
        ActivationArithmetic::from_node(packed).unwrap(),
        ActivationArithmetic::AutoGgmlQ8_0
    );
    assert!(
        !graph
            .nodes
            .iter()
            .any(|(_, node)| node.op_type == "DequantizePacked")
    );

    let mut request = gguf_lora_request(None);
    request.options.adapter_selection = None;
    let result = engine.generate(request).unwrap();
    assert_eq!(result.token_ids.len(), 2);
    assert!(result.logprobs.unwrap().iter().all(|row| {
        row.top().len() == 7 && row.top().iter().all(|(_, score)| score.is_finite())
    }));
}
