//! Opt-in Native MRoPE decoder and windowed image request tests. No serving
//! route or waveform preprocessing is invoked.
#![cfg(feature = "native-backend")]

use nxrt_engine::multimodal::positions::{MropeCursor, MropePositions, MropeSpan};
use nxrt_ir::DataType;
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_mobius::gguf::{self, BuildOptions};
use nxrt_preprocess::image::ImageGridPlan;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[allow(
    dead_code,
    reason = "The shared decoder oracle covers other architectures."
)]
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));

    impl Fixture {
        pub(super) fn qwen2vl_container(&self, sections: Option<&[u32]>) -> Vec<u8> {
            self.qwen2vl_container_with_template(sections, Some(super::IMAGE_TEMPLATE))
        }

        pub(super) fn qwen2vl_container_with_template(
            &self,
            sections: Option<&[u32]>,
            template: Option<&str>,
        ) -> Vec<u8> {
            let mut facts = self.bare_facts(64);
            facts.retain(|(name, _, _)| name != "tokenizer.chat_template");
            if let Some(template) = template {
                facts.push(("tokenizer.chat_template".into(), 8, wire::string(template)));
            }
            for (name, _, value) in &mut facts {
                if name == "general.architecture" {
                    *value = wire::string("qwen2vl");
                } else if name == "tokenizer.huggingface.json" {
                    let mut tokenizer: serde_json::Value =
                        serde_json::from_slice(&value[8..]).unwrap();
                    tokenizer["model"]["vocab"]["<image>"] = 7.into();
                    let added = tokenizer["added_tokens"].as_array_mut().unwrap();
                    for (id, content) in [(3, "c"), (4, "d"), (7, "<image>")] {
                        added.push(serde_json::json!({
                            "id": id, "content": content, "special": true, "single_word": false,
                            "lstrip": false, "rstrip": false, "normalized": false
                        }));
                    }
                    *value = wire::string(&tokenizer.to_string());
                } else if let Some(suffix) = name.strip_prefix("llama.") {
                    *name = format!("qwen2vl.{suffix}");
                }
            }
            if let Some(sections) = sections {
                let mut value = 4u32.to_le_bytes().to_vec();
                value.extend((sections.len() as u64).to_le_bytes());
                value.extend(sections.iter().flat_map(|x| x.to_le_bytes()));
                facts.push(("qwen2vl.rope.dimension_sections".into(), 9, value));
            }
            wire::container(&facts, &self.wire)
        }
    }

    pub(super) fn windowed_projector(width: usize) -> Vec<u8> {
        let mut f = Fixture::new(8, vec![]);
        f.wire.clear();
        f.weights.clear();
        let mut facts = vec![
            ("general.architecture".into(), 8, wire::string("clip")),
            (
                "clip.vision.projector_type".into(),
                8,
                wire::string("qwen2.5vl_merger"),
            ),
            ("clip.has_vision_encoder".into(), 7, vec![1]),
            (
                "clip.vision.attention.layer_norm_epsilon".into(),
                6,
                1e-6f32.to_le_bytes().to_vec(),
            ),
        ];
        for (field, value) in [
            ("image_size", 8),
            ("patch_size", 2),
            ("embedding_length", 8),
            ("feed_forward_length", 16),
            ("projection_dim", width),
            ("attention.head_count", 2),
            ("block_count", 1),
            ("spatial_merge_size", 2),
            ("n_wa_pattern", 2),
            ("window_size", 8),
            ("image_min_pixels", 32),
        ] {
            facts.push((
                format!("clip.vision.{field}"),
                4,
                (value as u32).to_le_bytes().to_vec(),
            ));
        }
        for (key, shape, norm) in [
            ("v.patch_embd.weight", &[8, 3, 2, 2][..], false),
            ("v.patch_embd.weight.1", &[8, 3, 2, 2][..], false),
            ("v.blk.0.ln1.weight", &[8][..], true),
            ("v.blk.0.ln2.weight", &[8][..], true),
            ("v.blk.0.attn_qkv.weight", &[24, 8][..], false),
            ("v.blk.0.attn_out.weight", &[8, 8][..], false),
            ("v.blk.0.ffn_gate.weight", &[16, 8][..], false),
            ("v.blk.0.ffn_up.weight", &[16, 8][..], false),
            ("v.blk.0.ffn_down.weight", &[8, 16][..], false),
            ("mm.input_norm.weight", &[8][..], true),
            ("mm.0.weight", &[32, 32][..], false),
            ("mm.2.weight", &[width, 32][..], false),
        ] {
            f.add(key.into(), shape, norm);
        }
        wire::container(&facts, &f.wire)
    }
}
use oracle::Fixture;

const SECTIONS: [u32; 4] = [2, 1, 3, 0];
const IMAGE_TEMPLATE: &str = "{% for part in messages[0].content %}{% if part.type == 'image' %}c<image>d{% else %}{{ part.text }}{% endif %}{% endfor %}";
const SWAPPED_CONFIG: &[u8] =
    br#"{"thinker_config":{"vision_start_token_id":4,"vision_end_token_id":3}}"#;

#[derive(Debug)]
struct MapFixture;
impl ExternalMappingAdmission for MapFixture {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(Self))
    }
}

fn with_source(
    bytes: &[u8],
    run: impl FnOnce(&AdmittedGgufGroup<'_>, KeyedWeightFile, Arc<MapFixture>),
) {
    with_source_files(bytes, None, run);
}

fn with_source_files(
    bytes: &[u8],
    unrelated_config: Option<&[u8]>,
    run: impl FnOnce(&AdmittedGgufGroup<'_>, KeyedWeightFile, Arc<MapFixture>),
) {
    let dir = tempfile::tempdir().unwrap();
    let name = "qwen2vl.gguf";
    std::fs::write(dir.path().join(name), bytes).unwrap();
    if let Some(config) = unrelated_config {
        std::fs::write(dir.path().join("config.json"), config).unwrap();
    }
    let policy = Arc::new(MapFixture);
    let source = OpenedWeightSource::open_confined(dir.path(), name, name)
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    run(&group, KeyedWeightFile::gguf_source(source.clone()), policy);
}

fn opts() -> BuildOptions {
    BuildOptions {
        sequence_source: nxrt_metadata::SequenceInputKind::InputsEmbeds,
        context_limit: None,
        cache_dtype: DataType::Float32,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 2000,
        max_inline_bytes: 64 * 1024,
    }
}

fn count(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn fixture() -> Fixture {
    let mut fixture = Fixture::with_vocab(24, vec![12, 12], 8);
    fixture.rotary_split_half = true;
    fixture
}

fn run_rows(
    session: &mut InferenceSession,
    fixture: &Fixture,
    ids: &[usize],
    positions: &MropePositions,
    past: &[Tensor],
) -> Vec<Tensor> {
    let embeddings: Vec<_> = ids
        .iter()
        .flat_map(|id| {
            let first = id * fixture.hidden;
            fixture.weights["token_embd.weight"][first..first + fixture.hidden]
                .iter()
                .copied()
        })
        .collect();
    let embeddings = Tensor::from_f32(&[1, ids.len(), fixture.hidden], &embeddings).unwrap();
    let coordinates = Tensor::from_i64(&positions.shape(), positions.ids()).unwrap();
    let names: Vec<_> = (0..fixture.head_dims.len())
        .flat_map(|layer| {
            [
                format!("past_key_values.{layer}.key"),
                format!("past_key_values.{layer}.value"),
            ]
        })
        .collect();
    let mut inputs = vec![
        ("inputs_embeds", &embeddings),
        ("position_ids", &coordinates),
    ];
    inputs.extend(names.iter().map(String::as_str).zip(past));
    session.run(&inputs).unwrap()
}

fn coordinates(positions: &MropePositions) -> Vec<[i64; 3]> {
    let rows = positions.shape()[2];
    (0..rows)
        .map(|row| std::array::from_fn(|axis| positions.ids()[axis * rows + row]))
        .collect()
}

fn assert_logits(tensor: &Tensor, expected: &[f32]) {
    let actual = tensor.to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 0.00015 * (1. + b.abs()),
            "logit {index}: Native {a}, scalar {b}"
        );
    }
}

#[test]
fn qwen2vl_mrope_prefill_logits_and_kv_continuation_match_scalar_reference() {
    let fixture = fixture();
    with_source(
        &fixture.qwen2vl_container(Some(&SECTIONS)),
        |group, weights, policy| {
            let built = gguf::build_mrope(group, opts()).unwrap();
            let ordinary = gguf::build(group, opts()).unwrap();
            let position_shape = |model: &gguf::BuiltModel| {
                model
                    .graph_info()
                    .unwrap()
                    .inputs
                    .into_iter()
                    .find(|port| port.name == "position_ids")
                    .unwrap()
                    .dimensions
            };
            assert_eq!(position_shape(&ordinary), [None, None]);
            assert_eq!(position_shape(&built), [Some(3), None, None]);
            let mut session = InferenceSession::builder()
                .model_graph_with_keyed_weights(built.graph, vec![weights])
                .external_weight_mapping_admission(policy)
                .device(DevicePreference::Cpu)
                .option("optimization", "none")
                .build()
                .unwrap();
            let plan = ImageGridPlan::from_resized_dimensions((112, 84), 14, 2).unwrap();
            let prefill = MropeCursor::default()
                .append(
                    &[
                        MropeSpan::Text(count(3)),
                        MropeSpan::StillImage(plan),
                        MropeSpan::Text(count(2)),
                        MropeSpan::ProjectedAudio(count(2)),
                        MropeSpan::Text(count(2)),
                    ],
                    count(64),
                )
                .unwrap();
            let suffix = prefill
                .continuation()
                .append(&[MropeSpan::Text(count(2))], count(64))
                .unwrap();
            let rows = prefill.continuation().kv_rows();
            assert_eq!(
                (rows, prefill.continuation().next_rotary_position()),
                (21, 13)
            );
            assert_eq!(suffix.ids(), [13, 14].repeat(3));
            let ids: Vec<_> = (0..rows + 2)
                .map(|i| (i * 3 + i / 2) % fixture.vocab)
                .collect();
            let empty: Vec<_> = fixture
                .head_dims
                .iter()
                .flat_map(|&width| {
                    (0..2).map(move |_| Tensor::from_f32(&[1, 1, 0, width], &[]).unwrap())
                })
                .collect();
            let first = run_rows(&mut session, &fixture, &ids[..rows], &prefill, &empty);
            assert_eq!(first[0].shape, [1, rows, fixture.vocab]);
            assert_eq!(session.outputs()[1].name, "last_hidden_state");
            let present = &first[2..];
            assert_eq!(present.len(), empty.len());
            assert!(present.iter().all(|t| t.shape[2] == rows));
            let second = run_rows(&mut session, &fixture, &ids[rows..], &suffix, present);
            assert_eq!(second[0].shape, [1, 2, fixture.vocab]);
            assert!(second[2..].iter().all(|t| t.shape[2] == rows + 2));
            let mut axes = coordinates(&prefill);
            axes.extend(coordinates(&suffix));
            let pair_axis = |pair| match pair {
                0 | 1 => 0,
                2 => 1,
                _ => 2,
            };
            let oracle = fixture
                .reference_with_coordinates(&ids, 1., 1, |row, pair| axes[row][pair_axis(pair)]);
            let prefix_logits = rows * fixture.vocab;
            assert_logits(&first[0], &oracle["logits"][..prefix_logits]);
            assert_logits(&second[0], &oracle["logits"][prefix_logits..]);
            for (tensor, metadata) in second[2..].iter().zip(&session.outputs()[2..]) {
                assert_logits(tensor, &oracle[&metadata.name]);
            }

            let collapsed = fixture.reference_with_coordinates(&ids, 1., 1, |row, _| axes[row][0]);
            let wrong_cursor = fixture.reference_with_coordinates(&ids, 1., 1, |row, pair| {
                if row < rows {
                    axes[row][pair_axis(pair)]
                } else {
                    row as i64
                }
            });
            for control in [collapsed, wrong_cursor] {
                assert!(
                    control["logits"][prefix_logits..]
                        .iter()
                        .zip(&oracle["logits"][prefix_logits..])
                        .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
                    "fixture must detect collapsed axes and continuation using KV length instead of the rotary cursor"
                );
            }
        },
    );
}

#[test]
fn qwen2vl_mrope_requires_declared_sections_without_changing_linear_build() {
    let fixture = fixture();
    for (sections, diagnostic) in [
        (None, "declare the three"),
        (Some(&[2, 1][..]), "expected three axis sections"),
        (Some(&[2, 1, 2][..]), "cover the 6 frequency pairs"),
        (Some(&[2, 1, 2, 1][..]), "fourth section must be zero"),
    ] {
        let bytes = fixture.qwen2vl_container(sections);
        with_source(&bytes, |group, _, _| {
            let Err(error) = gguf::build_mrope(group, opts()) else {
                panic!("unexpected admission of {sections:?}");
            };
            let message = error.to_string();
            assert!(
                message.contains("rope.dimension_sections") && message.contains(diagnostic),
                "{message}"
            );
            if sections.is_none() {
                let linear = gguf::build(group, opts()).unwrap();
                let io = linear.graph_info().unwrap();
                assert_eq!(
                    io.inputs
                        .iter()
                        .find(|port| port.name == "position_ids")
                        .unwrap()
                        .dimensions
                        .len(),
                    2
                );
            }
        });
    }
}

#[test]
fn windowed_image_requires_an_unambiguous_decoder_owned_template() {
    use nxrt_engine::multimodal::windowed_image::{WindowedImageOptions, WindowedImageSession};
    use nxrt_ep_cpu::CpuExecutionProvider;

    let fixture = fixture();
    let projector_bytes = oracle::windowed_projector(fixture.hidden);
    let options = WindowedImageOptions {
        build: opts(),
        load_limits: Default::default(),
        max_encoded_bytes: count(8 * 1024),
        max_peak_kv_bytes: count(16 * 1024),
    };
    with_source(&projector_bytes, |projector, _, _| {
        let cpu =
            Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
        for (template, expected) in [
            (None, "require decoder-owned tokenizer.chat_template"),
            (
                Some(IMAGE_TEMPLATE.replace("c<image>d", "")),
                "rendered 0 tokens",
            ),
            (
                Some(IMAGE_TEMPLATE.replace("c<image>d", "ccd")),
                "conflicting image roles",
            ),
            (
                Some(IMAGE_TEMPLATE.replace("c<image>d", "[EOS]<image>d")),
                "collides with a different decoder token role",
            ),
            (
                Some(format!("<image>{IMAGE_TEMPLATE}")),
                "reserved image token ID 7 in the empty text control",
            ),
            (
                Some(
                    "{% for part in messages[0].content %}{% if loop.length == 3 and loop.index == 2 %}c<image>d{% endif %}{{ part.text }}{% endfor %}"
                        .into(),
                ),
                "only for a typed image, not the empty text control",
            ),
        ] {
            let decoder =
                fixture.qwen2vl_container_with_template(Some(&SECTIONS), template.as_deref());
            with_source_files(&decoder, Some(SWAPPED_CONFIG), |decoder, _, _| {
                let Err(error) =
                    WindowedImageSession::new(decoder, projector, options, cpu.clone())
                else {
                    panic!("invalid template must not allow image dispatch");
                };
                assert!(format!("{error:#}").contains(expected), "{error:#}");
            });
        }
    });
}

#[test]
fn windowed_image_requests_keep_physical_and_rotary_continuation_separate() {
    use nxrt_engine::multimodal::windowed_image::{WindowedImageOptions, WindowedImageSession};
    use nxrt_ep_cpu::CpuExecutionProvider;

    let fixture = fixture();
    let decoder_bytes = fixture.qwen2vl_container(Some(&SECTIONS));
    let projector_bytes = oracle::windowed_projector(fixture.hidden);
    let image = include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let prefix = [1, 2, 3, 4, 5];
    let options = WindowedImageOptions {
        build: BuildOptions {
            context_limit: Some(count(14)),
            ..opts()
        },
        load_limits: Default::default(),
        max_encoded_bytes: count(image.len()),
        // Two layers, two KV heads, 12 Float32 values per key or value per row.
        max_peak_kv_bytes: count(24 * 192),
    };
    with_source_files(&decoder_bytes, Some(SWAPPED_CONFIG), |decoder, _, _| {
        with_source(&projector_bytes, |projector, _, _| {
            let cpu = Arc::new(
                CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            );
            let mut tight = WindowedImageSession::new(
                decoder,
                projector,
                WindowedImageOptions {
                    max_peak_kv_bytes: count(10 * 192),
                    ..options
                },
                cpu.clone(),
            )
            .unwrap();
            // The PNG header is intact but the pixels cannot be decoded.
            let truncated = &image[..image.len() / 2];
            let Err(error) = tight.prefill_image(&prefix, 3, truncated) else {
                panic!("the Host KV limit must reject this request before decoding");
            };
            let error = error.to_string();
            assert!(error.contains("requests 2112 bytes"), "{error}");
            assert!(error.contains("1920-byte Host KV limit"), "{error}");
            assert_eq!(tight.cursor(), MropeCursor::default());

            let mut session =
                WindowedImageSession::new(decoder, projector, options, cpu.clone()).unwrap();
            assert!(session.append_text(&[1]).is_err());
            for (ids, insertion) in [
                (&prefix[..], 2),
                (&[1, 2, 4, 3, 5], 3),
                (&[3, 2, 3, 4, 5], 3),
                (&[1, 2, 6, 4, 5], 3),
                (&[7, 2, 3, 4, 5], 3),
            ] {
                let Err(error) = session.prefill_image(ids, insertion, image) else {
                    panic!("wrong, swapped, or repeated image delimiters must not be admitted");
                };
                assert!(error.to_string().contains("exactly one start/end pair"));
            }
            let too_large = vec![0; image.len() + 1];
            let Err(error) = session.prefill_image(&prefix, 3, &too_large) else {
                panic!("oversized encoded bytes must fail before image decode");
            };
            assert!(format!("{error:#}").contains("input budget"), "{error:#}");
            let Err(error) = session.prefill_image(&[1, 2, 3, 4, 5, 1, 1, 1, 1], 3, image) else {
                panic!("fifteen image-expanded rows must not fit a fourteen-row context");
            };
            assert!(
                format!("{error:#}").contains("15 physical decoder rows"),
                "{error:#}"
            );
            assert_eq!(session.cursor(), MropeCursor::default());

            let first = session.prefill_image(&prefix, 3, image).unwrap();
            assert_eq!(first.image_feature_rows, 6);
            assert_eq!(first.logits.shape, [1, 1, fixture.vocab]);
            assert_eq!(
                (first.cursor.kv_rows(), first.cursor.next_rotary_position()),
                (11, 8)
            );
            let Err(error) = session.append_text(&[1, 2, 3, 4]) else {
                panic!("the compressed rotary cursor must not be used to admit KV rows");
            };
            assert!(
                format!("{error:#}").contains("physical context"),
                "{error:#}"
            );
            let Err(error) = session.append_text(&[6, 1, 2]) else {
                panic!("fourteen replacement rows fit the context but overlap eleven live rows");
            };
            let error = error.to_string();
            assert!(error.contains("requests 4800 bytes"), "{error}");
            assert!(error.contains("11 committed and 14 replacement"), "{error}");
            assert!(error.contains("4608-byte Host KV limit"), "{error}");
            for id in [3, 4, 7] {
                let Err(error) = session.append_text(&[6, id]) else {
                    panic!("text-only continuation must reject the reserved image token {id}");
                };
                assert!(
                    error
                        .to_string()
                        .contains(&format!("reserved image token ID {id}")),
                    "{error}"
                );
                assert_eq!(session.cursor(), first.cursor);
            }
            assert!(session.prefill_image(&prefix, 3, image).is_err());
            assert_eq!(session.cursor(), first.cursor);
            let next = session.append_text(&[6, 1]).unwrap();
            assert_eq!(next.image_feature_rows, 0);
            assert_eq!(
                (next.cursor.kv_rows(), next.cursor.next_rotary_position()),
                (13, 10)
            );

            let mut one_shot = WindowedImageSession::new(decoder, projector, options, cpu).unwrap();
            let all = one_shot
                .prefill_image(&[1, 2, 3, 4, 5, 6, 1], 3, image)
                .unwrap();
            assert_eq!(all.cursor, next.cursor);
            assert_logits(&next.logits, &all.logits.to_vec_f32());
        });
    });
}
