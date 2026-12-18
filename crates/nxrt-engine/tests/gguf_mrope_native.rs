//! Standalone Native KV execution of the opt-in GGUF MRoPE decoder. No Engine
//! serving route, projector, or waveform preprocessing is invoked.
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
            let mut facts = self.bare_facts(64);
            for (name, _, value) in &mut facts {
                if name == "general.architecture" {
                    *value = wire::string("qwen2vl");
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
}
use oracle::Fixture;

const SECTIONS: [u32; 4] = [2, 1, 3, 0];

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
    let dir = tempfile::tempdir().unwrap();
    let name = "qwen2vl.gguf";
    std::fs::write(dir.path().join(name), bytes).unwrap();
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
    let mut fixture = Fixture::new(24, vec![12, 12]);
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
