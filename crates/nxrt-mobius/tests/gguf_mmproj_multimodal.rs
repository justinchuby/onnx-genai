//! Native CPU execution tests covering modern GGUF `mmproj` vision, audio,
//! quantized (`pkg.gguf` Q8_0), multi-image batched, and combined dual-modality
//! splicing workflows.
#[path = "support/build_gguf_lora.rs"]
mod wire;
use nxrt_ir::DataType;
use nxrt_loader::{KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_mobius::{
    builder::{Limits, Parameter},
    component::TensorBinding,
    gguf::{
        MmprojFrontend, audio_mmproj,
        clip::{self, BuildOptions},
        mmproj_frontend,
    },
    models::embedding::{EmbeddingAssembler, EmbeddingTask, SequenceAssembly},
};
use nxrt_preprocess::image::MAX_IMAGE_PIXELS;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{path::Path, sync::Arc};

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

fn opts() -> BuildOptions {
    BuildOptions {
        max_layers: 8,
        max_tensors: 512,
        max_nodes: 8192,
        max_inline_bytes: 2 * 1024 * 1024,
    }
}

struct MmprojBuilder {
    facts: Vec<wire::Fact>,
    tensors: Vec<wire::Tensor>,
}

impl MmprojBuilder {
    fn new() -> Self {
        let mut s = Self {
            facts: Vec::new(),
            tensors: Vec::new(),
        };
        s.str("general.architecture", "clip");
        s.str("general.name", "tiny-mmproj");
        s
    }
    fn str(&mut self, k: &str, v: &str) {
        self.facts.push((k.into(), 8, wire::string(v)));
    }
    fn bool(&mut self, k: &str, v: bool) {
        self.facts.push((k.into(), 7, vec![u8::from(v)]));
    }
    fn u32(&mut self, k: &str, v: u32) {
        self.facts.push((k.into(), 4, v.to_le_bytes().to_vec()));
    }
    fn f32(&mut self, k: &str, v: f32) {
        self.facts.push((k.into(), 6, v.to_le_bytes().to_vec()));
    }
    fn f32_arr(&mut self, k: &str, vals: &[f32]) {
        let mut raw = Vec::with_capacity(12 + vals.len() * 4);
        raw.extend(6u32.to_le_bytes());
        raw.extend((vals.len() as u64).to_le_bytes());
        for v in vals {
            raw.extend(v.to_le_bytes());
        }
        self.facts.push((k.into(), 9, raw));
    }
    fn add_f32(&mut self, name: &str, logical_shape: &[usize], seed: u32, scale: f32) {
        let count: usize = logical_shape.iter().product();
        let mut bytes = Vec::with_capacity(count * 4);
        let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(17);
        for _ in 0..count {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let dims: Vec<u64> = logical_shape.iter().map(|&d| d as u64).collect();
        self.tensors.push((name.into(), 0, dims, bytes));
    }
    fn add_ones(&mut self, name: &str, shape: &[usize]) {
        let count: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(count * 4);
        for _ in 0..count {
            bytes.extend_from_slice(&1.0f32.to_le_bytes());
        }
        let dims: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        self.tensors.push((name.into(), 0, dims, bytes));
    }
    fn add_zeros(&mut self, name: &str, shape: &[usize]) {
        let count: usize = shape.iter().product();
        let bytes = vec![0u8; count * 4];
        let dims: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        self.tensors.push((name.into(), 0, dims, bytes));
    }
    fn add_values(&mut self, name: &str, shape: &[usize], values: impl Iterator<Item = f32>) {
        let bytes: Vec<_> = values.flat_map(f32::to_le_bytes).collect();
        assert_eq!(bytes.len() / 4, shape.iter().product::<usize>(), "{name}");
        let dims = shape.iter().map(|&d| d as u64).collect();
        self.tensors.push((name.into(), 0, dims, bytes));
    }
    /// Add a Q8_0 quantized 2D weight `[rows, cols]` (requires `cols % 32 == 0`).
    fn add_q8_0(&mut self, name: &str, rows: usize, cols: usize, seed: u32) {
        assert_eq!(cols % 32, 0);
        let blocks = rows * (cols / 32);
        let mut bytes = Vec::with_capacity(blocks * 34);
        let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(31);
        for _ in 0..blocks {
            // IEEE-754 f16 bits for 0.01f32 (~0x211F)
            let d_bits: u16 = 0x211F;
            bytes.extend_from_slice(&d_bits.to_le_bytes());
            for _ in 0..32 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let q = (((state >> 24) as i8) % 16) as u8;
                bytes.push(q);
            }
        }
        self.tensors
            .push((name.into(), 8, vec![rows as u64, cols as u64], bytes));
    }
    fn build_source(&self, dir: &Path, name: &str) -> (Arc<Mapping>, OpenedWeightSource) {
        let bytes = wire::container(&self.facts, &self.tensors);
        std::fs::write(dir.join(name), &bytes).unwrap();
        let policy = Arc::new(Mapping);
        let source = OpenedWeightSource::open_confined(dir, name, name).unwrap();
        (policy, source)
    }
}

fn run_vision_case(
    name: &str,
    b: &MmprojBuilder,
    img_size: usize,
    expected_rows: usize,
    proj_dim: usize,
) -> Vec<f32> {
    let dir = tempfile::tempdir().unwrap();
    let (policy, opened) = b.build_source(dir.path(), &format!("{name}.gguf"));
    let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let idx = source.gguf_index().unwrap();
    assert_eq!(
        mmproj_frontend(&idx).unwrap(),
        MmprojFrontend::Vision,
        "{name}"
    );
    let built = clip::build(&idx, opts()).unwrap_or_else(|e| panic!("build {name} failed: {e}"));
    assert_eq!(built.model.patch_rows, expected_rows, "{name} output rows");
    assert_eq!(
        built.model.projected_width, proj_dim,
        "{name} projected width"
    );

    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.model.artifact.graph,
            vec![KeyedWeightFile::gguf_source(source)],
        )
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap_or_else(|e| panic!("session build {name} failed: {e}"));

    let n = 3 * img_size * img_size;
    let pix1: Vec<f32> = (0..n).map(|i| ((i % 13) as f32) * 0.05 - 0.3).collect();
    let pix2: Vec<f32> = (0..n).map(|i| ((i % 11) as f32) * 0.09 - 0.4).collect();
    let t1 = Tensor::from_f32(&[1, 3, img_size, img_size], &pix1).unwrap();
    let t2 = Tensor::from_f32(&[1, 3, img_size, img_size], &pix2).unwrap();
    let out1 = session
        .run(&[("pixel_values", &t1)])
        .unwrap_or_else(|e| panic!("run {name} failed: {e}"));
    let out2 = session.run(&[("pixel_values", &t2)]).unwrap();
    assert_eq!(out1[0].shape, vec![expected_rows, proj_dim], "{name} shape");
    let v1 = out1[0].to_vec_f32();
    let v2 = out2[0].to_vec_f32();
    if name == "pixtral" {
        assert_eq!(&v1[2 * proj_dim..3 * proj_dim], &vec![1.0; proj_dim]);
        assert_eq!(&v2[2 * proj_dim..3 * proj_dim], &vec![1.0; proj_dim]);
    }
    assert!(v1.iter().all(|v| v.is_finite()), "{name} non-finite");
    let diff = v1
        .iter()
        .zip(&v2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff > 1e-5, "{name} output insensitive to input pixels");
    v1
}

fn check_windowed_vision(b: &MmprojBuilder, patch: usize, projection: usize) {
    use nxrt_mobius::builder::{GraphBuilder, Module};
    use nxrt_mobius::models::clip::VisionTask;
    use nxrt_preprocess::image::{
        ImageGridPlan, Interpolation, Normalization, PlannedEncodedImage,
    };
    use std::num::NonZeroUsize;

    let mut two_layers = MmprojBuilder {
        facts: b.facts.clone(),
        tensors: b.tensors.clone(),
    };
    two_layers
        .facts
        .retain(|(key, _, _)| key != "clip.vision.block_count");
    two_layers.u32("clip.vision.block_count", 2);
    two_layers
        .tensors
        .extend(b.tensors.iter().filter_map(|(name, dtype, shape, data)| {
            name.strip_prefix("v.blk.0.").map(|suffix| {
                (
                    format!("v.blk.1.{suffix}"),
                    *dtype,
                    shape.clone(),
                    data.clone(),
                )
            })
        }));
    let dir = tempfile::tempdir().unwrap();
    let (policy, opened) = two_layers.build_source(dir.path(), "windowed.gguf");
    let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let index = source.gguf_index().unwrap();
    let clip = clip::resolve(&index, opts()).unwrap();

    two_layers.u32("clip.vision.n_wa_pattern", 2);
    two_layers.u32("clip.vision.window_size", 8);
    two_layers.u32("clip.vision.image_min_pixels", 32);
    let (_, declared) = two_layers.build_source(dir.path(), "declared-window.gguf");
    let declared = declared.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let declared_index = declared.gguf_index().unwrap();
    let Err(error) = clip::resolve(&declared_index, opts()) else {
        panic!("source admission must still refuse windows without a resolved request grid");
    };
    assert!(error.to_string().contains("clip.vision.n_wa_pattern"));
    let task = clip::resolve_windowed(&declared_index, opts(), MAX_IMAGE_PIXELS).unwrap();
    let Err(error) = task.build_for_pixels((588, 588)) else {
        panic!("the exported graph must not admit over-budget actual geometry");
    };
    let error = error.to_string();
    assert!(
        error.contains("588x588") && error.contains("byte limit"),
        "{error}"
    );
    let Err(error) = task.build_for_pixels((8, 10)) else {
        panic!("unaligned height must not be dropped by patch convolution");
    };
    assert!(error.to_string().contains("8x10"), "{error}");
    let Err(error) = task.build_for_pixels((4, 4)) else {
        panic!("valid alignment does not override the source's minimum area");
    };
    assert!(
        error
            .to_string()
            .contains("outside the declared pixel area"),
        "{error}"
    );
    for (min, max, expected) in [
        (80, 64, "80..=64"),
        (17, 31, "17..=31"),
        (32, 33_857, "33856-pixel maximum"),
        (32_000, 33_000, "byte limit"),
    ] {
        let mut malformed = MmprojBuilder {
            facts: two_layers.facts.clone(),
            tensors: two_layers.tensors.clone(),
        };
        malformed
            .facts
            .retain(|(key, ..)| key != "clip.vision.image_min_pixels");
        malformed.u32("clip.vision.image_min_pixels", min);
        malformed.u32("clip.vision.image_max_pixels", max);
        let (policy, opened) =
            malformed.build_source(dir.path(), &format!("pixels-{min}-{max}.gguf"));
        let source = opened.admit_and_map(policy, || Ok(())).unwrap();
        let index = source.gguf_index().unwrap();
        let Err(error) = clip::resolve_windowed(&index, opts(), MAX_IMAGE_PIXELS) else {
            panic!("infeasible pixel interval {min}..={max} accepted");
        };
        let message = error.to_string();
        assert!(
            message.contains("clip.vision.image_min_pixels") && message.contains(expected),
            "{message}"
        );
    }

    let mut large_patch = MmprojBuilder {
        facts: two_layers.facts.clone(),
        tensors: two_layers.tensors.clone(),
    };
    large_patch.facts.retain(|(key, ..)| {
        !matches!(
            key.as_str(),
            "clip.vision.patch_size"
                | "clip.vision.image_size"
                | "clip.vision.window_size"
                | "clip.vision.image_min_pixels"
        )
    });
    large_patch.u32("clip.vision.patch_size", 64);
    large_patch.u32("clip.vision.image_size", 128);
    large_patch.u32("clip.vision.window_size", 128);
    large_patch
        .tensors
        .retain(|(key, ..)| !key.starts_with("v.patch_embd.weight"));
    for key in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        large_patch.add_zeros(key, &[8, 3, 64, 64]);
    }
    let (large_policy, opened) = large_patch.build_source(dir.path(), "large-patches.gguf");
    let large_source = opened.admit_and_map(large_policy, || Ok(())).unwrap();
    let large_index = large_source.gguf_index().unwrap();
    let coarse = clip::resolve_windowed(&large_index, opts(), MAX_IMAGE_PIXELS).unwrap();
    let (min, max) = coarse.pixel_area();
    assert_eq!((min, max), (8 * 128 * 128, MAX_IMAGE_PIXELS));
    let planned = PlannedEncodedImage::for_pixel_area_resize(
        include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png"),
        NonZeroUsize::new(20 * 1024 * 1024).unwrap(),
        coarse.patch_size(),
        coarse.spatial_merge(),
        min,
        max,
    )
    .unwrap();
    let (width, height) = planned.grid().pixel_dimensions();
    let built = coarse
        .build_for_pixels((width as usize, height as usize))
        .unwrap();
    assert_eq!(built.patch_rows, planned.grid().merged_feature_count());
    let Err(error) = clip::resolve_windowed(&large_index, opts(), min - 1) else {
        panic!("planner ceiling below the minimum cannot advertise an aligned interval");
    };
    assert!(
        error.to_string().contains("131071-pixel planner ceiling"),
        "{error}"
    );

    let encoded_cases: [(&[u8], (usize, usize)); 2] = [
        (
            include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png"),
            (12, 8),
        ),
        (
            include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/narrow.png"),
            (4, 20),
        ),
    ];
    for (bytes, (width, height)) in encoded_cases {
        let image = PlannedEncodedImage::for_pixel_area_resize(
            bytes,
            NonZeroUsize::new(20 * 1024 * 1024).unwrap(),
            task.patch_size(),
            task.spatial_merge(),
            task.pixel_area().0,
            task.pixel_area().1,
        )
        .unwrap();
        let grid = image.grid();
        assert_eq!(grid.pixel_dimensions(), (width as u32, height as u32));
        let built = task.build_for_pixels((width, height)).unwrap();
        let rows = built.patch_rows;
        assert_eq!(rows, grid.merged_feature_count());
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.artifact.graph,
                vec![KeyedWeightFile::gguf_source(declared.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        if (width, height) == (12, 8) {
            for (bad_width, bad_height) in [(8, 12), (13, 8), (588, 588)] {
                let tensor = Tensor::from_f32(
                    &[1, 3, bad_height, bad_width],
                    &vec![0.0; 3 * bad_width * bad_height],
                )
                .unwrap();
                let Err(error) = session.run(&[("pixel_values", &tensor)]) else {
                    panic!("fixed public graph ran with {bad_width}x{bad_height} pixels");
                };
                assert!(
                    matches!(
                        &error,
                        nxrt_session::SessionError::ShapeMismatch { name, expected, got }
                            if name == "pixel_values"
                                && expected.as_slice() == [1, 3, 8, 12]
                                && got.as_slice() == [1, 3, bad_height, bad_width]
                    ),
                    "{error}"
                );
            }
        }
        let (shape, pixels) = image
            .into_nchw(
                Interpolation::PillowBicubic,
                &Normalization::MeanStd {
                    mean: task.mean,
                    std: task.std,
                },
            )
            .unwrap();
        let input = Tensor::from_f32(&shape, &pixels).unwrap();
        let output = session.run(&[("pixel_values", &input)]).unwrap();
        assert_eq!(output[0].shape, [rows, projection]);
        assert!(output[0].to_vec_f32().iter().all(|v| v.is_finite()));
    }

    assert!(
        clip.module
            .clone()
            .with_windowed_geometry((12, 8), 6, NonZeroUsize::new(2).unwrap())
            .is_err(),
        "window edges cannot split a spatial merge group"
    );
    let Err(error) =
        clip.module
            .clone()
            .with_windowed_geometry((256, 512), 8, NonZeroUsize::new(2).unwrap())
    else {
        panic!("this shape requires gigabytes of dense attention intermediates");
    };
    let error = error.to_string();
    assert!(
        error.contains("256x512") && error.contains("byte limit"),
        "{error}"
    );

    let specialized = clip
        .module
        .clone()
        .with_windowed_geometry((12, 8), 8, NonZeroUsize::new(2).unwrap())
        .unwrap();
    for (batch, height, width) in [(1usize, 12usize, 8usize), (2, 8, 12)] {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: opts().max_nodes,
            max_inline_bytes: opts().max_inline_bytes,
        });
        let input = graph
            .input(
                "pixels",
                DataType::Float32,
                vec![batch.into(), 3.into(), height.into(), width.into()],
            )
            .unwrap();
        let Err(error) = specialized.forward(&mut graph.ops(), input) else {
            panic!("direct graph composition accepted an incompatible NCHW shape");
        };
        assert!(error.to_string().contains("[1, 3, 8, 12]"), "{error}");
    }

    let window_edge = 8;
    for (width, height) in [(12, 8), (8, 12), (16, 12)] {
        let grid = ImageGridPlan::from_resized_dimensions((width, height), patch, 2).unwrap();
        let width = width as usize;
        let height = height as usize;
        let pixels = (0..3 * width * height)
            .map(|n| ((n % 23) as f32 - 11.0) * 0.05)
            .collect::<Vec<_>>();
        let mut changed = pixels.clone();
        for plane in changed.chunks_exact_mut(width * height) {
            plane[width * height - 1] += 4.0;
        }
        let mut within_window = pixels.clone();
        for plane in within_window.chunks_exact_mut(width * height) {
            let edge = window_edge - 1;
            plane[edge * width + edge] += 4.0;
        }
        let a = Tensor::from_f32(&[1, 3, height, width], &pixels).unwrap();
        let b = Tensor::from_f32(&[1, 3, height, width], &changed).unwrap();
        let within_window = Tensor::from_f32(&[1, 3, height, width], &within_window).unwrap();
        for full_every in [1, 2, 3] {
            let windowed = clip
                .module
                .clone()
                .with_windowed_geometry(
                    (width, height),
                    window_edge,
                    NonZeroUsize::new(full_every).unwrap(),
                )
                .unwrap();
            let artifact = VisionTask::default()
                .build(
                    &windowed,
                    Limits {
                        max_nodes: opts().max_nodes,
                        max_inline_bytes: opts().max_inline_bytes,
                    },
                )
                .unwrap();
            assert_eq!(artifact.pixel_dimensions, (width, height));
            assert_eq!(artifact.patch_rows, grid.merged_feature_count());
            let mut session = InferenceSession::builder()
                .model_graph_with_keyed_weights(
                    artifact.artifact.graph,
                    vec![KeyedWeightFile::gguf_source(source.clone())],
                )
                .external_weight_mapping_admission(policy.clone())
                .device(DevicePreference::Cpu)
                .build()
                .unwrap();
            let a = session.run(&[("pixel_values", &a)]).unwrap();
            let b = session.run(&[("pixel_values", &b)]).unwrap();
            assert_eq!(a[0].shape, [grid.merged_feature_count(), projection]);
            let a = a[0].to_vec_f32();
            let b = b[0].to_vec_f32();
            assert!(a.iter().chain(&b).all(|value| value.is_finite()));
            let first_difference = a[..projection]
                .iter()
                .zip(&b[..projection])
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max);
            assert_ne!(
                &a[a.len() - projection..],
                &b[b.len() - projection..],
                "the affected patch must change its own projected row"
            );
            if full_every < 3 {
                assert!(
                    first_difference > 1e-6,
                    "the scheduled global layer must see the distant window: period {full_every}"
                );
            } else {
                assert!(
                    first_difference < 1e-7,
                    "local attention saw a different window"
                );
                let within_window = session.run(&[("pixel_values", &within_window)]).unwrap();
                let within_window = within_window[0].to_vec_f32();
                assert!(
                    a[..projection]
                        .iter()
                        .zip(&within_window[..projection])
                        .any(|(x, y)| (x - y).abs() > 1e-6),
                    "the first group must see a later group in its own noncausal window"
                );
            }
        }
    }
}

#[test]
fn windowed_vision_matches_an_asymmetric_scalar_oracle() {
    const H: usize = 8;
    const WIDTH: usize = 6;
    const HEIGHT: usize = 4;
    const N: usize = WIDTH * HEIGHT;
    const EPS: f32 = 1e-5;
    const MERGED: usize = 4 * H;
    let scale = |layer: usize, projection: usize, lane: usize| {
        0.51 + 0.09 * ((layer * 5 + projection * 3 + lane * 2) % 11) as f32
    };
    let patch = |lane: usize, channel: usize| (((lane * 7 + channel * 3) % 13) as f32 - 6.0) * 0.12;
    let pixels = (0..3 * N)
        .map(|index| (0.62 * index as f32).sin())
        .collect::<Vec<_>>();
    let mut source = MmprojBuilder::new();
    source.bool("clip.has_vision_encoder", true);
    source.str("clip.vision.projector_type", "qwen2.5vl_merger");
    for (key, value) in [
        ("image_size", 4),
        ("patch_size", 1),
        ("embedding_length", H),
        ("feed_forward_length", H),
        ("projection_dim", MERGED),
        ("attention.head_count", 1),
        ("block_count", 2),
        ("spatial_merge_size", 2),
    ] {
        source.u32(&format!("clip.vision.{key}"), value as u32);
    }
    source.f32("clip.vision.rope.freq_base", 4.0);
    source.f32("clip.vision.attention.layer_norm_epsilon", EPS);
    source.add_values(
        "v.patch_embd.weight",
        &[H, 3, 1, 1],
        (0..H * 3).map(|i| patch(i / 3, i % 3)),
    );
    for layer in 0..2 {
        let name = format!("v.blk.{layer}");
        source.add_ones(&format!("{name}.ln1.weight"), &[H]);
        source.add_ones(&format!("{name}.ln2.weight"), &[H]);
        for (projection, suffix) in ["attn_q", "attn_k", "attn_v", "attn_out"]
            .into_iter()
            .enumerate()
        {
            source.add_values(
                &format!("{name}.{suffix}.weight"),
                &[H, H],
                (0..H * H).map(|i| {
                    if i / H == i % H {
                        scale(layer, projection, i % H)
                    } else {
                        0.0
                    }
                }),
            );
        }
        source.add_zeros(&format!("{name}.ffn_up.weight"), &[H, H]);
        source.add_zeros(&format!("{name}.ffn_down.weight"), &[H, H]);
    }
    for name in ["mm.0.weight", "mm.2.weight"] {
        source.add_values(
            name,
            &[MERGED, MERGED],
            (0..MERGED * MERGED).map(|i| if i / MERGED == i % MERGED { 1.0 } else { 0.0 }),
        );
    }
    // At this offset the first projector activation is effectively identity.
    source.add_values("mm.0.bias", &[MERGED], std::iter::repeat_n(12.0, MERGED));

    let scalar_reference = |local_layer: usize, second_frequency: f32| {
        let mut hidden: [[f32; H]; N] = std::array::from_fn(|p| {
            std::array::from_fn(|i| (0..3).map(|c| patch(i, c) * pixels[c * N + p]).sum())
        });
        for layer in 0..2 {
            let rms =
                hidden.map(|row| (row.iter().map(|x| x * x).sum::<f32>() / H as f32 + EPS).sqrt());
            let rotary = |projection| {
                std::array::from_fn::<_, N, _>(|p| {
                    let mut row = std::array::from_fn::<_, H, _>(|i| {
                        hidden[p][i] / rms[p] * scale(layer, projection, i)
                    });
                    for pair in 0..H / 2 {
                        let coord = if pair < H / 4 { p / WIDTH } else { p % WIDTH };
                        let freq = if pair.is_multiple_of(2) {
                            1.0
                        } else {
                            second_frequency
                        };
                        let (sin, cos) = (coord as f32 * freq).sin_cos();
                        let other = pair + H / 2;
                        (row[pair], row[other]) = (
                            row[pair] * cos - row[other] * sin,
                            row[other] * cos + row[pair] * sin,
                        );
                    }
                    row
                })
            };
            let q = rotary(0);
            let k = rotary(1);
            let window = |p| (p % WIDTH / 4, p / WIDTH / 4);
            hidden = std::array::from_fn(|p| {
                let weights: [f32; N] = std::array::from_fn(|j| {
                    if layer == local_layer && window(p) != window(j) {
                        0.0
                    } else {
                        (q[p].iter().zip(k[j]).map(|(x, y)| x * y).sum::<f32>() / (H as f32).sqrt())
                            .exp()
                    }
                });
                let total: f32 = weights.iter().sum();
                std::array::from_fn(|i| {
                    hidden[p][i]
                        + scale(layer, 3, i)
                            * weights
                                .iter()
                                .enumerate()
                                .map(|(j, w)| {
                                    w / total * hidden[j][i] / rms[j] * scale(layer, 2, i)
                                })
                                .sum::<f32>()
                })
            });
        }
        let mut result = Vec::new();
        for group_y in (0..HEIGHT).step_by(2) {
            for group_x in (0..WIDTH).step_by(2) {
                for dy in 0..2 {
                    for dx in 0..2 {
                        result.extend(
                            hidden[(group_y + dy) * WIDTH + group_x + dx].map(|x| x + 12.0),
                        );
                    }
                }
            }
        }
        result
    };
    let expected = scalar_reference(0, 0.5);
    for wrong in [scalar_reference(1, 0.5), scalar_reference(0, 1.0)] {
        assert!(
            expected
                .iter()
                .zip(wrong)
                .any(|(a, b)| (a - b).abs() > 1e-3)
        );
    }
    let dir = tempfile::tempdir().unwrap();
    source.u32("clip.vision.n_wa_pattern", 2);
    source.u32("clip.vision.window_size", 4);
    source.u32("clip.vision.image_min_pixels", 4);
    let (policy, opened) = source.build_source(dir.path(), "window-oracle.gguf");
    let mapped = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let index = mapped.gguf_index().unwrap();
    let built = clip::resolve_windowed(&index, opts(), MAX_IMAGE_PIXELS)
        .unwrap()
        .build_for_pixels((WIDTH, HEIGHT))
        .unwrap();
    assert_eq!(built.patch_rows, N / 4);
    let image = Tensor::from_f32(&[1, 3, HEIGHT, WIDTH], &pixels).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.artifact.graph,
            vec![KeyedWeightFile::gguf_source(mapped)],
        )
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let output = session.run(&[("pixel_values", &image)]).unwrap();
    assert_eq!(output[0].shape, [N / 4, MERGED]);
    for (i, (actual, expected)) in output[0].to_vec_f32().into_iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 5e-5,
            "element {i}: got {actual}, expected {expected}"
        );
    }
}

#[test]
#[ignore = "requires the original Qwen2.5-Omni F16 projector header in QWEN_OMNI_MMPROJ"]
fn original_omni_header_builds_fixed_windowed_vision_rectangles() {
    use std::io::Read;

    // ggml-org/Qwen2.5-Omni-3B-GGUF revision 75f1b73b657a50f5092502799457ccb4a4a1f9df.
    let path = std::env::var_os("QWEN_OMNI_MMPROJ").expect("set the original projector path");
    let mut header = Vec::new();
    std::fs::File::open(path)
        .unwrap()
        .take(256 * 1024)
        .read_to_end(&mut header)
        .unwrap();
    let index = nxrt_loader::gguf_index(&header, 2_623_983_328).unwrap();
    let source =
        clip::resolve_windowed(&index, original_omni_vision_options(), MAX_IMAGE_PIXELS).unwrap();
    assert_eq!(source.pixel_area(), (8 * 784, 46 * 46 * 784));
    for (width, height) in [(112, 112), (112, 168), (168, 112), (140, 196)] {
        let built = source.build_for_pixels((width, height)).unwrap();
        assert_eq!(built.projected_width, 2048);
        assert_eq!(built.pixel_dimensions, (width, height));
        assert_eq!(built.patch_rows, width * height / 784);
    }
    let Err(error) = source.build_for_pixels((588, 588)) else {
        panic!("this original-head geometry exceeds native dense attention admission");
    };
    let error = error.to_string();
    assert!(
        error.contains("588x588") && error.contains("byte limit"),
        "{error}"
    );
}

fn original_omni_vision_options() -> BuildOptions {
    BuildOptions {
        max_layers: 128,
        max_tensors: 8192,
        max_nodes: 24_000,
        max_inline_bytes: 64 * 1024 * 1024,
    }
}

#[test]
#[ignore = "requires the original full Qwen2.5-Omni F16 projector in QWEN_OMNI_MMPROJ"]
fn original_omni_weights_project_encoded_rectangles_on_native_cpu() {
    use nxrt_preprocess::image::{Interpolation, Normalization, PlannedEncodedImage};
    use std::num::NonZeroUsize;

    let path = std::env::var_os("QWEN_OMNI_MMPROJ").expect("set the original projector path");
    let path = Path::new(&path);
    let policy = Arc::new(Mapping);
    let mapped = OpenedWeightSource::open_confined(
        path.parent().unwrap(),
        path.file_name().unwrap(),
        "original-omni-vision.gguf",
    )
    .unwrap()
    .admit_and_map(policy.clone(), || Ok(()))
    .unwrap();
    let index = mapped.gguf_index().unwrap();
    let source =
        clip::resolve_windowed(&index, original_omni_vision_options(), MAX_IMAGE_PIXELS).unwrap();
    let inputs: [(&[u8], (u32, u32)); 3] = [
        (
            include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png"),
            (112, 84),
        ),
        (
            include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png"),
            (56, 140),
        ),
        (
            include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png"),
            (140, 56),
        ),
    ];
    let mut outputs = Vec::new();
    for (bytes, expected) in inputs {
        let planned = PlannedEncodedImage::for_pixel_area_resize(
            bytes,
            NonZeroUsize::new(20 * 1024 * 1024).unwrap(),
            source.patch_size(),
            source.spatial_merge(),
            source.pixel_area().0,
            source.pixel_area().1,
        )
        .unwrap();
        let grid = planned.grid();
        assert_eq!(grid.pixel_dimensions(), expected);
        let built = source
            .build_for_pixels((expected.0 as usize, expected.1 as usize))
            .unwrap();
        let rows = built.patch_rows;
        assert_eq!(rows, grid.merged_feature_count());
        let (shape, pixels) = planned
            .into_nchw(
                Interpolation::PillowBicubic,
                &Normalization::MeanStd {
                    mean: source.mean,
                    std: source.std,
                },
            )
            .unwrap();
        let tensor = Tensor::from_f32(&shape, &pixels).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.artifact.graph,
                vec![KeyedWeightFile::gguf_source(mapped.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let output = session.run(&[("pixel_values", &tensor)]).unwrap();
        assert_eq!(output[0].shape, [rows, 2048]);
        let values = output[0].to_vec_f32();
        assert!(values.iter().all(|v| v.is_finite()));
        outputs.push(values);
        eprintln!(
            "windowed vision {}x{} projected {rows} rows",
            expected.0, expected.1
        );
    }
    assert!(
        outputs[1]
            .iter()
            .zip(&outputs[2])
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );
}

#[test]
fn vision_mmproj_families_execute_on_native_cpu() {
    let (h, ff, proj, img, patch) = (8usize, 16usize, 12usize, 8usize, 2usize);
    let grid = img / patch; // 4x4 = 16 patches

    // 1. Gemma 3 (SigLIP + AvgPool2d kernel=2 + RMSNorm + transposed input_projection) -> 4 tokens
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "gemma3");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.f32_arr("clip.vision.image_mean", &[0.5, 0.5, 0.5]);
        b.f32_arr("clip.vision.image_std", &[0.5, 0.5, 0.5]);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 1, 0.08);
        b.add_f32("v.position_embd.weight", &[grid * grid, h], 2, 0.02);
        b.add_ones("v.post_ln.weight", &[h]);
        b.add_zeros("v.post_ln.bias", &[h]);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_zeros("v.blk.0.ln1.bias", &[h]);
        b.add_f32("v.blk.0.attn_q.weight", &[h, h], 3, 0.05);
        b.add_f32("v.blk.0.attn_k.weight", &[h, h], 4, 0.05);
        b.add_f32("v.blk.0.attn_v.weight", &[h, h], 5, 0.05);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 6, 0.05);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_zeros("v.blk.0.ln2.bias", &[h]);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 7, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 8, 0.05);
        b.add_ones("mm.soft_emb_norm.weight", &[h]);
        b.add_f32("mm.input_projection.weight", &[h, proj], 9, 0.06); // transposed [h, proj]
        b.add_f32("mm.input_projection.bias", &[proj], 10, 0.05); // bias matches resolved output width!
        run_vision_case("gemma3", &b, img, 4, proj);
    }

    // 2. Gemma 4V (input 2*x-1, separable 2D pos embd, 2D NeoX RoPE, RMSNorm, gated GeGLU, kq_scale=1.0, AvgPool2d)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "gemma4v");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 11, 0.08);
        b.add_f32("v.position_embd.weight", &[2, grid, h], 12, 0.02);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_f32("v.blk.0.attn_q.weight", &[h, h], 13, 0.05);
        b.add_f32("v.blk.0.attn_k.weight", &[h, h], 14, 0.05);
        b.add_f32("v.blk.0.attn_v.weight", &[h, h], 15, 0.05);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 16, 0.05);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_f32("v.blk.0.ffn_gate.weight", &[ff, h], 17, 0.05);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 18, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 19, 0.05);
        b.add_ones("mm.soft_emb_norm.weight", &[h]);
        b.add_f32("mm.input_projection.weight", &[proj, h], 20, 0.06);
        run_vision_case("gemma4v", &b, img, 4, proj);
    }

    // 3. Qwen2.5-VL (temporal patch merge weight.1 + fused attn_qkv + RMSNorm + SwiGLU + 2D RoPE + 2x2 SpatialMerge MLP)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "qwen2.5vl_merger");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 21, 0.06);
        b.add_f32("v.patch_embd.weight.1", &[h, 3, patch, patch], 22, 0.06);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_f32("v.blk.0.attn_qkv.weight", &[3 * h, h], 23, 0.05);
        b.add_zeros("v.blk.0.attn_qkv.bias", &[3 * h]);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 24, 0.05);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_f32("v.blk.0.ffn_gate.weight", &[ff, h], 25, 0.05);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 26, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 27, 0.05);
        b.add_ones("mm.input_norm.weight", &[h]); // norm before merge
        b.add_f32("mm.0.weight", &[h * 4, h * 4], 28, 0.05);
        b.add_zeros("mm.0.bias", &[h * 4]);
        b.add_f32("mm.2.weight", &[proj, h * 4], 29, 0.05);
        b.add_zeros("mm.2.bias", &[proj]);
        let explicit = run_vision_case("qwen25vl", &b, img, 4, proj);
        check_windowed_vision(&b, patch, proj);
        b.facts
            .retain(|(key, _, _)| key != "clip.vision.projector_type");
        b.str("clip.projector_type", "qwen2.5o");
        let legacy = run_vision_case("legacy-omni-vision", &b, img, 4, proj);
        assert_eq!(
            legacy, explicit,
            "legacy vision must execute the 2-D rotary RMSNorm projector"
        );

        b.u32("clip.vision.n_wa_pattern", 8);
        let dir = tempfile::tempdir().unwrap();
        let (policy, opened) = b.build_source(dir.path(), "legacy-windowed.gguf");
        let source = opened.admit_and_map(policy, || Ok(())).unwrap();
        let idx = source.gguf_index().unwrap();
        let Err(error) = clip::resolve(&idx, opts()) else {
            panic!("resolving the legacy projector must not admit an unbound windowed grid");
        };
        assert!(error.to_string().contains("clip.vision.n_wa_pattern"));
    }

    // 4. Pixtral / Mistral Small 3.1 (pure 2D RoPE + RMSNorm + SwiGLU + PatchMergerMlp)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "pixtral");
        b.str("clip.vision.image_resize_algo", "bicubic_opencv");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-5);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 31, 0.08);
        b.add_ones("v.pre_ln.weight", &[h]);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_f32("v.blk.0.attn_q.weight", &[h, h], 32, 0.05);
        b.add_f32("v.blk.0.attn_k.weight", &[h, h], 33, 0.05);
        b.add_f32("v.blk.0.attn_v.weight", &[h, h], 34, 0.05);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 35, 0.05);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_f32("v.blk.0.ffn_gate.weight", &[ff, h], 36, 0.05);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 37, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 38, 0.05);
        b.add_ones("mm.input_norm.weight", &[h]);
        b.add_f32("mm.patch_merger.weight", &[h, h * 4], 39, 0.05);
        b.add_f32("mm.1.weight", &[proj, h], 40, 0.05);
        b.add_zeros("mm.1.bias", &[proj]);
        b.add_f32("mm.2.weight", &[proj, proj], 41, 0.05);
        b.add_zeros("mm.2.bias", &[proj]);
        b.add_ones("v.token_embd.img_break", &[proj]);
        run_vision_case("pixtral", &b, img, 5, proj);

        let dir = tempfile::tempdir().unwrap();
        let (policy, opened) = b.build_source(dir.path(), "pixtral-rectangle.gguf");
        let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
        let index = source.gguf_index().unwrap();
        let vision = clip::build(&index, opts()).unwrap();
        assert!(vision.unpadded.is_some());
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                vision.model.artifact.graph,
                vec![KeyedWeightFile::gguf_source(source)],
            )
            .external_weight_mapping_admission(policy)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        for (width, height, rows, separator) in
            [(img, img / 2, 2, None), (img / 2, img, 3, Some(1))]
        {
            let pixels: Vec<_> = (0..3 * width * height)
                .map(|i| (i % 17) as f32 * 0.1)
                .collect();
            let input = Tensor::from_f32(&[1, 3, height, width], &pixels).unwrap();
            let out = session.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(out[0].shape, [rows, proj]);
            for (row, values) in out[0].to_vec_f32().chunks_exact(proj).enumerate() {
                assert!(values.iter().all(|v| v.is_finite()));
                assert_eq!(values.iter().all(|&v| v == 1.0), separator == Some(row));
            }
        }
    }

    // 5. InternVL (CLS prefix + LayerScale ls1/ls2 + 2x2 pixel-shuffle + mm.0 LN + mm.1/mm.3 MLP)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "internvl");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 42, 0.08);
        b.add_f32("v.class_embd", &[h], 43, 0.03);
        b.add_f32("v.position_embd.weight", &[grid * grid + 1, h], 44, 0.02);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_zeros("v.blk.0.ln1.bias", &[h]);
        b.add_f32("v.blk.0.attn_qkv.weight", &[3 * h, h], 45, 0.05);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 46, 0.05);
        b.add_ones("v.blk.0.ls1", &[h]);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_zeros("v.blk.0.ln2.bias", &[h]);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 47, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 48, 0.05);
        b.add_ones("v.blk.0.ls2", &[h]);
        b.add_ones("mm.0.weight", &[h * 4]);
        b.add_zeros("mm.0.bias", &[h * 4]);
        b.add_f32("mm.1.weight", &[proj, h * 4], 49, 0.05);
        b.add_zeros("mm.1.bias", &[proj]);
        b.add_f32("mm.3.weight", &[proj, proj], 50, 0.05);
        b.add_zeros("mm.3.bias", &[proj]);
        run_vision_case("internvl", &b, img, 4, proj);
    }

    // 6. Idefics3 / SmolVLM (2x2 pixel-shuffle + single linear mm.model.fc)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "idefics3");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 51, 0.08);
        b.add_f32("v.position_embd.weight", &[grid * grid, h], 52, 0.02);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_zeros("v.blk.0.ln1.bias", &[h]);
        b.add_f32("v.blk.0.attn_q.weight", &[h, h], 53, 0.05);
        b.add_f32("v.blk.0.attn_k.weight", &[h, h], 54, 0.05);
        b.add_f32("v.blk.0.attn_v.weight", &[h, h], 55, 0.05);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 56, 0.05);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_zeros("v.blk.0.ln2.bias", &[h]);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 57, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 58, 0.05);
        b.add_f32("mm.model.fc.weight", &[proj, h * 4], 59, 0.05);
        run_vision_case("idefics3", &b, img, 4, proj);
    }

    // 7. Cohere2V (2x2 pixel-shuffle + SwiGLU-swapped mm.1 + mm.2)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "cohere2v");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 61, 0.08);
        b.add_f32("v.position_embd.weight", &[grid * grid, h], 62, 0.02);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_zeros("v.blk.0.ln1.bias", &[h]);
        b.add_f32("v.blk.0.attn_q.weight", &[h, h], 63, 0.05);
        b.add_f32("v.blk.0.attn_k.weight", &[h, h], 64, 0.05);
        b.add_f32("v.blk.0.attn_v.weight", &[h, h], 65, 0.05);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 66, 0.05);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_zeros("v.blk.0.ln2.bias", &[h]);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 67, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 68, 0.05);
        b.add_f32("mm.1.weight", &[2 * proj, h * 4], 69, 0.05);
        b.add_zeros("mm.1.bias", &[2 * proj]);
        b.add_f32("mm.2.weight", &[proj, proj], 70, 0.05);
        b.add_zeros("mm.2.bias", &[proj]);
        run_vision_case("cohere2v", &b, img, 4, proj);
    }

    // 8. MiniCPMV Perceiver Resampler (`resampler.query` with 6 learned queries)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "resampler");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", h as u32);
        b.u32("clip.vision.feed_forward_length", ff as u32);
        b.u32("clip.vision.projection_dim", proj as u32);
        b.u32("clip.vision.attention.head_count", 2);
        b.u32("clip.vision.resampler.head_count", 2);
        b.u32("clip.vision.block_count", 1);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.add_f32("v.patch_embd.weight", &[h, 3, patch, patch], 71, 0.08);
        b.add_f32("v.position_embd.weight", &[grid * grid, h], 72, 0.02);
        b.add_ones("v.blk.0.ln1.weight", &[h]);
        b.add_zeros("v.blk.0.ln1.bias", &[h]);
        b.add_f32("v.blk.0.attn_q.weight", &[h, h], 73, 0.05);
        b.add_f32("v.blk.0.attn_k.weight", &[h, h], 74, 0.05);
        b.add_f32("v.blk.0.attn_v.weight", &[h, h], 75, 0.05);
        b.add_f32("v.blk.0.attn_out.weight", &[h, h], 76, 0.05);
        b.add_ones("v.blk.0.ln2.weight", &[h]);
        b.add_zeros("v.blk.0.ln2.bias", &[h]);
        b.add_f32("v.blk.0.ffn_up.weight", &[ff, h], 77, 0.05);
        b.add_f32("v.blk.0.ffn_down.weight", &[h, ff], 78, 0.05);
        b.add_f32("resampler.query", &[6, h], 79, 0.05);
        b.add_f32("resampler.kv.weight", &[h, h], 80, 0.05);
        b.add_ones("resampler.ln_q.weight", &[h]);
        b.add_zeros("resampler.ln_q.bias", &[h]);
        b.add_ones("resampler.ln_kv.weight", &[h]);
        b.add_zeros("resampler.ln_kv.bias", &[h]);
        b.add_f32("resampler.attn.q.weight", &[h, h], 81, 0.05);
        b.add_f32("resampler.attn.k.weight", &[h, h], 82, 0.05);
        b.add_f32("resampler.attn.v.weight", &[h, h], 83, 0.05);
        b.add_f32("resampler.attn.out.weight", &[h, h], 84, 0.05);
        b.add_ones("resampler.ln_post.weight", &[h]);
        b.add_zeros("resampler.ln_post.bias", &[h]);
        b.add_f32("resampler.proj.weight", &[proj, h], 85, 0.05);
        run_vision_case("minicpmv_resampler", &b, img, 6, proj);
    }

    // 9. Quantized Q8_0 Vision mmproj (`qwen3vl_merger` via pkg.gguf) + multi-image batched parity!
    {
        let (qh, qff, qproj) = (32usize, 64usize, 32usize);
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_vision_encoder", true);
        b.u32("general.quantization_version", 2);
        b.str("clip.vision.projector_type", "qwen3vl_merger");
        b.u32("clip.vision.image_size", img as u32);
        b.u32("clip.vision.patch_size", patch as u32);
        b.u32("clip.vision.embedding_length", qh as u32);
        b.u32("clip.vision.feed_forward_length", qff as u32);
        b.u32("clip.vision.projection_dim", qproj as u32);
        b.u32("clip.vision.attention.head_count", 4);
        b.u32("clip.vision.block_count", 1);
        b.u32("clip.vision.spatial_merge_size", 2);
        b.f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        b.add_f32("v.patch_embd.weight", &[qh, 3, patch, patch], 91, 0.05);
        b.add_zeros("v.patch_embd.bias", &[qh]);
        b.add_f32("v.position_embd.weight", &[9, qh], 92, 0.02); // 3x3 resized to 4x4!
        b.add_ones("v.blk.0.ln1.weight", &[qh]);
        b.add_zeros("v.blk.0.ln1.bias", &[qh]);
        b.add_q8_0("v.blk.0.attn_qkv.weight", 3 * qh, qh, 93);
        b.add_q8_0("v.blk.0.attn_out.weight", qh, qh, 94);
        b.add_ones("v.blk.0.ln2.weight", &[qh]);
        b.add_zeros("v.blk.0.ln2.bias", &[qh]);
        b.add_q8_0("v.blk.0.ffn_up.weight", qff, qh, 95);
        b.add_q8_0("v.blk.0.ffn_down.weight", qh, qff, 96);
        b.add_q8_0("mm.0.weight", qh * 4, qh * 4, 97);
        b.add_q8_0("mm.2.weight", qproj, qh * 4, 98);
        run_vision_case("qwen3vl_q8_0", &b, img, 4, qproj);

        // Multi-image batched execution matches independent per-image runs
        let dir = tempfile::tempdir().unwrap();
        let (policy, opened) = b.build_source(dir.path(), "qwen3vl_batched.gguf");
        let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
        let idx = source.gguf_index().unwrap();
        let built = clip::build_with_batch(&idx, opts(), true).unwrap();
        assert!(
            built
                .model
                .artifact
                .graph
                .model_functions
                .keys()
                .any(|f| f.domain == "pkg.gguf"),
            "quantized vision mmproj must carry packaged pkg.gguf model-local functions"
        );
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.model.artifact.graph,
                vec![KeyedWeightFile::gguf_source(source)],
            )
            .external_weight_mapping_admission(policy)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let n = 3 * img * img;
        let p0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let p1: Vec<f32> = (0..n).map(|i| ((i * 7) % 19) as f32 * 0.05 - 0.4).collect();
        let mut p_both = p0.clone();
        p_both.extend_from_slice(&p1);
        let r0 = session
            .run(&[(
                "pixel_values",
                &Tensor::from_f32(&[1, 3, img, img], &p0).unwrap(),
            )])
            .unwrap()[0]
            .to_vec_f32();
        let r1 = session
            .run(&[(
                "pixel_values",
                &Tensor::from_f32(&[1, 3, img, img], &p1).unwrap(),
            )])
            .unwrap()[0]
            .to_vec_f32();
        let rb = session
            .run(&[(
                "pixel_values",
                &Tensor::from_f32(&[2, 3, img, img], &p_both).unwrap(),
            )])
            .unwrap()[0]
            .to_vec_f32();
        assert_eq!(rb.len(), r0.len() + r1.len());
        for (i, (&got, &want)) in rb.iter().zip(r0.iter().chain(&r1)).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4,
                "batched multi-image mismatch at {i}: got={got}, want={want}"
            );
        }
    }
}

fn run_audio_case(
    name: &str,
    b: &MmprojBuilder,
    n_mel: usize,
    frames: usize,
    proj_dim: usize,
) -> Vec<f32> {
    run_audio_case_for(name, b, n_mel, frames, proj_dim, MmprojFrontend::Audio)
}

fn run_audio_case_for(
    name: &str,
    b: &MmprojBuilder,
    n_mel: usize,
    frames: usize,
    proj_dim: usize,
    frontend: MmprojFrontend,
) -> Vec<f32> {
    let dir = tempfile::tempdir().unwrap();
    let (policy, opened) = b.build_source(dir.path(), &format!("{name}.gguf"));
    let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let idx = source.gguf_index().unwrap();
    assert_eq!(mmproj_frontend(&idx).unwrap(), frontend, "{name}");
    let built = audio_mmproj::build(&idx, opts())
        .unwrap_or_else(|e| panic!("build audio {name} failed: {e}"));
    assert_eq!(built.model.projected_width, proj_dim, "{name} proj dim");

    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.model.artifact.graph,
            vec![KeyedWeightFile::gguf_source(source)],
        )
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap_or_else(|e| panic!("session build audio {name} failed: {e}"));

    let m1: Vec<f32> = (0..(n_mel * frames))
        .map(|i| ((i % 17) as f32) * 0.04 - 0.3)
        .collect();
    let m2: Vec<f32> = (0..(n_mel * frames))
        .map(|i| ((i % 13) as f32) * 0.08 - 0.4)
        .collect();
    let o1 = session
        .run(&[(
            "input_features",
            &Tensor::from_f32(&[1, n_mel, frames], &m1).unwrap(),
        )])
        .unwrap_or_else(|e| panic!("run audio {name} failed: {e}"));
    let o2 = session
        .run(&[(
            "input_features",
            &Tensor::from_f32(&[1, n_mel, frames], &m2).unwrap(),
        )])
        .unwrap();
    assert_eq!(o1[0].shape.len(), 2, "{name} rank");
    assert!(o1[0].shape[0] > 0, "{name} zero audio tokens");
    assert_eq!(o1[0].shape[1], proj_dim, "{name} proj width");
    let v1 = o1[0].to_vec_f32();
    let v2 = o2[0].to_vec_f32();
    assert!(v1.iter().all(|v| v.is_finite()), "{name} non-finite");
    let diff = v1
        .iter()
        .zip(&v2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff > 1e-5, "{name} audio output insensitive to input");
    v1
}

#[test]
fn qwen2a_fixed_mel_projector_matches_scalar_oracle_and_counts() {
    let mut b = MmprojBuilder::new();
    b.bool("clip.has_vision_encoder", true);
    b.bool("clip.has_audio_encoder", true);
    b.str("clip.projector_type", "qwen2.5o");
    for (field, value) in [
        ("num_mel_bins", 1),
        ("embedding_length", 2),
        ("attention.head_count", 1),
        ("block_count", 1),
        ("projection_dim", 1),
    ] {
        b.u32(&format!("clip.audio.{field}"), value);
    }
    let conv1 = [0.2, 0.6, -0.3, -0.5, 0.1, 0.4];
    let conv2 = [
        0.1, 0.4, -0.2, 0.0, -0.5, 0.2, -0.3, 0.1, 0.6, 0.2, 0.3, -0.4,
    ];
    let bias1 = [0.09, -0.04];
    let bias2 = [-0.08, 0.12];
    let pos = [[0.10, -0.07], [-0.13, 0.04], [0.05, 0.06], [0.02, -0.09]];
    let mut add = |name, shape: &[usize], values: &[f64]| {
        let bytes = values
            .iter()
            .flat_map(|x| (*x as f32).to_le_bytes())
            .collect();
        b.tensors
            .push((name, 0, shape.iter().map(|&x| x as u64).collect(), bytes));
    };
    add("a.conv1d.1.weight".into(), &[2, 1, 3], &conv1);
    add("a.conv1d.2.weight".into(), &[2, 2, 3], &conv2);
    add("a.conv1d.1.bias".into(), &[2, 1], &bias1);
    add("a.conv1d.2.bias".into(), &[2, 1], &bias2);
    add("a.position_embd.weight".into(), &[4, 2], &pos.concat());
    add(
        "a.blk.0.attn_q.weight".into(),
        &[2, 2],
        &[0.2, -0.3, 0.4, 0.5],
    );
    add(
        "a.blk.0.attn_k.weight".into(),
        &[2, 2],
        &[-0.3, 0.7, 0.8, -0.2],
    );
    add(
        "a.blk.0.attn_v.weight".into(),
        &[2, 2],
        &[0.4, -0.5, 0.6, 0.3],
    );
    add(
        "a.blk.0.attn_out.weight".into(),
        &[2, 2],
        &[0.5, 0.2, -0.3, 0.4],
    );
    add("mm.a.fc.weight".into(), &[1, 2], &[0.3, -0.4]);
    add("mm.a.fc.bias".into(), &[1], &[0.2]);
    for stem in ["a.blk.0.ln1", "a.blk.0.ln2", "a.post_ln"] {
        b.add_ones(&format!("{stem}.weight"), &[2]);
        b.add_zeros(&format!("{stem}.bias"), &[2]);
    }
    for stem in ["attn_q", "attn_v", "attn_out", "ffn_up", "ffn_down"] {
        b.add_zeros(&format!("a.blk.0.{stem}.bias"), &[2]);
    }
    for stem in ["ffn_up", "ffn_down"] {
        b.add_zeros(&format!("a.blk.0.{stem}.weight"), &[2, 2]);
    }
    b.add_ones("mm.0.weight", &[2, 2]);
    b.add_ones("mm.2.weight", &[1, 2]);

    fn gelu(x: f64) -> f64 {
        let z = x / std::f64::consts::SQRT_2;
        let mut term = z;
        let mut sum = term;
        for n in 1..16 {
            term *= -z * z / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        x * 0.5 * (1.0 + 2.0 * sum / std::f64::consts::PI.sqrt())
    }
    fn norm([a, b]: [f64; 2]) -> [f64; 2] {
        let half_difference = (a - b) / 2.0;
        let scaled = half_difference / (half_difference * half_difference + 1e-5).sqrt();
        [scaled, -scaled]
    }
    fn linear(x: [f64; 2], w: [[f64; 2]; 2]) -> [f64; 2] {
        w.map(|[a, b]| a * x[0] + b * x[1])
    }

    let dir = tempfile::tempdir().unwrap();
    let (policy, opened) = b.build_source(dir.path(), "qwen2a-fixed-mel.gguf");
    let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let index = source.gguf_index().unwrap();
    let Err(error) = audio_mmproj::build(&index, opts()) else {
        panic!("a successful projector build must not enable ordinary GGUF serving admission");
    };
    assert!(
        error.to_string().contains("exact feature counts"),
        "{error}"
    );
    for (file, key, shape) in [
        ("extra-norm.gguf", "a.blk.0.norm_out.weight", &[2][..]),
        ("extra-conv.gguf", "a.blk.0.conv_dw.weight", &[2, 1, 3][..]),
    ] {
        let mut malformed = MmprojBuilder {
            facts: b.facts.clone(),
            tensors: b.tensors.clone(),
        };
        malformed.add_ones(key, shape);
        let (policy, opened) = malformed.build_source(dir.path(), file);
        let source = opened.admit_and_map(policy, || Ok(())).unwrap();
        let index = source.gguf_index().unwrap();
        let Err(error) = audio_mmproj::build_qwen2a_for_mel_frames(&index, opts(), 6) else {
            panic!("Qwen2A must refuse nonreference block tensor {key}");
        };
        let message = error.to_string();
        assert!(
            message.contains(key) && message.contains("Qwen2A transformer"),
            "{message}"
        );
    }
    for frames in [0, 2, 9] {
        let Err(error) = audio_mmproj::build_qwen2a_for_mel_frames(&index, opts(), frames) else {
            panic!("frame count {frames} is outside the position or pooling bounds");
        };
        assert!(
            error.to_string().contains("a.position_embd.weight"),
            "{error}"
        );
    }
    for frames in 3..=8 {
        let mel: Vec<_> = (0..frames)
            .map(|t| ((t as f64 + 0.2) * 1.31).sin() * 0.8)
            .collect();
        let pad = |i: usize, k: usize| (i + k).checked_sub(1);
        let stem1: Vec<[f64; 2]> = (0..frames)
            .map(|t| {
                std::array::from_fn(|c| {
                    gelu(
                        bias1[c]
                            + (0..3)
                                .map(|k| {
                                    conv1[c * 3 + k]
                                        * pad(t, k).and_then(|p| mel.get(p)).copied().unwrap_or(0.0)
                                })
                                .sum::<f64>(),
                    )
                })
            })
            .collect();
        let hidden: Vec<[f64; 2]> = (0..frames.div_ceil(2))
            .map(|t| {
                std::array::from_fn(|c| {
                    let mut z = bias2[c];
                    for ch in 0..2 {
                        for k in 0..3 {
                            if let Some(row) = pad(2 * t, k).and_then(|p| stem1.get(p)) {
                                z += conv2[(c * 2 + ch) * 3 + k] * row[ch];
                            }
                        }
                    }
                    gelu(z) + pos[t][c]
                })
            })
            .collect();
        let normalized: Vec<_> = hidden.iter().copied().map(norm).collect();
        let encoded: Vec<_> = hidden
            .iter()
            .zip(&normalized)
            .map(|(h, &x)| {
                let q = linear(x, [[0.2, -0.3], [0.4, 0.5]]);
                let (mut value, mut total) = ([0.0; 2], 0.0);
                for &y in &normalized {
                    let k = linear(y, [[-0.3, 0.7], [0.8, -0.2]]);
                    let v = linear(y, [[0.4, -0.5], [0.6, 0.3]]);
                    let score = ((q[0] * k[0] + q[1] * k[1]) / 2.0_f64.sqrt()).exp();
                    total += score;
                    for c in 0..2 {
                        value[c] += score * v[c];
                    }
                }
                let attention = linear(value.map(|x| x / total), [[0.5, 0.2], [-0.3, 0.4]]);
                [h[0] + attention[0], h[1] + attention[1]]
            })
            .collect();
        let expected: Vec<_> = encoded
            .chunks_exact(2)
            .map(|pair| {
                let [a, b] = norm([
                    (pair[0][0] + pair[1][0]) / 2.0,
                    (pair[0][1] + pair[1][1]) / 2.0,
                ]);
                0.3 * a - 0.4 * b + 0.2
            })
            .collect();

        let built = audio_mmproj::build_qwen2a_for_mel_frames(&index, opts(), frames).unwrap();
        assert_eq!(built.projected_frames, expected.len());
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.model.artifact.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let input = Tensor::from_f32(
            &[1, 1, frames],
            &mel.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        )
        .unwrap();
        let output = session.run(&[("input_features", &input)]).unwrap();
        assert_eq!(output[0].shape, [expected.len(), 1], "frames={frames}");
        for (actual, expected) in output[0].to_vec_f32().into_iter().zip(expected) {
            assert!(
                (f64::from(actual) - expected).abs() < 2e-5,
                "frames={frames}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
#[ignore = "requires the original Qwen2.5-Omni F16 projector header in QWEN2A_OMNI_MMPROJ"]
fn original_qwen2a_header_builds_the_fixed_mel_graph() {
    use std::io::Read;

    // ggml-org/Qwen2.5-Omni-3B-GGUF revision 75f1b73b657a50f5092502799457ccb4a4a1f9df.
    let path = std::env::var_os("QWEN2A_OMNI_MMPROJ").expect("set the original projector path");
    let mut header = Vec::new();
    std::fs::File::open(path)
        .unwrap()
        .take(256 * 1024)
        .read_to_end(&mut header)
        .unwrap();
    let index = nxrt_loader::gguf_index(&header, 2_623_983_328).unwrap();
    let built =
        audio_mmproj::build_qwen2a_for_mel_frames(&index, original_qwen2a_opts(), 2990).unwrap();
    assert_eq!(built.model.n_mel, 128);
    assert_eq!(built.model.executed_layers, 32);
    assert_eq!(built.model.projected_width, 2048);
    assert_eq!(built.projected_frames, 747);
    // Both counts fit the learned 1,500-position capacity; only the first
    // stays within the batch-one FP32 score feasibility budget.
    let Err(error) =
        audio_mmproj::build_qwen2a_for_mel_frames(&index, original_qwen2a_opts(), 2991)
    else {
        panic!("one more attention row must exceed the dense runtime budget");
    };
    let message = error.to_string();
    assert!(
        message.contains("1496 attention rows with 20 heads")
            && message.contains("feasibility limit"),
        "{message}"
    );
}

fn original_qwen2a_opts() -> BuildOptions {
    BuildOptions {
        max_layers: 64,
        max_tensors: 2048,
        max_nodes: 8192,
        max_inline_bytes: 2 * 1024 * 1024,
    }
}

#[test]
#[ignore = "requires the original full Qwen2.5-Omni F16 projector in QWEN2A_OMNI_MMPROJ"]
fn original_qwen2a_weights_project_fixed_mel_frames_on_native_cpu() {
    let path = std::env::var_os("QWEN2A_OMNI_MMPROJ").expect("set the original projector path");
    let path = Path::new(&path);
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(
        path.parent().unwrap(),
        path.file_name().unwrap(),
        "original-qwen2a.gguf",
    )
    .unwrap()
    .admit_and_map(policy.clone(), || Ok(()))
    .unwrap();
    let index = source.gguf_index().unwrap();
    for (frames, expected) in [(6, 1), (7, 2)] {
        let built =
            audio_mmproj::build_qwen2a_for_mel_frames(&index, original_qwen2a_opts(), frames)
                .unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.model.artifact.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let values = (0..128 * frames)
            .map(|i| (i as f32 * 0.11).sin() * 0.4)
            .collect::<Vec<_>>();
        let input = Tensor::from_f32(&[1, 128, frames], &values).unwrap();
        let zero = Tensor::from_f32(&[1, 128, frames], &vec![0.0; values.len()]).unwrap();
        let actual = session.run(&[("input_features", &input)]).unwrap();
        let control = session.run(&[("input_features", &zero)]).unwrap();
        assert_eq!(actual[0].shape, [expected, 2048]);
        let values = actual[0].to_vec_f32();
        assert!(values.iter().all(|v| v.is_finite()));
        assert!(
            values
                .iter()
                .zip(control[0].to_vec_f32())
                .any(|(x, y)| (x - y).abs() > 1e-4)
        );
    }
}

#[test]
fn audio_mmproj_families_execute_on_native_cpu() {
    let (h, ff, proj, n_mel) = (8usize, 16usize, 12usize, 8usize);

    // 1. Ultravox (Whisper 2x Conv1D + biasless K + stack_factor=2 on ODD frame length 10->5->pad to 6->3 tokens + SwiGLU-swapped)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_audio_encoder", true);
        b.str("clip.audio.projector_type", "ultravox");
        b.u32("clip.audio.num_mel_bins", n_mel as u32);
        b.u32("clip.audio.embedding_length", h as u32);
        b.u32("clip.audio.attention.head_count", 2);
        b.u32("clip.audio.block_count", 1);
        b.u32("clip.audio.projector.stack_factor", 2);
        b.u32("clip.audio.projection_dim", proj as u32);
        b.add_f32("a.conv1d.0.weight", &[h, n_mel, 3], 1, 0.08);
        b.add_zeros("a.conv1d.0.bias", &[h]);
        b.add_f32("a.conv1d.1.weight", &[h, h, 3], 2, 0.08);
        b.add_zeros("a.conv1d.1.bias", &[h]);
        b.add_f32("a.position_embd.weight", &[32, h], 3, 0.02);
        b.add_ones("a.blk.0.ln1.weight", &[h]);
        b.add_zeros("a.blk.0.ln1.bias", &[h]);
        b.add_f32("a.blk.0.attn_q.weight", &[h, h], 4, 0.05);
        b.add_zeros("a.blk.0.attn_q.bias", &[h]);
        b.add_f32("a.blk.0.attn_k.weight", &[h, h], 5, 0.05); // biasless K!
        b.add_f32("a.blk.0.attn_v.weight", &[h, h], 6, 0.05);
        b.add_zeros("a.blk.0.attn_v.bias", &[h]);
        b.add_f32("a.blk.0.attn_out.weight", &[h, h], 7, 0.05);
        b.add_ones("a.blk.0.ln2.weight", &[h]);
        b.add_zeros("a.blk.0.ln2.bias", &[h]);
        b.add_f32("a.blk.0.ffn_up.weight", &[ff, h], 8, 0.05);
        b.add_f32("a.blk.0.ffn_down.weight", &[h, ff], 9, 0.05);
        b.add_ones("mm.a.norm_pre.weight", &[h * 2]);
        b.add_f32("mm.a.1.weight", &[2 * proj, h * 2], 10, 0.05);
        b.add_ones("mm.a.norm_mid.weight", &[proj]);
        b.add_f32("mm.a.2.weight", &[proj, proj], 11, 0.05);
        run_audio_case("ultravox", &b, n_mel, 10, proj);

        b.tensors.retain(|(name, ..)| name != "a.conv1d.1.bias");
        b.add_zeros("a.conv1d.1.bias", &[h, 1]);
        let dir = tempfile::tempdir().unwrap();
        let (policy, opened) = b.build_source(dir.path(), "ultravox-column-bias.gguf");
        let source = opened.admit_and_map(policy, || Ok(())).unwrap();
        let index = source.gguf_index().unwrap();
        let Err(error) = audio_mmproj::build(&index, opts()) else {
            panic!("the Qwen2A column bias layout must not change Ultravox admission");
        };
        let message = error.to_string();
        assert!(
            message.contains("a.conv1d.1.bias") && message.contains("must be [hidden]"),
            "{message}"
        );
    }

    // 2. Qwen3-Audio (3-layer Conv2D stem + conv_out + 2-layer GELU MLP)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_audio_encoder", true);
        b.str("clip.audio.projector_type", "qwen3a");
        b.u32("clip.audio.num_mel_bins", 16);
        b.u32("clip.audio.embedding_length", h as u32);
        b.u32("clip.audio.attention.head_count", 2);
        b.u32("clip.audio.block_count", 1);
        b.u32("clip.audio.projection_dim", proj as u32);
        b.add_f32("a.conv2d.0.weight", &[4, 1, 3, 3], 21, 0.35);
        b.add_zeros("a.conv2d.0.bias", &[4]);
        b.add_f32("a.conv2d.1.weight", &[4, 4, 3, 3], 22, 0.35);
        b.add_zeros("a.conv2d.1.bias", &[4]);
        b.add_f32("a.conv2d.2.weight", &[4, 4, 3, 3], 23, 0.35);
        b.add_zeros("a.conv2d.2.bias", &[4]);
        // freq: 16 -> 8 -> 4 -> 2, channels=4 => 4*2 = 8
        b.add_f32("a.conv_out.weight", &[h, 8], 24, 0.35);
        b.add_ones("a.blk.0.ln1.weight", &[h]);
        b.add_zeros("a.blk.0.ln1.bias", &[h]);
        b.add_f32("a.blk.0.attn_q.weight", &[h, h], 25, 0.05);
        b.add_f32("a.blk.0.attn_k.weight", &[h, h], 26, 0.05);
        b.add_f32("a.blk.0.attn_v.weight", &[h, h], 27, 0.05);
        b.add_f32("a.blk.0.attn_out.weight", &[h, h], 28, 0.05);
        b.add_ones("a.blk.0.ln2.weight", &[h]);
        b.add_zeros("a.blk.0.ln2.bias", &[h]);
        b.add_f32("a.blk.0.ffn_up.weight", &[ff, h], 29, 0.05);
        b.add_f32("a.blk.0.ffn_down.weight", &[h, ff], 30, 0.05);
        b.add_f32("mm.a.0.weight", &[proj, h], 31, 0.05);
        b.add_zeros("mm.a.0.bias", &[proj]);
        b.add_f32("mm.a.2.weight", &[proj, proj], 32, 0.05);
        b.add_zeros("mm.a.2.bias", &[proj]);
        run_audio_case("qwen3a", &b, 16, 16, proj);

        // Verify Qwen3A 100-frame chunking: 200 frames -> 2 chunks * 13 = 26 output tokens (NOT 25)!
        let dir = tempfile::tempdir().unwrap();
        let (policy, opened) = b.build_source(dir.path(), "qwen3a_chunk.gguf");
        let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
        let idx = source.gguf_index().unwrap();
        let built = audio_mmproj::build(&idx, opts()).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.model.artifact.graph,
                vec![KeyedWeightFile::gguf_source(source)],
            )
            .external_weight_mapping_admission(policy)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let mel200 = Tensor::from_f32(&[1, 16, 200], &vec![0.1f32; 16 * 200]).unwrap();
        let out200 = session.run(&[("input_features", &mel200)]).unwrap();
        assert_eq!(
            out200[0].shape,
            vec![26, proj],
            "qwen3a 2x100-frame chunks must yield 26 rows"
        );
    }

    // 3. Conformer / Parakeet (Conv2D subsampling + macaron FFN + depthwise Conv1D module + ReLU MLP)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_audio_encoder", true);
        b.str("clip.audio.projector_type", "conformer");
        b.u32("clip.audio.num_mel_bins", 8);
        b.u32("clip.audio.embedding_length", h as u32);
        b.u32("clip.audio.attention.head_count", 2);
        b.u32("clip.audio.block_count", 1);
        b.u32("clip.audio.projection_dim", proj as u32);
        b.add_f32("a.pre_encode.conv.0.weight", &[4, 1, 3, 3], 41, 0.08);
        b.add_zeros("a.pre_encode.conv.0.bias", &[4]);
        b.add_f32("a.pre_encode.conv.2.weight", &[4, 1, 3, 3], 42, 0.08); // depthwise
        b.add_zeros("a.pre_encode.conv.2.bias", &[4]);
        b.add_f32("a.pre_encode.conv.3.weight", &[4, 4, 1, 1], 43, 0.08); // pointwise
        b.add_zeros("a.pre_encode.conv.3.bias", &[4]);
        // freq: 8 -> 4 -> 2 -> 2, channels=4 => 8
        b.add_f32("a.pre_encode.out.weight", &[h, 8], 44, 0.05);
        b.add_ones("a.blk.0.ffn_norm_1.weight", &[h]);
        b.add_zeros("a.blk.0.ffn_norm_1.bias", &[h]);
        b.add_f32("a.blk.0.ffn_up_1.weight", &[ff, h], 45, 0.05);
        b.add_f32("a.blk.0.ffn_down_1.weight", &[h, ff], 46, 0.05);
        b.add_ones("a.blk.0.ln1.weight", &[h]);
        b.add_zeros("a.blk.0.ln1.bias", &[h]);
        b.add_f32("a.blk.0.attn_q.weight", &[h, h], 47, 0.05);
        b.add_f32("a.blk.0.attn_k.weight", &[h, h], 48, 0.05);
        b.add_f32("a.blk.0.attn_v.weight", &[h, h], 49, 0.05);
        b.add_f32("a.blk.0.attn_out.weight", &[h, h], 50, 0.05);
        b.add_ones("a.blk.0.conv_norm.weight", &[h]);
        b.add_zeros("a.blk.0.conv_norm.bias", &[h]);
        b.add_f32("a.blk.0.conv_pw1.weight", &[2 * h, h], 51, 0.05);
        b.add_f32("a.blk.0.conv_dw.weight", &[h, 1, 3], 52, 0.08);
        b.add_f32("a.blk.0.conv_pw2.weight", &[h, h], 53, 0.05);
        b.add_ones("a.blk.0.ln2.weight", &[h]);
        b.add_zeros("a.blk.0.ln2.bias", &[h]);
        b.add_f32("a.blk.0.ffn_up.weight", &[ff, h], 54, 0.05);
        b.add_f32("a.blk.0.ffn_down.weight", &[h, ff], 55, 0.05);
        b.add_ones("a.blk.0.norm_out.weight", &[h]);
        b.add_zeros("a.blk.0.norm_out.bias", &[h]);
        b.add_f32("mm.a.0.weight", &[proj, h], 56, 0.05);
        b.add_f32("mm.a.2.weight", &[proj, proj], 57, 0.05);
        run_audio_case("conformer", &b, 8, 12, proj);
    }

    // 4. Gemma 4A (1D RoPE + RMSNorm + Gated FFN + SingleLinear)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_audio_encoder", true);
        b.str("clip.audio.projector_type", "gemma4a");
        b.u32("clip.audio.num_mel_bins", n_mel as u32);
        b.u32("clip.audio.embedding_length", h as u32);
        b.u32("clip.audio.attention.head_count", 2);
        b.u32("clip.audio.block_count", 1);
        b.u32("clip.audio.projection_dim", proj as u32);
        b.add_f32("a.input_proj.weight", &[h, n_mel], 61, 0.08);
        b.add_ones("a.blk.0.ln1.weight", &[h]);
        b.add_f32("a.blk.0.attn_qkv.weight", &[3 * h, h], 62, 0.05);
        b.add_f32("a.blk.0.attn_out.weight", &[h, h], 63, 0.05);
        b.add_ones("a.blk.0.ln2.weight", &[h]);
        b.add_f32("a.blk.0.ffn_gate.weight", &[ff, h], 64, 0.05);
        b.add_f32("a.blk.0.ffn_up.weight", &[ff, h], 65, 0.05);
        b.add_f32("a.blk.0.ffn_down.weight", &[h, ff], 66, 0.05);
        b.add_ones("a.post_ln.weight", &[h]);
        b.add_f32("mm.a.fc.weight", &[proj, h], 67, 0.06);
        let explicit = run_audio_case("gemma4a", &b, n_mel, 7, proj);
        let projector_key = |builder: &mut MmprojBuilder, from: &str, to: &str| {
            builder
                .tensors
                .iter_mut()
                .find(|(key, _, _, _)| key == from)
                .unwrap()
                .0 = to.into();
        };
        projector_key(&mut b, "mm.a.fc.weight", "mm.fc.weight");
        let legacy = run_audio_case("audio-only-unscoped", &b, n_mel, 7, proj);
        assert_eq!(
            legacy, explicit,
            "an unambiguous single audio role may use unscoped weights"
        );
        projector_key(&mut b, "mm.fc.weight", "mm.a.fc.weight");
        b.bool("clip.has_vision_encoder", true);
        b.str("clip.vision.projector_type", "mlp");
        // These would also fit the audio MLP geometrically and must not be used by it.
        b.add_f32("mm.0.weight", &[h, h], 68, 0.06);
        b.add_f32("mm.2.weight", &[proj, h], 69, 0.06);
        let combined = run_audio_case_for(
            "combined-scoped-audio",
            &b,
            n_mel,
            7,
            proj,
            MmprojFrontend::VisionAndAudio,
        );
        assert_eq!(
            combined, explicit,
            "unscoped vision weights must not change the audio output"
        );

        let dir = tempfile::tempdir().unwrap();
        b.tensors.retain(|(key, _, _, _)| key != "mm.a.fc.weight");
        for (name, field, malformed) in [
            ("missing-audio", "audio-scoped", false),
            ("malformed-audio", "mm.a.fc.weight", true),
        ] {
            if malformed {
                b.add_ones("mm.a.fc.weight", &[proj]);
            }
            let (policy, opened) = b.build_source(dir.path(), &format!("{name}.gguf"));
            let source = opened.admit_and_map(policy, || Ok(())).unwrap();
            let idx = source.gguf_index().unwrap();
            let Err(error) = audio_mmproj::build(&idx, opts()) else {
                panic!("{name} must not fall through to unscoped vision weights");
            };
            assert!(error.to_string().contains(field), "{name}: {error}");
        }
    }

    // 5. Higgs-Audio (Whisper Conv1D + depthwise Conv1D downsample + ReLU MLP)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_audio_encoder", true);
        b.str("clip.audio.projector_type", "higgs_audio");
        b.u32("clip.audio.num_mel_bins", n_mel as u32);
        b.u32("clip.audio.embedding_length", h as u32);
        b.u32("clip.audio.attention.head_count", 2);
        b.u32("clip.audio.block_count", 1);
        b.u32("clip.audio.projection_dim", proj as u32);
        b.add_f32("a.conv1d.0.weight", &[h, n_mel, 3], 71, 0.08);
        b.add_f32("a.conv1d.1.weight", &[h, h, 3], 72, 0.08);
        b.add_ones("a.blk.0.ln1.weight", &[h]);
        b.add_zeros("a.blk.0.ln1.bias", &[h]);
        b.add_f32("a.blk.0.attn_q.weight", &[h, h], 73, 0.05);
        b.add_f32("a.blk.0.attn_k.weight", &[h, h], 74, 0.05);
        b.add_f32("a.blk.0.attn_v.weight", &[h, h], 75, 0.05);
        b.add_f32("a.blk.0.attn_out.weight", &[h, h], 76, 0.05);
        b.add_ones("a.blk.0.ln2.weight", &[h]);
        b.add_zeros("a.blk.0.ln2.bias", &[h]);
        b.add_f32("a.blk.0.ffn_up.weight", &[ff, h], 77, 0.05);
        b.add_f32("a.blk.0.ffn_down.weight", &[h, ff], 78, 0.05);
        b.add_f32("mm.a.downsample_conv.weight", &[h, 1, 3], 79, 0.35);
        b.add_ones("mm.a.downsample_conv.bias", &[h]);
        b.add_f32("mm.a.1.weight", &[proj, h], 80, 0.35);
        b.add_ones("mm.a.1.bias", &[proj]);
        b.add_f32("mm.a.2.weight", &[proj, proj], 81, 0.35);
        let scoped = run_audio_case("higgs_audio", &b, n_mel, 12, proj);
        let downsample_aliases = b
            .tensors
            .iter_mut()
            .filter(|(key, _, _, _)| key.starts_with("mm.a.downsample_conv."))
            .map(|tensor| {
                let scoped = tensor.clone();
                tensor.0 = tensor.0.replacen("mm.a.", "mm.", 1);
                scoped
            })
            .collect::<Vec<_>>();
        assert_eq!(downsample_aliases.len(), 2);
        let mixed = run_audio_case("higgs_audio_mixed_aliases", &b, n_mel, 12, proj);
        assert_eq!(
            mixed, scoped,
            "distinct audio slots may mix legacy and scoped names"
        );

        b.tensors.extend(downsample_aliases);
        let dir = tempfile::tempdir().unwrap();
        let (policy, opened) = b.build_source(dir.path(), "higgs_duplicate_downsample.gguf");
        let source = opened.admit_and_map(policy, || Ok(())).unwrap();
        let index = source.gguf_index().unwrap();
        let Err(error) = audio_mmproj::build(&index, opts()) else {
            panic!("two aliases for the same downsample slot must be rejected");
        };
        let error = error.to_string();
        assert!(
            error.contains("mm.downsample_conv.") && error.contains("not declared"),
            "{error}"
        );
    }

    // 6. MeraLion (Whisper Conv1D + stack_factor=2 + LN + linear0(SiLU) + gate_up(GLU) + linear2)
    {
        let mut b = MmprojBuilder::new();
        b.bool("clip.has_audio_encoder", true);
        b.str("clip.audio.projector_type", "meralion");
        b.u32("clip.audio.num_mel_bins", n_mel as u32);
        b.u32("clip.audio.embedding_length", h as u32);
        b.u32("clip.audio.attention.head_count", 2);
        b.u32("clip.audio.block_count", 1);
        b.u32("clip.audio.projector.stack_factor", 2);
        b.u32("clip.audio.projection_dim", proj as u32);
        b.add_f32("a.conv1d.0.weight", &[h, n_mel, 3], 82, 0.25);
        b.add_f32("a.conv1d.1.weight", &[h, h, 3], 83, 0.25);
        b.add_ones("a.blk.0.ln1.weight", &[h]);
        b.add_zeros("a.blk.0.ln1.bias", &[h]);
        b.add_f32("a.blk.0.attn_q.weight", &[h, h], 84, 0.15);
        b.add_f32("a.blk.0.attn_k.weight", &[h, h], 85, 0.15);
        b.add_f32("a.blk.0.attn_v.weight", &[h, h], 86, 0.15);
        b.add_f32("a.blk.0.attn_out.weight", &[h, h], 87, 0.15);
        b.add_ones("a.blk.0.ln2.weight", &[h]);
        b.add_zeros("a.blk.0.ln2.bias", &[h]);
        b.add_f32("a.blk.0.ffn_up.weight", &[ff, h], 88, 0.15);
        b.add_f32("a.blk.0.ffn_down.weight", &[h, ff], 89, 0.15);
        b.add_ones("mm.a.ln.weight", &[h * 2]);
        b.add_zeros("mm.a.ln.bias", &[h * 2]);
        b.add_f32("mm.a.mlp.0.weight", &[proj, h * 2], 90, 0.25);
        b.add_f32("mm.a.mlp.gate.weight", &[2 * proj, proj], 91, 0.25);
        b.add_f32("mm.a.mlp.2.weight", &[proj, proj], 92, 0.25);
        run_audio_case("meralion", &b, n_mel, 12, proj);
    }
}

#[test]
fn dual_modality_dynamic_feature_splice_preserves_order_and_decode_zero_copy() {
    let dir = tempfile::tempdir().unwrap();
    let hidden = 4usize;
    let vocab = 6usize;
    // Build tiny token embedding table where row i has constant value (i + 1) as f32
    let mut table_bytes = Vec::with_capacity(vocab * hidden * 4);
    for row in 0..vocab {
        for _ in 0..hidden {
            table_bytes.extend_from_slice(&((row + 1) as f32).to_le_bytes());
        }
    }
    let bytes = wire::container(
        &[("general.architecture".into(), 8, wire::string("llama"))],
        &[(
            "token_embd.weight".into(),
            0,
            vec![vocab as u64, hidden as u64],
            table_bytes,
        )],
    );
    std::fs::write(dir.path().join("emb.gguf"), &bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "emb.gguf", "emb.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();

    let binding = TensorBinding {
        name: "token_embd.weight".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![vocab, hidden],
        logical_shape: vec![vocab, hidden],
        packed_format: None,
    };
    let asm = EmbeddingAssembler::new(
        Parameter::new(binding),
        SequenceAssembly::InsertTwoDynamicFeatures,
    )
    .unwrap();
    let built = EmbeddingTask
        .build(
            &asm,
            Limits {
                max_nodes: 2048,
                max_inline_bytes: 65536,
            },
        )
        .unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();

    // Text tokens [0, 1, 2] -> rows [1.0, 2.0, 3.0]
    // Image features: 2 rows of 10.0 inserted at index 1
    // Audio features: 3 rows of 20.0 inserted at index 2 (in original text indices!)
    // Expected order: [T0=1, I0=10, I1=10, T1=2, A0=20, A1=20, A2=20, T2=3]
    let out = session
        .run(&[
            ("token_ids", &Tensor::from_i64(&[1, 3], &[0, 1, 2]).unwrap()),
            ("position_offset", &Tensor::from_i64(&[1], &[0]).unwrap()),
            ("iteration", &Tensor::from_i64(&[1], &[0]).unwrap()),
            (
                "features",
                &Tensor::from_f32(&[2, hidden], &[10.0; 8]).unwrap(),
            ),
            ("insert_at", &Tensor::from_i64(&[1], &[1]).unwrap()),
            (
                "secondary_features",
                &Tensor::from_f32(&[3, hidden], &[20.0; 12]).unwrap(),
            ),
            (
                "secondary_insert_at",
                &Tensor::from_i64(&[1], &[2]).unwrap(),
            ),
        ])
        .unwrap();
    let emb = out[0].to_vec_f32();
    let row_heads: Vec<f32> = (0..8).map(|r| emb[r * hidden]).collect();
    assert_eq!(row_heads, vec![1.0, 10.0, 10.0, 2.0, 20.0, 20.0, 20.0, 3.0]);
    assert_eq!(out[2].to_vec_i64(), vec![8]);

    // Reverse order: audio BEFORE image (insert_at=2 for image, secondary_insert_at=1 for audio)
    // Expected: [T0=1, A0=20, A1=20, A2=20, T1=2, I0=10, I1=10, T2=3]
    let out_rev = session
        .run(&[
            ("token_ids", &Tensor::from_i64(&[1, 3], &[0, 1, 2]).unwrap()),
            ("position_offset", &Tensor::from_i64(&[1], &[0]).unwrap()),
            ("iteration", &Tensor::from_i64(&[1], &[0]).unwrap()),
            (
                "features",
                &Tensor::from_f32(&[2, hidden], &[10.0; 8]).unwrap(),
            ),
            ("insert_at", &Tensor::from_i64(&[1], &[2]).unwrap()),
            (
                "secondary_features",
                &Tensor::from_f32(&[3, hidden], &[20.0; 12]).unwrap(),
            ),
            (
                "secondary_insert_at",
                &Tensor::from_i64(&[1], &[1]).unwrap(),
            ),
        ])
        .unwrap();
    let emb_rev = out_rev[0].to_vec_f32();
    let row_heads_rev: Vec<f32> = (0..8).map(|r| emb_rev[r * hidden]).collect();
    assert_eq!(
        row_heads_rev,
        vec![1.0, 20.0, 20.0, 20.0, 2.0, 10.0, 10.0, 3.0]
    );

    // Decode step (iteration = 1): zero media rows spliced, only token 4 -> [5.0] at pos 8
    let out_dec = session
        .run(&[
            ("token_ids", &Tensor::from_i64(&[1, 1], &[4]).unwrap()),
            ("position_offset", &Tensor::from_i64(&[1], &[8]).unwrap()),
            ("iteration", &Tensor::from_i64(&[1], &[1]).unwrap()),
            (
                "features",
                &Tensor::from_f32(&[2, hidden], &[10.0; 8]).unwrap(),
            ),
            ("insert_at", &Tensor::from_i64(&[1], &[1]).unwrap()),
            (
                "secondary_features",
                &Tensor::from_f32(&[3, hidden], &[20.0; 12]).unwrap(),
            ),
            (
                "secondary_insert_at",
                &Tensor::from_i64(&[1], &[2]).unwrap(),
            ),
        ])
        .unwrap();
    assert_eq!(out_dec[0].shape, vec![1, 1, hidden]);
    assert_eq!(out_dec[0].to_vec_f32(), vec![5.0; hidden]);
    assert_eq!(out_dec[1].to_vec_i64(), vec![8]);
    assert_eq!(out_dec[2].to_vec_i64(), vec![9]);
}
