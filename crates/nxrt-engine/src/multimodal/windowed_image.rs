//! Explicit CPU image-only requests over an admitted windowed projector and an
//! MRoPE decoder. This session does not participate in ordinary model loading,
//! HTTP serving, tokenization, or sampling.

use super::{
    MAX_ENCODED_MEDIA_BYTES,
    positions::{MropeCursor, MropePositions, MropeSpan},
};
use anyhow::{Context, ensure};
use nxrt_ep_api::{ExecutionProvider, resources::ExecutionResources};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::DataType;
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OnnxLoadLimits};
use nxrt_metadata::SequenceInputKind;
use nxrt_mobius::{
    builder::{Limits, Parameter},
    gguf::{
        self, BuildOptions,
        clip::{self, ImageInterpolation, ResolvedWindowedVision},
    },
    models::embedding::{EmbeddingAssembler, EmbeddingTask, SequenceAssembly},
};
use nxrt_preprocess::image::{Interpolation, MAX_IMAGE_PIXELS, Normalization, PlannedEncodedImage};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{num::NonZeroUsize, sync::Arc};

const LOGITS_INDEX: &str = "logits_indices";

#[derive(Clone, Copy, Debug)]
pub struct WindowedImageOptions {
    /// The decoder must use `InputsEmbeds` with Float32 append-only KV.
    pub build: BuildOptions,
    pub load_limits: OnnxLoadLimits,
    pub max_encoded_bytes: NonZeroUsize,
    /// Host payload ceiling for the committed and replacement KV caches together.
    /// Does not reserve memory or include weights, workspace, or other sessions.
    pub max_peak_kv_bytes: NonZeroUsize,
}

/// Last-row logits and the committed physical/rotary cursor for this request.
pub struct WindowedImageOutput {
    /// Float32 `[1, 1, vocabulary]`.
    pub logits: Tensor,
    pub cursor: MropeCursor,
    pub image_feature_rows: usize,
}

/// One CPU request sequence: one complete image prefill, then text appends.
/// The supplied GGUF groups already own their admitted original mappings.
pub struct WindowedImageSession {
    vision: ResolvedWindowedVision,
    vision_weights: Vec<KeyedWeightFile>,
    embeddings: InferenceSession,
    decoder: InferenceSession,
    cache: Vec<CacheSlot>,
    kv_bytes_per_row: usize,
    cpu: Arc<CpuExecutionProvider>,
    options: WindowedImageOptions,
    budget: NonZeroUsize,
    width: usize,
    input_vocab: usize,
    output_vocab: usize,
    cursor: MropeCursor,
}

struct CacheSlot {
    name: String,
    output: usize,
    heads: usize,
    width: usize,
    value: Tensor,
}

impl WindowedImageSession {
    pub fn new(
        decoder: &AdmittedGgufGroup<'_>,
        projector: &AdmittedGgufGroup<'_>,
        options: WindowedImageOptions,
        cpu: Arc<CpuExecutionProvider>,
    ) -> anyhow::Result<Self> {
        ensure!(
            options.build.sequence_source == SequenceInputKind::InputsEmbeds
                && options.build.cache_dtype == DataType::Float32,
            "windowed CPU image requests require an InputsEmbeds decoder and Float32 append KV"
        );
        let vision = clip::resolve_windowed(
            &projector.index().index,
            clip::BuildOptions {
                max_layers: options.build.max_layers,
                max_tensors: options.build.max_tensors,
                max_nodes: options.build.max_nodes,
                max_inline_bytes: options.build.max_inline_bytes,
            },
            MAX_IMAGE_PIXELS,
        )
        .context("resolve the admitted windowed image projector")?;
        let built = gguf::build_mrope_with_logits_indices(decoder, options.build, LOGITS_INDEX)
            .context("build the opt-in MRoPE image decoder")?;
        let budget = NonZeroUsize::new(built.max_sequence_length)
            .context("windowed image decoder must declare a positive physical context")?;
        let width = built.input_embedding.logical_shape[1];
        let limits = Limits {
            max_nodes: options.build.max_nodes,
            max_inline_bytes: options.build.max_inline_bytes,
        };
        let abi = &built.decoder;
        let (Some(kv_inputs), Some(kv_outputs)) = (&abi.kv_inputs, &abi.kv_outputs) else {
            anyhow::bail!("windowed image decoder must declare original append key/value ports");
        };
        ensure!(
            !kv_inputs.is_empty() && kv_inputs.len() == kv_outputs.len(),
            "windowed decoder requires paired original past and present K/V ports"
        );
        let info = built.graph_info()?;
        let mut cache = Vec::new();
        let mut kv_bytes_per_row = 0usize;
        for (input, output) in kv_inputs.iter().zip(kv_outputs) {
            let port = info
                .inputs
                .iter()
                .find(|port| &port.name == input)
                .with_context(|| {
                    format!("windowed decoder declares missing past port {input:?}")
                })?;
            let [None | Some(1), Some(heads), None, Some(width)] = port.dimensions.as_slice()
            else {
                anyhow::bail!(
                    "windowed decoder past {input:?} must have actual [batch, heads, rows, width] dimensions, got {:?}",
                    port.dimensions
                );
            };
            ensure!(
                *heads > 0 && *width > 0 && port.dtype == "float32",
                "windowed decoder past {input:?} requires positive Float32 head geometry"
            );
            let (output, present) = info
                .outputs
                .iter()
                .enumerate()
                .find(|(_, port)| &port.name == output)
                .with_context(|| {
                    format!("windowed decoder declares missing present port {output:?}")
                })?;
            ensure!(
                matches!(present.dimensions.as_slice(),
                    [None | Some(1), Some(present_heads), None, Some(present_width)]
                    if present_heads == heads && present_width == width)
                    && present.dtype == port.dtype,
                "windowed decoder present {:?} has {} {:?}; expected Float32 [batch=1, {heads}, dynamic rows, {width}] matching {input:?}",
                present.name,
                present.dtype,
                present.dimensions,
            );
            kv_bytes_per_row = heads
                .checked_mul(*width)
                .and_then(|elements| elements.checked_mul(options.build.cache_dtype.byte_size()))
                .and_then(|bytes| kv_bytes_per_row.checked_add(bytes))
                .with_context(|| {
                    format!(
                        "windowed decoder Float32 cache binding {input:?} [{heads} heads, {width} width] makes the total bytes for one KV row exceed addressable memory; use a smaller decoder"
                    )
                })?;
            cache.push(CacheSlot {
                name: input.clone(),
                output,
                heads: *heads,
                width: *width,
                value: Tensor::zeros(DataType::Float32, vec![1, *heads, 0, *width])?,
            });
        }
        let embedding = EmbeddingTask.build(
            &EmbeddingAssembler::new(
                Parameter::new(built.input_embedding),
                SequenceAssembly::InsertDynamicFeatures,
            )?,
            limits,
        )?;
        let weights = decoder.keyed_files();
        let embeddings = cpu_session(embedding.graph, weights.clone(), &cpu, options.load_limits)
            .context("load the windowed image embedding splice")?;
        let decoder = cpu_session(built.graph, weights, &cpu, options.load_limits)
            .context("load the windowed image decoder")?;
        Ok(Self {
            vision,
            vision_weights: projector.keyed_files(),
            embeddings,
            decoder,
            cache,
            kv_bytes_per_row,
            cpu,
            options,
            budget,
            width,
            input_vocab: built.input_vocab,
            output_vocab: built.output_vocab,
            cursor: MropeCursor::default(),
        })
    }

    pub fn cursor(&self) -> MropeCursor {
        self.cursor
    }

    /// Prefill one still image between pretokenized text chunks. Include the
    /// actual model start/end image delimiters in `ids` immediately before
    /// and after `insert_at`. This API never scans for or replaces a sentinel.
    pub fn prefill_image(
        &mut self,
        ids: &[i64],
        insert_at: usize,
        encoded: &[u8],
    ) -> anyhow::Result<WindowedImageOutput> {
        ensure!(
            self.cursor.kv_rows() == 0,
            "windowed image prefill is only allowed on a new sequence; continue with text or start a new session"
        );
        ensure!(
            (1..ids.len()).contains(&insert_at),
            "image insertion boundary {insert_at} must leave text before and after the image within {} lexical rows; include the model's actual media delimiters",
            ids.len()
        );
        self.validate_ids(ids)?;
        let byte_budget = self
            .options
            .max_encoded_bytes
            .min(NonZeroUsize::new(MAX_ENCODED_MEDIA_BYTES).expect("positive media byte ceiling"));
        let (min, max) = self.vision.pixel_area();
        let image = PlannedEncodedImage::for_pixel_area_resize(
            encoded,
            byte_budget,
            self.vision.patch_size(),
            self.vision.spatial_merge(),
            min,
            max,
        )
        .context("plan the encoded still image before decoding")?;
        let grid = image.grid();
        let positions = self.cursor.append(
            &[
                MropeSpan::Text(NonZeroUsize::new(insert_at).expect("checked nonempty prefix")),
                MropeSpan::StillImage(grid),
                MropeSpan::Text(
                    NonZeroUsize::new(ids.len() - insert_at).expect("checked nonempty suffix"),
                ),
            ],
            self.budget,
        )?;
        self.admit_kv_peak(positions.continuation())?;
        let (width, height) = grid.pixel_dimensions();
        let projector = self
            .vision
            .build_for_pixels((width as usize, height as usize))
            .context("admit exact image rectangle before decoding pixels")?;
        let rows = grid.merged_feature_count();
        ensure!(
            projector.patch_rows == rows && projector.projected_width == self.width,
            "windowed projector emits [{}, {}] but the admitted image grid and decoder require [{rows}, {}]; use the matching companion",
            projector.patch_rows,
            projector.projected_width,
            self.width
        );
        let interpolation = match self.vision.interpolation {
            ImageInterpolation::PillowBicubic => Interpolation::PillowBicubic,
        };
        let (shape, pixel_values) = image.into_nchw(
            interpolation,
            &Normalization::MeanStd {
                mean: self.vision.mean,
                std: self.vision.std,
            },
        )?;
        let pixels = Tensor::from_f32(&shape, &pixel_values)?;
        drop(pixel_values);
        let mut vision = cpu_session(
            projector.artifact.graph,
            self.vision_weights.clone(),
            &self.cpu,
            self.options.load_limits,
        )
        .context("load the exact-rectangle CPU projector")?;
        let features = run_one(&mut vision, &[("pixel_values", &pixels)], "image_features")?;
        ensure!(
            features.dtype == DataType::Float32 && features.shape == [rows, self.width],
            "windowed projector returned {:?} {:?}; the admitted image grid requires Float32 [{rows}, {}]",
            features.dtype,
            features.shape,
            self.width
        );
        drop(pixels);
        drop(vision);
        self.run_append(ids, insert_at, &features, rows, positions)
    }

    /// Append pretokenized text to the successful image sequence.
    pub fn append_text(&mut self, ids: &[i64]) -> anyhow::Result<WindowedImageOutput> {
        ensure!(
            self.cursor.kv_rows() > 0,
            "prefill one still image before appending text"
        );
        self.validate_ids(ids)?;
        let count = NonZeroUsize::new(ids.len())
            .context("text continuation needs at least one lexical token")?;
        let positions = self.cursor.append(&[MropeSpan::Text(count)], self.budget)?;
        self.admit_kv_peak(positions.continuation())?;
        let empty = Tensor::zeros(DataType::Float32, vec![0, self.width])?;
        self.run_append(ids, 0, &empty, 0, positions)
    }

    fn admit_kv_peak(&self, next: MropeCursor) -> anyhow::Result<()> {
        let past_rows = self.cursor.kv_rows();
        let next_rows = next.kv_rows();
        let limit = self.options.max_peak_kv_bytes;
        // The committed cache stays live until all replacement outputs pass validation.
        let requested = past_rows
            .checked_add(next_rows)
            .and_then(|rows| rows.checked_mul(self.kv_bytes_per_row))
            .with_context(|| {
                format!(
                    "windowed CPU cache peak for {past_rows} committed and {next_rows} replacement KV rows at {} bytes per row exceeds addressable memory and the {limit}-byte Host KV limit; shorten the request",
                    self.kv_bytes_per_row
                )
            })?;
        ensure!(
            requested <= limit.get(),
            "windowed CPU cache peak requests {requested} bytes for {past_rows} committed and {next_rows} replacement KV rows, exceeding the {limit}-byte Host KV limit; shorten the text or use a smaller image"
        );
        Ok(())
    }

    fn validate_ids(&self, ids: &[i64]) -> anyhow::Result<()> {
        let past = self.cursor.kv_rows();
        ensure!(
            ids.len() <= self.budget.get() - past,
            "{} lexical rows with {past} cached rows exceed the {}-row physical context; use less text",
            ids.len(),
            self.budget
        );
        for (index, &id) in ids.iter().enumerate() {
            ensure!(
                usize::try_from(id).is_ok_and(|id| id < self.input_vocab),
                "lexical token {index} has ID {id} outside the decoder's {}-row embedding table; use the model tokenizer without virtual media sentinels",
                self.input_vocab
            );
        }
        Ok(())
    }

    fn run_append(
        &mut self,
        ids: &[i64],
        insert_at: usize,
        features: &Tensor,
        image_feature_rows: usize,
        positions: MropePositions,
    ) -> anyhow::Result<WindowedImageOutput> {
        let ids = Tensor::from_i64(&[1, ids.len()], ids)?;
        let offset = Tensor::from_i64(&[1], &[i64::try_from(self.cursor.kv_rows())?])?;
        let iteration = Tensor::from_i64(&[1], &[i64::from(image_feature_rows == 0)])?;
        let boundary = Tensor::from_i64(&[1], &[i64::try_from(insert_at)?])?;
        // The splice task also exposes linear positions for ordinary workflows.
        // Only use its embeddings; this decoder takes the admitted MRoPE tape.
        let embeds = run_one(
            &mut self.embeddings,
            &[
                ("token_ids", &ids),
                ("position_offset", &offset),
                ("iteration", &iteration),
                ("features", features),
                ("insert_at", &boundary),
            ],
            "inputs_embeds",
        )?;
        let rows = positions.shape()[2];
        ensure!(
            embeds.dtype == DataType::Float32 && embeds.shape == [1, rows, self.width],
            "windowed image splice returned {:?} {:?}; the admitted MRoPE spans require Float32 [1, {rows}, {}]",
            embeds.dtype,
            embeds.shape,
            self.width
        );
        let ids = Tensor::from_i64(&positions.shape(), positions.ids())?;
        let last = Tensor::from_i64(&[1], &[i64::try_from(rows - 1)?])?;
        let logits_index = output_index(&self.decoder, "logits")?;
        let mut inputs = vec![
            ("inputs_embeds", &embeds),
            ("position_ids", &ids),
            (LOGITS_INDEX, &last),
        ];
        inputs.extend(
            self.cache
                .iter()
                .map(|slot| (slot.name.as_str(), &slot.value)),
        );
        let mut outputs: Vec<_> = self
            .decoder
            .run(&inputs)
            .context("run the windowed CPU image decoder append")?
            .into_iter()
            .map(Some)
            .collect();
        let logits = take_output(&mut outputs, logits_index, "logits")?;
        ensure!(
            logits.dtype == DataType::Float32 && logits.shape == [1, 1, self.output_vocab],
            "windowed image decoder returned {:?} {:?} logits; expected Float32 [1, 1, {}]",
            logits.dtype,
            logits.shape,
            self.output_vocab
        );
        let cursor = positions.continuation();
        let mut next = Vec::with_capacity(self.cache.len());
        for slot in &self.cache {
            let value = take_output(&mut outputs, slot.output, &slot.name)?;
            let expected = [1, slot.heads, cursor.kv_rows(), slot.width];
            ensure!(
                value.dtype == DataType::Float32 && value.shape == expected,
                "windowed decoder cache for {:?} returned {:?} {:?}; expected Float32 {expected:?} at the committed physical row count",
                slot.name,
                value.dtype,
                value.shape
            );
            next.push(value);
        }
        // Append graphs return new present tensors. Publish them and the
        // matching cursor only after every output shape has been validated.
        for (slot, value) in self.cache.iter_mut().zip(next) {
            slot.value = value;
        }
        self.cursor = cursor;
        Ok(WindowedImageOutput {
            logits,
            cursor,
            image_feature_rows,
        })
    }
}

fn cpu_session(
    graph: nxrt_ir::Graph,
    weights: Vec<KeyedWeightFile>,
    cpu: &Arc<CpuExecutionProvider>,
    limits: OnnxLoadLimits,
) -> anyhow::Result<InferenceSession> {
    let mut builder = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, weights)
        .load_limits(limits)
        .device(DevicePreference::Cpu)
        .cpu_fallback_provider(cpu.clone())
        .execution_provider(cpu.clone())
        .option("optimization", "none");
    if let Some(domain) = cpu.resource_domain() {
        builder =
            builder.execution_resources(Arc::new(ExecutionResources::new(domain.clone(), vec![])?));
    }
    Ok(builder.build()?)
}

fn output_index(session: &InferenceSession, name: &str) -> anyhow::Result<usize> {
    session
        .outputs()
        .iter()
        .position(|port| port.name == name)
        .with_context(|| format!("windowed image task lost required output {name:?}"))
}

fn run_one(
    session: &mut InferenceSession,
    inputs: &[(&str, &Tensor)],
    output: &str,
) -> anyhow::Result<Tensor> {
    let index = output_index(session, output)?;
    session
        .run(inputs)
        .with_context(|| format!("run windowed image task producing {output:?}"))?
        .into_iter()
        .nth(index)
        .with_context(|| format!("windowed image task did not return {output:?}"))
}

fn take_output(outputs: &mut [Option<Tensor>], index: usize, name: &str) -> anyhow::Result<Tensor> {
    outputs
        .get_mut(index)
        .and_then(Option::take)
        .with_context(|| format!("windowed image decoder did not return output for {name:?}"))
}
