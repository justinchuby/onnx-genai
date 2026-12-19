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
use nxrt_loader::{AdmittedGgufGroup, GgufMetadataValue, KeyedWeightFile, OnnxLoadLimits};
use nxrt_metadata::{SequenceInputKind, TokenizerArtifactFormat};
use nxrt_mobius::{
    builder::{Limits, Parameter},
    gguf::{
        self, BuildOptions,
        clip::{self, ImageInterpolation, ResolvedWindowedVision},
    },
    models::embedding::{EmbeddingAssembler, EmbeddingTask, SequenceAssembly},
};
use nxrt_model_io::{
    ChatMessage, ChatTemplate, TemplateContent, TemplateContentPart, TemplateLimits,
    TokenizationOptions, TokenizerAsset, tokenizer_asset::PreparedGgufTokenizer,
};
use nxrt_preprocess::image::{Interpolation, MAX_IMAGE_PIXELS, Normalization, PlannedEncodedImage};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{
    borrow::Cow,
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
};

const LOGITS_INDEX: &str = "logits_indices";

#[derive(Clone, Copy)]
pub(crate) struct ImagePromptTokens {
    start: i64,
    placeholder: i64,
    end: i64,
}

impl ImagePromptTokens {
    pub(crate) fn from_decoder(
        decoder: &AdmittedGgufGroup<'_>,
        model: &PreparedGgufTokenizer,
    ) -> anyhow::Result<Self> {
        let Some(GgufMetadataValue::String(template)) = decoder
            .index()
            .index
            .metadata
            .get("tokenizer.chat_template")
        else {
            anyhow::bail!(
                "windowed image requests require decoder-owned tokenizer.chat_template to declare the image boundary; use a decoder with its original typed image template"
            );
        };
        Self::resolve(template, model)
            .context("bind decoder-owned image prompt roles to its admitted tokenizer")
    }

    fn resolve(template: &str, model: &PreparedGgufTokenizer) -> anyhow::Result<Self> {
        const LEFT: &str = "NXRT_IMAGE_PROBE_LEFT";
        const RIGHT: &str = "NXRT_IMAGE_PROBE_RIGHT";
        const LIMITS: TemplateLimits = TemplateLimits {
            max_output_bytes: NonZeroUsize::new(4096).unwrap(),
            max_operations: NonZeroU64::new(100_000).unwrap(),
        };
        fn split(output: &str) -> anyhow::Result<(&str, &str, &str)> {
            ensure!(
                output.matches(LEFT).count() == 1 && output.matches(RIGHT).count() == 1,
                "decoder tokenizer.chat_template must preserve both image probe text anchors exactly once"
            );
            let (prefix, rest) = output.split_once(LEFT).expect("checked left anchor");
            let (middle, suffix) = rest.split_once(RIGHT).context(
                "decoder tokenizer.chat_template reordered the image probe text anchors",
            )?;
            Ok((prefix, middle, suffix))
        }
        let tokenizer = &model.tokenizer;
        let facts = &model.facts;
        let template = ChatTemplate::from_source_with_special_tokens(
            template,
            facts
                .bos_token_id
                .and_then(|id| tokenizer.inner().id_to_token(id)),
            model
                .primary_eos_token_id
                .and_then(|id| tokenizer.inner().id_to_token(id)),
        );
        let render = |image| {
            let parts = vec![
                TemplateContentPart::Text { text: LEFT.into() },
                if image {
                    TemplateContentPart::Image
                } else {
                    TemplateContentPart::Text {
                        text: String::new(),
                    }
                },
                TemplateContentPart::Text { text: RIGHT.into() },
            ];
            let mut message = ChatMessage::new("user", "");
            message.content = TemplateContent::Parts(parts);
            template.render_with_limited_kwargs(
                &[message],
                None,
                true,
                None,
                &Default::default(),
                LIMITS,
            )
        };
        let control = render(false).context("render embedded decoder template without an image")?;
        let image =
            render(true).context("render embedded decoder template with one typed image")?;
        let (before, empty, after) = split(&control)?;
        let (image_before, middle, image_after) = split(&image)?;
        ensure!(
            empty.is_empty() && before == image_before && after == image_after,
            "decoder tokenizer.chat_template must insert one span only for a typed image, not the empty text control, without changing surrounding text"
        );
        let encode = |text| {
            tokenizer.encode_with_options(
                text,
                TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
        };
        let tokens = encode(middle)?;
        let &[start, placeholder, end] = tokens.as_slice() else {
            anyhow::bail!(
                "decoder tokenizer.chat_template must render an image opener, placeholder and closer as three tokens; rendered {} tokens at the image boundary",
                tokens.len()
            );
        };
        ensure!(
            start != placeholder
                && placeholder != end
                && start != end
                && facts
                    .image_token_id
                    .is_none_or(|declared| declared == placeholder),
            "decoder tokenizer.chat_template has conflicting image roles: opener {start}, placeholder {placeholder}, closer {end}, tokenizer image token {:?}; require three distinct tokens and a matching declared placeholder",
            facts.image_token_id
        );
        let mut spellings = String::new();
        for id in [start, placeholder, end] {
            ensure!(
                !facts.eos_token_id.contains(&id)
                    && [
                        facts.bos_token_id,
                        facts.eot_token_id,
                        facts.sep_token_id,
                        facts.pad_token_id,
                        facts.decoder_start_token_id,
                        facts.audio_token_id,
                        facts.video_token_id,
                    ]
                    .into_iter()
                    .all(|reserved| reserved != Some(id)),
                "decoder tokenizer.chat_template image token ID {id} collides with a different decoder token role"
            );
            let spelling = tokenizer.inner().id_to_token(id)
                .with_context(|| format!("decoder tokenizer.chat_template image token ID {id} is not in the decoder tokenizer"))?;
            ensure!(
                tokenizer.inner().is_special_token(&spelling),
                "decoder tokenizer.chat_template image token ID {id} ({spelling:?}) must be an original special token"
            );
            spellings.push_str(&spelling);
        }
        ensure!(
            middle == spellings,
            "decoder tokenizer.chat_template must render the three literal special tokens without normalization"
        );
        let control_ids = encode(&control).context("tokenize the complete empty text probe")?;
        if let Some(id) = control_ids.iter().find(|id| tokens.contains(id)) {
            anyhow::bail!(
                "decoder tokenizer.chat_template emitted reserved image token ID {id} in the empty text control; keep image tokens inside the typed image slot"
            );
        }
        let image_ids = encode(&image).context("tokenize the complete typed image probe")?;
        let boundary = image_before.len() + LEFT.len();
        let left = encode(&image[..boundary])?;
        let right = encode(&image[boundary + middle.len()..])?;
        // The text control has no special-token split point, so its ordinary
        // text can merge across the empty slot. Only the image render must split here.
        ensure!(
            image_ids
                .iter()
                .eq(left.iter().chain(&tokens).chain(&right))
                && !left.iter().chain(&right).any(|id| tokens.contains(id)),
            "decoder tokenizer.chat_template must tokenize as one contiguous image token triple at the proven boundary with no other reserved image tokens"
        );
        Ok(Self {
            start: i64::from(start),
            placeholder: i64::from(placeholder),
            end: i64::from(end),
        })
    }

    fn contains(self, id: i64) -> bool {
        [self.start, self.placeholder, self.end].contains(&id)
    }

    fn check_span(self, before: &[i64], after: &[i64]) -> anyhow::Result<()> {
        ensure!(
            before.last() == Some(&self.start)
                && after.first() == Some(&self.end)
                && before[..before.len() - 1]
                    .iter()
                    .chain(&after[1..])
                    .all(|&id| !self.contains(id)),
            "image boundary at lexical row {} requires exactly one start/end pair (IDs {} and {}) immediately around the feature insertion; remove the image placeholder and any extra image tokens",
            before.len(),
            self.start,
            self.end
        );
        Ok(())
    }
}

/// A delimiter-checked lexical prompt, admitted for at least one feature row.
pub struct PreparedWindowedChatPrompt {
    model: Arc<crate::PreparedModel>,
    tokens: Vec<crate::TokenId>,
    insert_at: usize,
    max_prompt_rows: usize,
}

impl PreparedWindowedChatPrompt {
    /// Lexical IDs with the image placeholder removed, retaining both flanks.
    pub fn token_ids(&self) -> &[crate::TokenId] {
        &self.tokens
    }

    /// Bind the exact encoded bytes and admit the complete image-expanded prompt.
    pub fn bind_image(self, bytes: Vec<u8>) -> anyhow::Result<PreparedWindowedChatImage> {
        let worker = self.model.windowed_image_worker().context(
            "validated windowed chat prompt lost its prepared CPU worker; reload the model",
        )?;
        let image = worker.preparation.plan_image(Cow::Owned(bytes))?;
        let prompt_rows = self
            .tokens
            .len()
            .checked_add(image.grid().merged_feature_count())
            .context(
                "windowed chat image prompt exceeds the addressable row count; shorten the prompt",
            )?;
        let limit = self.max_prompt_rows;
        ensure!(
            prompt_rows <= limit,
            "windowed chat image needs {prompt_rows} prompt positions including image features, above its {limit}-position budget; shorten the prompt or use a smaller image"
        );
        Ok(PreparedWindowedChatImage {
            model: self.model,
            tokens: self.tokens,
            input: (self.insert_at, image),
            prompt_rows,
        })
    }
}

/// An image and its delimiter-checked lexical prompt bound to a prepared CPU
/// worker. The worker alone derives positions and admits retained decoder state.
pub struct PreparedWindowedChatImage {
    pub(crate) model: Arc<crate::PreparedModel>,
    pub(crate) tokens: Vec<crate::TokenId>,
    pub(crate) input: (usize, PlannedEncodedImage<'static>),
    prompt_rows: usize,
}

impl PreparedWindowedChatImage {
    /// Exact prefill length including all projected image features.
    pub fn prompt_rows(&self) -> usize {
        self.prompt_rows
    }
}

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

/// One encoded still image at a pretokenized decoder boundary.
pub struct WindowedImageInput<'a> {
    pub encoded: &'a [u8],
    pub insert_at: usize,
}

/// The request does not fit the configured windowed-image KV ceiling.
#[derive(Debug, thiserror::Error)]
#[error(
    "windowed image worker cache peak requests {requested} bytes including {retained_host_bytes} retained Host rollback bytes, exceeding its {limit}-byte {tier:?} KV limit; shorten the prompt or output, or use a smaller image"
)]
pub struct WindowedImageKvLimitExceeded {
    requested: u64,
    retained_host_bytes: u64,
    limit: NonZeroUsize,
    tier: nxrt_memory_api::Tier,
}

pub(crate) struct WindowedImageWorker {
    preparation: WindowedImagePreparation,
    kv_tier: nxrt_memory_api::Tier,
    weights: Vec<KeyedWeightFile>,
    width: usize,
    load_limits: OnnxLoadLimits,
}

/// Only worker admission can construct the complete derived invocation. No
/// public workflow request can override the feature, tape or seed bindings.
pub(crate) struct BoundWindowedTurn<'a> {
    request: crate::PipelineGenerateRequest,
    prompt_rows: usize,
    features: WindowedTurnFeatures<'a>,
}

/// Retains the exact header-planned bytes until the Native turn is admitted.
pub(crate) struct WindowedTurnFeatures<'a>(Option<PlannedEncodedImage<'a>>);

impl WindowedTurnFeatures<'_> {
    pub(crate) fn has_image(&self) -> bool {
        self.0.is_some()
    }
}

impl<'a> BoundWindowedTurn<'a> {
    pub(crate) fn into_parts(
        self,
    ) -> (
        crate::PipelineGenerateRequest,
        usize,
        WindowedTurnFeatures<'a>,
    ) {
        (self.request, self.prompt_rows, self.features)
    }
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
    preparation: WindowedImagePreparation,
    vision_weights: Vec<KeyedWeightFile>,
    embeddings: InferenceSession,
    decoder: InferenceSession,
    cache: Vec<CacheSlot>,
    cpu: Arc<CpuExecutionProvider>,
    load_limits: OnnxLoadLimits,
    width: usize,
    output_vocab: usize,
    cursor: MropeCursor,
}

struct WindowedImagePreparation {
    vision: ResolvedWindowedVision,
    delimiters: ImagePromptTokens,
    max_encoded_bytes: NonZeroUsize,
    max_peak_kv_bytes: NonZeroUsize,
    budget: NonZeroUsize,
    input_vocab: usize,
    kv_bytes_per_row: usize,
}

struct CachePort {
    name: String,
    output: usize,
    heads: usize,
    width: usize,
}

struct CacheSlot {
    port: CachePort,
    value: Tensor,
}

impl WindowedImageSession {
    /// The admitted decoder must own an embedded chat template that proves
    /// one typed image slot. Companion files cannot override its image roles.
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
        let vision = resolve_vision(projector, options.build)?;
        let index = decoder.index();
        let source = &decoder.sources()[index.source_order[0]];
        let asset = TokenizerAsset {
            path: source.source().path().to_path_buf(),
            format: if index
                .index
                .metadata
                .contains_key("tokenizer.huggingface.json")
            {
                TokenizerArtifactFormat::GgufHuggingFaceJson
            } else {
                TokenizerArtifactFormat::GgufVocabulary
            },
        };
        let delimiters =
            ImagePromptTokens::from_decoder(decoder, &asset.load_from_gguf_source(source)?)?;
        let built = gguf::build_mrope_with_logits_indices(decoder, options.build, LOGITS_INDEX)
            .context("build the opt-in MRoPE image decoder")?;
        let (preparation, ports) =
            WindowedImagePreparation::new(vision, delimiters, options, &built)?;
        let cache = ports
            .into_iter()
            .map(|port| {
                let value = Tensor::zeros(DataType::Float32, vec![1, port.heads, 0, port.width])?;
                Ok(CacheSlot { port, value })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let width = built.input_embedding.logical_shape[1];
        let limits = Limits {
            max_nodes: options.build.max_nodes,
            max_inline_bytes: options.build.max_inline_bytes,
        };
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
            preparation,
            vision_weights: projector.keyed_files(),
            embeddings,
            decoder,
            cache,
            cpu,
            load_limits: options.load_limits,
            width,
            output_vocab: built.output_vocab,
            cursor: MropeCursor::default(),
        })
    }
}

fn resolve_vision(
    projector: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
) -> anyhow::Result<ResolvedWindowedVision> {
    clip::resolve_windowed(
        &projector.index().index,
        clip::BuildOptions {
            max_layers: options.max_layers,
            max_tensors: options.max_tensors,
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        MAX_IMAGE_PIXELS,
    )
    .context("resolve the admitted windowed image projector")
}

impl WindowedImagePreparation {
    fn new(
        vision: ResolvedWindowedVision,
        delimiters: ImagePromptTokens,
        options: WindowedImageOptions,
        built: &gguf::BuiltModel,
    ) -> anyhow::Result<(Self, Vec<CachePort>)> {
        ensure!(
            [delimiters.start, delimiters.placeholder, delimiters.end]
                .into_iter()
                .all(|id| { usize::try_from(id).is_ok_and(|id| id < built.input_vocab) }),
            "image opener, placeholder and closer IDs {}, {} and {} must fit the decoder's {}-row embedding table; use the original matching GGUF tokenizer",
            delimiters.start,
            delimiters.placeholder,
            delimiters.end,
            built.input_vocab
        );
        let budget = NonZeroUsize::new(built.max_sequence_length)
            .context("windowed image decoder must declare a positive physical context")?;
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
            cache.push(CachePort {
                name: input.clone(),
                output,
                heads: *heads,
                width: *width,
            });
        }
        Ok((
            Self {
                vision,
                delimiters,
                max_encoded_bytes: options.max_encoded_bytes,
                max_peak_kv_bytes: options.max_peak_kv_bytes,
                budget,
                input_vocab: built.input_vocab,
                kv_bytes_per_row,
            },
            cache,
        ))
    }
}

impl WindowedImageWorker {
    pub(crate) fn kv_tier(&self) -> nxrt_memory_api::Tier {
        self.kv_tier
    }

    pub(crate) fn max_peak_kv_bytes(&self) -> NonZeroUsize {
        self.preparation.max_peak_kv_bytes
    }

    pub(crate) fn new(
        projector: &AdmittedGgufGroup<'_>,
        options: WindowedImageOptions,
        kv_tier: nxrt_memory_api::Tier,
        delimiters: ImagePromptTokens,
        built: &gguf::BuiltModel,
    ) -> anyhow::Result<Self> {
        let vision = resolve_vision(projector, options.build)?;
        let (preparation, _) = WindowedImagePreparation::new(vision, delimiters, options, built)?;
        Ok(Self {
            preparation,
            kv_tier,
            weights: projector.keyed_files(),
            width: built.input_embedding.logical_shape[1],
            load_limits: options.load_limits,
        })
    }

    pub(crate) fn prepare_chat_prompt(
        &self,
        model: Arc<crate::PreparedModel>,
        mut tokens: Vec<crate::TokenId>,
        control_tokens: &[crate::TokenId],
        max_prompt_rows: usize,
    ) -> anyhow::Result<PreparedWindowedChatPrompt> {
        let roles = self.preparation.delimiters;
        ensure!(
            control_tokens
                .iter()
                .all(|&id| !roles.contains(i64::from(id))),
            "windowed chat text control contains reserved image tokens; remove literal image markers from the conversation"
        );
        let mut reserved = tokens
            .iter()
            .copied()
            .map(i64::from)
            .enumerate()
            .filter(|&(_, id)| roles.contains(id));
        let Some((start, _)) = reserved.next().filter(|&(_, id)| id == roles.start) else {
            anyhow::bail!(
                "windowed chat template did not emit the decoder's image opener; render one typed image with the original chat template"
            );
        };
        let insert_at = start + 1;
        ensure!(
            reserved.next() == Some((insert_at, roles.placeholder))
                && reserved.next() == Some((insert_at + 1, roles.end))
                && reserved.next().is_none(),
            "windowed chat template must emit exactly one contiguous image opener, placeholder and closer; remove literal image markers and use one typed image"
        );
        tokens.remove(insert_at);
        let limit = max_prompt_rows.min(self.preparation.budget.get());
        ensure!(
            tokens.len() < limit,
            "windowed chat image needs at least {} prompt positions including one image feature, above its {limit}-position budget; shorten the prompt or output budget",
            tokens.len().saturating_add(1),
        );
        Ok(PreparedWindowedChatPrompt {
            model,
            tokens,
            insert_at,
            max_prompt_rows: limit,
        })
    }

    pub(crate) fn plan_image<'a>(
        &self,
        input: WindowedImageInput<'a>,
    ) -> anyhow::Result<(usize, PlannedEncodedImage<'a>)> {
        Ok((
            input.insert_at,
            self.preparation.plan_image(Cow::Borrowed(input.encoded))?,
        ))
    }

    pub(crate) fn plan<'a>(
        &self,
        tokens: Vec<crate::TokenId>,
        mut options: crate::GenerateOptions,
        image: Option<(usize, PlannedEncodedImage<'a>)>,
        retained_host_bytes: u64,
        control: Option<crate::GenerationControl>,
    ) -> anyhow::Result<BoundWindowedTurn<'a>> {
        use nxrt_model_io::Value;
        let context = match options.max_context {
            Some(requested) => NonZeroUsize::new(requested)
                .context("windowed worker needs a positive physical context")?
                .min(self.preparation.budget),
            None => self.preparation.budget,
        };
        let ids = tokens.iter().copied().map(i64::from).collect::<Vec<_>>();
        let output_cap = |rows: usize| {
            let available = context.get().checked_sub(rows).filter(|&n| n != 0).ok_or(
                crate::ContextLimitError::ExceededPrompt {
                    maximum: context.get(),
                    prompt_tokens: rows,
                },
            )?;
            Ok::<_, anyhow::Error>(available.min(options.max_new_tokens))
        };
        let admit = |rows| {
            let outputs = output_cap(rows)?;
            // The final selected token is not forwarded. A later append holds
            // the preceding media cache while producing its replacement, plus
            // the prior turn's committed rollback payload throughout.
            let final_rows = rows + outputs.saturating_sub(1);
            i64::try_from(final_rows)
                .context("windowed worker continuation exceeds the INT64 position range")?;
            let live_rows = if final_rows == rows {
                Some(rows)
            } else {
                final_rows.checked_add(final_rows - 1)
            };
            let running = live_rows.and_then(|rows| rows.checked_mul(self.preparation.kv_bytes_per_row))
                .and_then(|bytes| u64::try_from(bytes).ok())
                .and_then(|bytes| bytes.checked_add(retained_host_bytes))
                .context("windowed CPU worker KV payload exceeds the addressable Host limit; use fewer output tokens or a smaller image")?;
            // Independent turn capture may copy the prior state before reset.
            let capture = retained_host_bytes.checked_mul(2)
                .context("windowed CPU worker Host rollback capture exceeds the addressable memory limit; reset the prior sequence")?;
            let requested = running.max(capture);
            let limit = self.preparation.max_peak_kv_bytes;
            if requested > limit.get() as u64 {
                return Err(WindowedImageKvLimitExceeded {
                    requested,
                    retained_host_bytes,
                    limit,
                    tier: self.kv_tier,
                }
                .into());
            }
            Ok(())
        };
        let (positions, image, insertion) = if let Some((insert_at, image)) = image {
            let positions = self
                .preparation
                .plan_positions(&ids, insert_at, &image, context, admit)?;
            (positions, Some(image), insert_at)
        } else {
            self.preparation.validate_ids(&ids, 0)?;
            ensure!(
                ids.iter()
                    .all(|&id| !self.preparation.delimiters.contains(id)),
                "windowed CPU worker text request contains reserved image tokens; pass one encoded image through the explicit image input or remove the tokens"
            );
            let count =
                NonZeroUsize::new(ids.len()).context("windowed worker needs a nonempty prompt")?;
            let positions = MropeCursor::default().append_with_admission(
                &[MropeSpan::Text(count)],
                context,
                admit,
            )?;
            (positions, None, 0)
        };
        let prompt_rows = positions.shape()[2];
        options.max_new_tokens = output_cap(prompt_rows)?;
        options.max_context = Some(context.get());
        positions.admit_prefill(
            ids.len(),
            image
                .as_ref()
                .map_or(0, |image| image.grid().merged_feature_count()),
            options.max_new_tokens,
            context,
        )?;
        let mut request = crate::PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(tokens),
            options,
        })
        .with_input(
            "image.insert_at",
            Value::from_slice_i64(&[i64::try_from(insertion)?], &[1])?,
        )
        .with_input(
            "image.positions",
            Value::from_slice_i64(positions.ids(), &[3, 1, i64::try_from(prompt_rows)?])?,
        )
        .with_input(
            "image.initial_rotary",
            Value::from_slice_i64(&[positions.continuation().next_rotary_position()], &[1])?,
        );
        request.generation_control = control;
        Ok(BoundWindowedTurn {
            request,
            prompt_rows,
            features: WindowedTurnFeatures(image),
        })
    }

    pub(crate) fn project(
        &self,
        planned: WindowedTurnFeatures<'_>,
        cpu: impl FnOnce() -> anyhow::Result<Arc<CpuExecutionProvider>>,
    ) -> anyhow::Result<nxrt_model_io::Value> {
        let features = if let Some(image) = planned.0 {
            let cpu = cpu()?;
            WindowedImagePreparation::project_windowed_image(
                &self.preparation.vision,
                &self.weights,
                self.load_limits,
                &cpu,
                image,
                self.width,
            )?
        } else {
            Tensor::zeros(DataType::Float32, vec![0, self.width])?
        };
        crate::pipeline::native_tensor_to_value("windowed_vision", "image_features", features)
    }
}

impl WindowedImageSession {
    pub fn cursor(&self) -> MropeCursor {
        self.cursor
    }

    /// Prefill one still image between pretokenized text chunks. Include the
    /// actual model start/end image delimiters in `ids` immediately before
    /// and after `insert_at`. This API validates that boundary, never searches
    /// for an insertion point or attests how the caller rendered the prompt.
    pub fn prefill_image(
        &mut self,
        ids: &[i64],
        insert_at: usize,
        encoded: &[u8],
    ) -> anyhow::Result<WindowedImageOutput> {
        let retained_rows = self.cursor.kv_rows();
        ensure!(
            retained_rows == 0,
            "windowed image prefill is only allowed on a new sequence; continue with text or start a new session"
        );
        let image = self.preparation.plan_image(Cow::Borrowed(encoded))?;
        let positions = self.preparation.plan_positions(
            ids,
            insert_at,
            &image,
            self.preparation.budget,
            |rows| self.preparation.admit_kv_peak(retained_rows, rows),
        )?;
        let features = WindowedImagePreparation::project_windowed_image(
            &self.preparation.vision,
            &self.vision_weights,
            self.load_limits,
            &self.cpu,
            image,
            self.width,
        )?;
        let rows = features.shape[0];
        positions.admit_prefill(ids.len(), features.shape[0], 0, self.preparation.budget)?;
        self.run_append(ids, insert_at, &features, rows, positions)
    }

    /// Append pretokenized text to the successful image sequence.
    pub fn append_text(&mut self, ids: &[i64]) -> anyhow::Result<WindowedImageOutput> {
        ensure!(
            self.cursor.kv_rows() > 0,
            "prefill one still image before appending text"
        );
        let past_rows = self.cursor.kv_rows();
        self.preparation.validate_ids(ids, past_rows)?;
        if let Some((index, id)) = ids
            .iter()
            .enumerate()
            .find(|&(_, &id)| self.preparation.delimiters.contains(id))
        {
            anyhow::bail!(
                "text continuation token {index} contains reserved image token ID {id}; append text without image delimiters or placeholders, or start a new image request"
            );
        }
        let count = NonZeroUsize::new(ids.len())
            .context("text continuation needs at least one lexical token")?;
        let positions = self.cursor.append_with_admission(
            &[MropeSpan::Text(count)],
            self.preparation.budget,
            |rows| self.preparation.admit_kv_peak(past_rows, rows),
        )?;
        let empty = Tensor::zeros(DataType::Float32, vec![0, self.width])?;
        self.run_append(ids, 0, &empty, 0, positions)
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
                .map(|slot| (slot.port.name.as_str(), &slot.value)),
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
            let port = &slot.port;
            let value = take_output(&mut outputs, port.output, &port.name)?;
            let expected = [1, port.heads, cursor.kv_rows(), port.width];
            ensure!(
                value.dtype == DataType::Float32 && value.shape == expected,
                "windowed decoder cache for {:?} returned {:?} {:?}; expected Float32 {expected:?} at the committed physical row count",
                port.name,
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

impl WindowedImagePreparation {
    fn plan_image<'a>(&self, encoded: Cow<'a, [u8]>) -> anyhow::Result<PlannedEncodedImage<'a>> {
        let byte_budget = self
            .max_encoded_bytes
            .min(NonZeroUsize::new(MAX_ENCODED_MEDIA_BYTES).expect("positive media byte ceiling"));
        let (min, max) = self.vision.pixel_area();
        PlannedEncodedImage::for_pixel_area_resize_with_bytes(
            encoded,
            byte_budget,
            self.vision.patch_size(),
            self.vision.spatial_merge(),
            min,
            max,
        )
        .context("plan the encoded still image before decoding")
    }

    fn plan_positions(
        &self,
        ids: &[i64],
        insert_at: usize,
        image: &PlannedEncodedImage<'_>,
        budget: NonZeroUsize,
        admit: impl FnOnce(usize) -> anyhow::Result<()>,
    ) -> anyhow::Result<MropePositions> {
        ensure!(
            (1..ids.len()).contains(&insert_at),
            "image insertion boundary {insert_at} must leave text before and after the image within {} lexical rows; include the model's actual media delimiters",
            ids.len()
        );
        self.validate_ids(ids, 0)?;
        let (before, after) = ids.split_at(insert_at);
        self.delimiters.check_span(before, after)?;
        MropeCursor::default().append_with_admission(
            &[
                MropeSpan::Text(NonZeroUsize::new(before.len()).expect("checked nonempty prefix")),
                MropeSpan::StillImage(image.grid()),
                MropeSpan::Text(NonZeroUsize::new(after.len()).expect("checked nonempty suffix")),
            ],
            budget,
            admit,
        )
    }

    fn project_windowed_image(
        vision: &ResolvedWindowedVision,
        weights: &[KeyedWeightFile],
        load_limits: OnnxLoadLimits,
        cpu: &Arc<CpuExecutionProvider>,
        image: PlannedEncodedImage<'_>,
        width: usize,
    ) -> anyhow::Result<Tensor> {
        let grid = image.grid();
        let (w, h) = grid.pixel_dimensions();
        let projector = vision
            .build_for_pixels((w as usize, h as usize))
            .context("admit exact image rectangle before decoding pixels")?;
        let rows = grid.merged_feature_count();
        ensure!(
            projector.patch_rows == rows && projector.projected_width == width,
            "windowed projector emits [{}, {}] but the admitted image grid and decoder require [{rows}, {width}]; use the matching companion",
            projector.patch_rows,
            projector.projected_width,
        );
        let interpolation = match vision.interpolation {
            ImageInterpolation::PillowBicubic => Interpolation::PillowBicubic,
        };
        let (shape, pixel_values) = image.into_nchw(
            interpolation,
            &Normalization::MeanStd {
                mean: vision.mean,
                std: vision.std,
            },
        )?;
        let pixels = Tensor::from_f32(&shape, &pixel_values)?;
        drop(pixel_values);
        let mut projector =
            cpu_session(projector.artifact.graph, weights.to_vec(), cpu, load_limits)
                .context("load the exact-rectangle CPU projector")?;
        let features = run_one(
            &mut projector,
            &[("pixel_values", &pixels)],
            "image_features",
        )?;
        ensure!(
            features.dtype == DataType::Float32 && features.shape == [rows, width],
            "windowed projector returned {:?} {:?}; the admitted image grid requires Float32 [{rows}, {width}]",
            features.dtype,
            features.shape,
        );
        Ok(features)
    }

    fn admit_kv_peak(&self, retained_rows: usize, replacement_rows: usize) -> anyhow::Result<()> {
        let limit = self.max_peak_kv_bytes;
        // A cold prefill can start at zero while an earlier turn's cache stays live.
        let requested = retained_rows
            .checked_add(replacement_rows)
            .and_then(|rows| rows.checked_mul(self.kv_bytes_per_row))
            .with_context(|| {
                format!(
                    "windowed CPU cache peak for {retained_rows} committed and {replacement_rows} replacement KV rows at {} bytes per row exceeds addressable memory and the {limit}-byte Host KV limit; shorten the request",
                    self.kv_bytes_per_row
                )
            })?;
        ensure!(
            requested <= limit.get(),
            "windowed CPU cache peak requests {requested} bytes for {retained_rows} committed and {replacement_rows} replacement KV rows, exceeding the {limit}-byte Host KV limit; shorten the text or use a smaller image"
        );
        Ok(())
    }

    fn validate_ids(&self, ids: &[i64], past: usize) -> anyhow::Result<()> {
        ensure!(
            past.checked_add(ids.len())
                .is_some_and(|rows| rows <= self.budget.get()),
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
