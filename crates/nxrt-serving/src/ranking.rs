//! Paired reranking with preflight validation and bounded media reuse.
use crate::{RuntimeConfig, media_input::TaskError, registry::ModelHandle};
use nxrt_engine::ranking::{PreparedRerankingPair, RerankingInput};

#[derive(Debug)]
pub struct Item {
    pub text: String,
    pub images: Vec<String>,
}

/// Entries are ordered by descending probability then ascending input index.
#[derive(Debug)]
pub struct Ranking {
    pub ranked: Vec<(usize, f64)>,
    pub prompt_tokens: usize,
}

pub async fn rerank(
    handle: &ModelHandle,
    config: &RuntimeConfig,
    query: &Item,
    documents: &[Item],
    top_n: Option<usize>,
) -> Result<Ranking, TaskError> {
    if documents.is_empty() || documents.len() > config.max_rerank_documents.get() {
        return Err(TaskError::invalid_request(format!(
            "documents/texts must contain 1..={} items; split larger requests or raise --max-rerank-documents",
            config.max_rerank_documents
        )));
    }
    let contract=handle.engine.reranking.as_deref().ok_or_else(||TaskError::invalid_request(format!("model '{}' declares no reranking profile; load a package with a pair-scoring workflow and profiles.<name>.outputs.score",handle.id)))?;
    // Admit all image positions before any remote fetch or engine submission.
    for (index, document) in documents.iter().enumerate() {
        contract
            .admit_images(query.images.len(), document.images.len())
            .map_err(|error| {
                TaskError::invalid_request(format!(
                    "documents[{index}] could not be prepared for reranking: {error}"
                ))
            })?;
    }
    let mut media = crate::media_input::MediaRequest::new(
        config.max_rerank_media_bytes,
        "--max-rerank-media-bytes",
        nxrt_preprocess::audio::AudioDecodeLimits {
            mp4_packet_staging: nxrt_preprocess::audio::Mp4PacketStagingLimit::APPLICATION_POLICY,
            max_decoded_bytes: config.max_decoded_audio_bytes,
        },
    );
    let query_images = media
        .load(
            nxrt_metadata::EncodedMediaKind::Image,
            &query.images,
            "query.image",
        )
        .await?;
    let mut document_images = Vec::with_capacity(documents.len());
    for (index, document) in documents.iter().enumerate() {
        document_images.push(
            media
                .load(
                    nxrt_metadata::EncodedMediaKind::Image,
                    &document.images,
                    &format!("documents[{index}].image"),
                )
                .await?,
        );
    }
    let limit = config
        .max_rerank_input_tokens
        .get()
        .min(handle.model_max_context.unwrap_or(usize::MAX));
    let limit=std::num::NonZeroUsize::new(limit).ok_or_else(||TaskError::internal("reranking resolved a zero input budget; repair model context metadata or server limits"))?;
    // Validate every pair before submitting any model work. Each execution owns
    // one ordinary driver permit, so cancellation never strands queued pairs.
    let pairs = documents
        .iter()
        .enumerate()
        .map(|(index, document)| {
            PreparedRerankingPair::prepare(
                &handle.tokenizer,
                contract,
                RerankingInput {
                    text: &query.text,
                    images: &query_images,
                },
                RerankingInput {
                    text: &document.text,
                    images: &document_images[index],
                },
                limit,
            )
            .map_err(|err| {
                TaskError::invalid_request(format!(
                    "documents[{index}] could not be prepared for reranking: {err:#}"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut ranked = Vec::with_capacity(pairs.len());
    let mut prompt_tokens = 0usize;
    for (index, pair) in pairs.into_iter().enumerate() {
        let score = handle
            .engine
            .score_pair(pair)
            .await
            .map_err(TaskError::submit)?;
        prompt_tokens = prompt_tokens
            .checked_add(score.prompt_tokens)
            .ok_or_else(|| {
                TaskError::internal("reranking token count overflow; split the document request")
            })?;
        ranked.push((index, score.probability));
    }
    ranked.sort_by(|(left_index, left), (right_index, right)| {
        right
            .total_cmp(left)
            .then_with(|| left_index.cmp(right_index))
    });
    ranked.truncate(top_n.unwrap_or(ranked.len()));

    Ok(Ranking {
        ranked,
        prompt_tokens,
    })
}
