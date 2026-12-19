//! Validate and tokenize every input exactly once before submitting any embedding work.
use crate::{prompt::InputError, registry::ModelHandle, types::EmbeddingInput};
use nxrt_engine::EmbeddingOptions;
use std::sync::Arc;

pub struct Embeddings {
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
}

fn prepare(
    input: EmbeddingInput,
    mut encode: impl FnMut(&str) -> Result<Vec<u32>, InputError>,
) -> Result<Vec<Vec<u32>>, InputError> {
    let rows = match input {
        EmbeddingInput::String(text) => vec![encode(&text)?],
        EmbeddingInput::Strings(texts) => texts
            .iter()
            .map(|s| encode(s))
            .collect::<Result<Vec<_>, _>>()?,
        EmbeddingInput::Tokens(tokens) => vec![tokens],
        EmbeddingInput::TokenArrays(rows) => rows,
    };
    if rows.is_empty() {
        return Err(InputError::invalid_request(
            "embedding input array must not be empty",
        ));
    }
    if rows.iter().any(Vec::is_empty) {
        return Err(InputError::invalid_request(
            "embedding input must contain at least one token",
        ));
    }
    Ok(rows)
}

/// Produce model-native vectors in input order. The declared vector width
/// comes from the model, and output encoding is up to the caller.
pub async fn embed(
    handle: &Arc<ModelHandle>,
    input: EmbeddingInput,
    dimensions: Option<usize>,
    lora: Option<&serde_json::Value>,
) -> Result<Embeddings, InputError> {
    let _lease = handle.acquire_lease();
    if dimensions == Some(0) {
        return Err(InputError::invalid_request(
            "dimensions must be greater than zero",
        ));
    }
    let rows = prepare(input, |text| {
        handle
            .tokenizer
            .encode(text)
            .map_err(|err| InputError::invalid_request(format!("input tokenization failed: {err}")))
    })?;
    let adapter_selection = crate::lora::resolve_request(lora, handle)?;
    if adapter_selection
        .as_ref()
        .is_some_and(|selection| selection.rows.iter().any(|row| !row.is_empty()))
        && handle
            .engine
            .adapters
            .as_ref()
            .is_some_and(|state| !state.capabilities.embeddings)
    {
        return Err(InputError::invalid_request(
            "adapter-aware embeddings require an embedding v1 workflow profile; declare profiles.<name>.outputs.embedding on this model",
        ));
    }
    let options = EmbeddingOptions {
        adapter_selection,
        ..Default::default()
    };

    let prompt_tokens = rows
        .iter()
        .try_fold(0usize, |sum, row| sum.checked_add(row.len()))
        .ok_or_else(|| {
            InputError::invalid_request("embedding input token count overflow, split the request")
        })?;
    let mut vectors = Vec::with_capacity(rows.len());
    for row in rows {
        vectors.push(
            handle
                .engine
                .embed(row, options.clone())
                .await
                .map_err(|err| InputError::internal(format!("embedding failed: {err:#}")))?,
        );
    }
    Ok(Embeddings {
        vectors,
        prompt_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_encoded_once_and_empty_token_rows_rejected() {
        let mut calls = 0;
        let rows = prepare(
            EmbeddingInput::Strings(vec!["a".into(), "bb".into()]),
            |text| {
                calls += 1;
                Ok(vec![text.len() as u32])
            },
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(rows, vec![vec![1], vec![2]]);
        let err = prepare(EmbeddingInput::TokenArrays(vec![vec![1], vec![]]), |_| {
            panic!("token rows must bypass the tokenizer")
        })
        .unwrap_err();
        assert!(err.to_string().contains("at least one token"));
    }
}
