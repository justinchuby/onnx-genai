//! Import declared SentencePiece BPE facts; no model architecture inference.
use super::{Facts, error, flag, read_error, token_id, vocabulary};
use crate::{Result, TokenEventDecodePolicy, TokenEventKind, TokenEventPrependScheme, Tokenizer};
use onnx_runtime_loader::{GgufMetadataValue as Fact, GgufScalarType};
use serde_json::{Map, Value, json};

pub(super) fn declared_types(facts: &Facts<'_>, count: usize) -> Result<Vec<TokenEventKind>> {
    let key = "tokenizer.ggml.token_type";
    let Some(Fact::Array(array)) = facts.get(key) else {
        return Err(error(format!(
            "GGUF {key} must declare SentencePiece token attributes including BYTE fallback; restore the complete type array"
        )));
    };
    if !matches!(
        array.element_type(),
        GgufScalarType::Int32 | GgufScalarType::Uint32
    ) || array.len() != count
    {
        return Err(error(format!(
            "GGUF {key} must contain {count} INT32/UINT32 attributes aligned with vocabulary IDs"
        )));
    }
    let mut kinds = Vec::new();
    kinds.try_reserve_exact(count).map_err(|e| {
        error(format!(
            "allocate SentencePiece type inventory: {e}; release Host memory"
        ))
    })?;
    for value in array.iter() {
        let code = match value.map_err(|e| read_error(key, e))? {
            Fact::Int32(code) => u32::try_from(code).ok(),
            Fact::Uint32(code) => Some(code),
            _ => None,
        }
        .ok_or_else(|| {
            error(format!(
                "GGUF {key} contains an invalid token kind; restore nonnegative integer codes"
            ))
        })?;
        kinds.push(TokenEventKind::from_gguf(code).map_err(error)?);
    }
    Ok(kinds)
}

pub(super) fn load(facts: &Facts<'_>, origin: &str) -> Result<super::super::LoadedGgufTokenizer> {
    let tokens = vocabulary(facts)?;
    let count = tokens.len();
    if count == 0 || u32::try_from(count).is_err() {
        return Err(error(format!(
            "GGUF SentencePiece vocabulary has invalid cardinality {count}; provide a nonempty u32-addressable inventory"
        )));
    }
    let key = "tokenizer.ggml.scores";
    let mut scores = Vec::new();
    scores.try_reserve_exact(count).map_err(|e| {
        error(format!(
            "allocate SentencePiece scores: {e}; release Host memory or reduce vocabulary size"
        ))
    })?;
    match facts.get(key) {
        None => scores.resize(count, 0.0f32),
        Some(Fact::Array(array))
            if matches!(
                array.element_type(),
                GgufScalarType::Float32 | GgufScalarType::Int32
            ) && array.len() >= count =>
        {
            for value in array.iter().take(count) {
                let score = match value.map_err(|e| read_error(key, e))? {
                    Fact::Float32(value) => value,
                    Fact::Int32(value) => value as f32,
                    _ => {
                        return Err(error(format!(
                            "GGUF {key} lost its FLOAT32/INT32 array type; restore canonical score metadata"
                        )));
                    }
                };
                if !score.is_finite() {
                    return Err(error(format!(
                        "GGUF {key} contains nonfinite score {score}; restore finite merge priorities"
                    )));
                }
                scores.push(score);
            }
        }
        value => {
            return Err(error(format!(
                "GGUF {key} must contain at least {count} FLOAT32/INT32 scores when declared, got {value:?}; restore trained scores or omit the array for the upstream zero-score default"
            )));
        }
    }
    let kinds = declared_types(facts, count)?;
    let resolved = super::attributes::resolve(facts, &tokens, &kinds, Some(2))?;
    let primary_eos_token_id = resolved.primary_eos_token_id;
    let kinds = resolved.kinds;
    let token_facts = resolved.facts;
    let scheme = match facts.get("tokenizer.ggml.metaspace.prepend_scheme") {
        None => TokenEventPrependScheme::Always,
        Some(Fact::String("always")) => TokenEventPrependScheme::Always,
        Some(Fact::String("first")) => TokenEventPrependScheme::First,
        Some(Fact::String("never")) => TokenEventPrependScheme::Never,
        value => {
            return Err(error(format!(
                "GGUF tokenizer.ggml.metaspace.prepend_scheme must be always/first/never, got {value:?}; restore the declared prefix policy"
            )));
        }
    };
    let bos = if facts.contains_key("tokenizer.ggml.bos_token_id") {
        Some(token_id(facts, "tokenizer.ggml.bos_token_id", count)?)
    } else {
        None
    };
    let eos = if facts.contains_key("tokenizer.ggml.eos_token_id") {
        Some(token_id(facts, "tokenizer.ggml.eos_token_id", count)?)
    } else {
        None
    };
    let policy = TokenEventDecodePolicy {
        token_types: kinds,
        add_space_prefix: flag(facts, "tokenizer.ggml.add_space_prefix", true)?,
        prepend_scheme: scheme,
        add_bos: flag(facts, "tokenizer.ggml.add_bos_token", true)?,
        add_eos: flag(facts, "tokenizer.ggml.add_eos_token", false)?,
        bos_token_id: bos.map(u32::try_from).transpose().map_err(|e| {
            error(format!(
                "GGUF BOS ID is not u32-addressable: {e}; restore vocabulary-valid control IDs"
            ))
        })?,
        eos_token_id: eos.map(u32::try_from).transpose().map_err(|e| {
            error(format!(
                "GGUF EOS ID is not u32-addressable: {e}; restore vocabulary-valid control IDs"
            ))
        })?,
        clean_spaces: flag(facts, "tokenizer.ggml.clean_spaces", false)?,
    };
    let added:Vec<Value>=tokens.iter().zip(&policy.token_types).enumerate().filter(|(_,(_,kind))|matches!(kind,TokenEventKind::Unknown|TokenEventKind::Control|TokenEventKind::UserDefined)).map(|(id,(token,kind))|json!({"id":id,"content":token,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":kind.is_special()})).collect();
    let mut sequence = Vec::new();
    let mut special = Map::new();
    for (enabled, key, id, before) in [
        (policy.add_bos, "tokenizer.ggml.bos_token_id", bos, true),
        (policy.add_eos, "tokenizer.ggml.eos_token_id", eos, false),
    ] {
        if !before {
            sequence.push(json!({"Sequence":{"id":"A","type_id":0}}));
        }
        if enabled {
            let id=id.ok_or_else(||error(format!("GGUF {key} must explicitly identify the token required by its enabled policy; declare the control-token ID")))?;
            let token = tokens[id].as_ref();
            special.insert(
                token.to_owned(),
                json!({"id":token,"ids":[id],"tokens":[token]}),
            );
            sequence.push(json!({"SpecialToken":{"id":token,"type_id":0}}));
        }
    }
    let processor = if policy.add_bos || policy.add_eos {
        let mut pair = sequence.clone();
        let at = if policy.add_eos {
            pair.len() - 1
        } else {
            pair.len()
        };
        pair.insert(at, json!({"Sequence":{"id":"B","type_id":0}}));
        json!({"type":"TemplateProcessing","single":sequence,"pair":pair,"special_tokens":special})
    } else {
        Value::Null
    };
    let mut normalizers = vec![json!({"type":"Replace","pattern":{"String":" "},"content":"▁"})];
    let pre = if policy.prepend_scheme == TokenEventPrependScheme::First && policy.add_space_prefix
    {
        json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false})
    } else {
        if policy.add_space_prefix {
            normalizers.push(json!({"type":"Prepend","prepend":"▁"}));
        }
        Value::Null
    };
    let decoder = json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"}]});
    let document = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":added,"normalizer":{"type":"Sequence","normalizers":normalizers},"pre_tokenizer":pre,"post_processor":processor,"decoder":decoder,"model":{"type":"SentencePieceBPE","tokens":tokens,"scores":scores,"decode_policy":policy}});
    let bytes=serde_json::to_vec(&document).map_err(|e|error(format!("construct SentencePiece tokenizer from {origin}: {e}; restore complete declared vocabulary facts")))?;
    let tokenizer = Tokenizer::from_json_bytes(&bytes, origin)?;
    Ok(super::super::LoadedGgufTokenizer {
        tokenizer,
        facts: token_facts,
        primary_eos_token_id,
    })
}
