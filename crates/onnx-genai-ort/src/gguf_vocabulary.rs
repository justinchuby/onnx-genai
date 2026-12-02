//! Explicit GGML byte-BPE vocabulary import. Profile identifiers are metadata
//! algorithm contracts, never inferred from model names or file extensions.
//! Regex/profile definitions follow llama.cpp e89795bf (MIT), src/llama-vocab.cpp.
use crate::{OrtError, Result, Tokenizer};
use onnx_runtime_loader::{GgufMetadataValue as Fact, GgufScalarType, LoaderError};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[path = "gguf_sentencepiece_asset.rs"]
mod sentencepiece;

type Facts<'a> = BTreeMap<&'a str, Fact<'a>>;
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";
const LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
struct Profile {
    patterns: &'static [&'static str],
    ignore_merges: bool,
    add_bos: bool,
    clean_spaces: bool,
}
fn profile(name: &str) -> Result<Profile> {
    let (patterns, ignore_merges, add_bos, clean_spaces): (&[&str], _, _, _) = match name {
        "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de"
        | "a.x-4.0" | "mellum" | "modern-bert" | "mpt" | "olmo" | "jais" => {
            (&[GPT2], false, false, true)
        }
        "trillion" | "granite-docling" | "exaone4" => (&[GPT2], false, false, false),
        "default" => (
            &[r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"],
            false,
            false,
            true,
        ),
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
        | "jina-v5-nano" => (&[LLAMA3], true, true, true),
        "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge" | "hunyuan" => {
            (&[QWEN2], false, false, false)
        }
        "stablelm2" | "megrez" => (&[QWEN2], false, false, true),
        "qwen35" => (
            &[
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ],
            false,
            false,
            false,
        ),
        "starcoder" | "refact" | "codeshell" | "exaone" | "minerva-7b" => {
            (&[r"\p{N}", GPT2], false, false, true)
        }
        "command-r" | "smollm" => (&[r"\p{N}", GPT2], false, false, false),
        "bloom" | "gpt3-finnish" => (&[r" ?[^(\s|.,!?…。，、।۔،)]+"], false, false, true),
        "poro-chat" => (&[r" ?[^(\s|.,!?…。，、।۔،)]+"], false, false, false),
        "viking" => (
            &[r" ?[^(\s|.,!?…。，、।۔،)]+", r"\p{N}"],
            false,
            false,
            false,
        ),
        "falcon" => (
            &[r"[\p{P}\$\+<=>\^~\|`]+", GPT2, r"[0-9][0-9][0-9]"],
            false,
            false,
            true,
        ),
        "deepseek-coder" => (
            &[
                r"[\r\n]",
                r"\s?\p{L}+",
                r"\s?\p{P}+",
                r"[一-龥ࠀ-一가-퟿]+",
                r"\p{N}",
            ],
            false,
            false,
            false,
        ),
        _ => {
            return Err(error(format!(
                "tokenizer.ggml.pre={name:?} has no implemented byte-BPE profile; supply an explicitly supported profile or embedded Hugging Face JSON"
            )));
        }
    };
    Ok(Profile {
        patterns,
        ignore_merges,
        add_bos,
        clean_spaces,
    })
}
fn read_error(key: &str, source: LoaderError) -> OrtError {
    OrtError::BackendExecution {
        backend: "GGUF",
        operation: format!("read raw vocabulary metadata {key}"),
        source: Box::new(source),
    }
}
fn error(message: String) -> OrtError {
    OrtError::Tokenizer(message)
}
fn text<'a>(facts: &Facts<'a>, key: &str) -> Result<&'a str> {
    match facts.get(key) {
        Some(Fact::String(value)) => Ok(value),
        value => Err(error(format!(
            "GGUF {key} must be STRING, got {value:?}; restore a complete vocabulary declaration"
        ))),
    }
}
fn strings<'a>(facts: &Facts<'a>, key: &str) -> Result<Vec<&'a str>> {
    let Some(Fact::Array(array)) = facts.get(key) else {
        return Err(error(format!(
            "GGUF {key} must be ARRAY<STRING>; restore the declared vocabulary/merge table"
        )));
    };
    if array.element_type() != GgufScalarType::String {
        return Err(error(format!(
            "GGUF {key} must be ARRAY<STRING>, got {:?}",
            array.element_type()
        )));
    }
    let mut values = Vec::new();
    values.try_reserve_exact(array.len()).map_err(|e| {
        error(format!(
            "allocate GGUF {key} index: {e}; release Host memory or reduce the vocabulary"
        ))
    })?;
    for value in array.iter() {
        match value.map_err(|e| read_error(key, e))? {
            Fact::String(value) => values.push(value),
            _ => {
                return Err(error(format!(
                    "GGUF {key} contains a non-string; restore its original typed array"
                )));
            }
        }
    }
    Ok(values)
}
fn vocabulary<'a>(facts: &Facts<'a>) -> Result<Vec<std::borrow::Cow<'a, str>>> {
    Ok(strings(facts, "tokenizer.ggml.tokens")?
        .into_iter()
        .enumerate()
        .map(|(id, token)| {
            if token.is_empty() {
                std::borrow::Cow::Owned(format!("[EMPTY_{id}]"))
            } else {
                std::borrow::Cow::Borrowed(token)
            }
        })
        .collect())
}
fn flag(facts: &Facts<'_>, key: &str, default: bool) -> Result<bool> {
    match facts.get(key) {
        None => Ok(default),
        Some(Fact::Bool(value)) => Ok(*value),
        value => Err(error(format!(
            "GGUF {key} must be BOOL, got {value:?}; provide an explicit Boolean policy"
        ))),
    }
}
fn token_id(facts: &Facts<'_>, key: &str, count: usize) -> Result<usize> {
    let id = match facts.get(key) {
        Some(Fact::Uint32(id)) => usize::try_from(*id).ok(),
        Some(Fact::Int32(id)) => usize::try_from(*id).ok(),
        _ => None,
    };
    id.filter(|id| *id < count).ok_or_else(|| error(format!("GGUF {key} must name an explicit in-range token ID below {count}; provide the control token required by the enabled policy")))
}

pub(super) fn load(facts: &Facts<'_>, origin: &str) -> Result<Tokenizer> {
    let model = text(facts, "tokenizer.ggml.model")?;
    if model == "llama" {
        return sentencepiece::load(facts, origin);
    }
    if model != "gpt2" {
        return Err(error(format!(
            "GGUF tokenizer.ggml.model={model:?} is not an implemented byte-BPE algorithm; use a supported vocabulary algorithm or embedded Hugging Face JSON"
        )));
    }
    let name = match facts.get("tokenizer.ggml.pre") {
        None => "default",
        Some(Fact::String("")) => "default",
        Some(Fact::String(name)) => name,
        value => {
            return Err(error(format!(
                "GGUF tokenizer.ggml.pre must be STRING, got {value:?}"
            )));
        }
    };
    let profile = profile(name)?;
    // The HF byte-level decoder consumes spellings directly, including literal
    // empties. Canonical placeholders require the typed token-event projection.
    let tokens: Vec<std::borrow::Cow<'_, str>> = strings(facts, "tokenizer.ggml.tokens")?
        .into_iter()
        .map(std::borrow::Cow::Borrowed)
        .collect();
    if tokens.is_empty() || u32::try_from(tokens.len()).is_err() {
        return Err(error(format!(
            "GGUF tokenizer.ggml.tokens has invalid cardinality {}; provide a nonempty vocabulary addressable by u32 IDs",
            tokens.len()
        )));
    }
    let mut vocab = Map::new();
    for (id, token) in tokens.iter().enumerate() {
        if vocab.insert(token.to_string(), json!(id)).is_some() {
            return Err(error(format!(
                "GGUF tokenizer.ggml.tokens repeats {token:?} at ID {id}; restore unique token spellings so IDs remain unambiguous"
            )));
        }
    }
    // A byte-BPE model must represent every input byte; otherwise a tokenizer
    // without an unknown token could silently omit unsupported input bytes.
    let mut escaped = 0;
    for byte in 0..=255u32 {
        let scalar = if (33..=126).contains(&byte)
            || (161..=172).contains(&byte)
            || (174..=255).contains(&byte)
        {
            byte
        } else {
            let scalar = 256 + escaped;
            escaped += 1;
            scalar
        };
        let symbol = char::from_u32(scalar)
            .ok_or_else(|| {
                error(
                    "invalid byte alphabet scalar; report the tokenizer implementation error"
                        .into(),
                )
            })?
            .to_string();
        if !vocab.contains_key(&symbol) {
            return Err(error(format!(
                "GGUF byte-BPE vocabulary lacks the symbol for byte {byte}; restore the complete byte alphabet or use a different declared algorithm"
            )));
        }
    }
    let merges = strings(facts, "tokenizer.ggml.merges")?;
    let mut unique = BTreeSet::new();
    for (rank, merge_) in merges.iter().enumerate() {
        if !unique.insert(*merge_) {
            return Err(error(format!(
                "GGUF tokenizer.ggml.merges repeats rank entry {merge_:?} at {rank}; restore an unambiguous merge order"
            )));
        }
    }
    let types = if let Some(value) = facts.get("tokenizer.ggml.token_type") {
        let Fact::Array(array) = value else {
            return Err(error(
                "GGUF tokenizer.ggml.token_type must be an integer array".into(),
            ));
        };
        if !matches!(
            array.element_type(),
            GgufScalarType::Int32 | GgufScalarType::Uint32
        ) || array.len() != tokens.len()
        {
            return Err(error(format!(
                "GGUF tokenizer.ggml.token_type must contain {} INT32/UINT32 entries; restore matching token attributes",
                tokens.len()
            )));
        }
        let mut types = Vec::new();
        types.try_reserve_exact(tokens.len()).map_err(|e| {
            error(format!(
                "allocate GGUF token attributes: {e}; release Host memory"
            ))
        })?;
        for (id, value) in array.iter().enumerate() {
            let value = match value
                .map_err(|e| read_error(&format!("tokenizer.ggml.token_type[{id}]"), e))?
            {
                Fact::Int32(value) => u32::try_from(value).ok(),
                Fact::Uint32(value) => Some(value),
                _ => None,
            };
            let Some(value @ 1..=5) = value else {
                return Err(error(format!(
                    "GGUF token attribute at ID {id} is unsupported for byte-BPE: {value:?}; use the matching algorithm for byte-fallback/other token types"
                )));
            };
            types.push(value);
        }
        types
    } else {
        vec![1u32; tokens.len()]
    };
    let added: Vec<Value> = tokens.iter().zip(types).enumerate().filter(|(_, (_, kind))| matches!(kind, 2..=4)).map(|(id, (token, kind))| json!({"id":id,"content":token,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":kind != 4})).collect();
    let add_bos = flag(facts, "tokenizer.ggml.add_bos_token", profile.add_bos)?;
    let add_eos = flag(facts, "tokenizer.ggml.add_eos_token", false)?;
    let mut template = Vec::new();
    let mut special = Map::new();
    for (enabled, key, before) in [
        (add_bos, "tokenizer.ggml.bos_token_id", true),
        (add_eos, "tokenizer.ggml.eos_token_id", false),
    ] {
        if before {
            if enabled {
                let id = token_id(facts, key, tokens.len())?;
                let token = tokens[id].as_ref();
                special.insert(
                    token.to_owned(),
                    json!({"id":token,"ids":[id],"tokens":[token]}),
                );
                template.push(json!({"SpecialToken":{"id":token,"type_id":0}}));
            }
            template.push(json!({"Sequence":{"id":"A","type_id":0}}));
        } else if enabled {
            let id = token_id(facts, key, tokens.len())?;
            let token = tokens[id].as_ref();
            special.insert(
                token.to_owned(),
                json!({"id":token,"ids":[id],"tokens":[token]}),
            );
            template.push(json!({"SpecialToken":{"id":token,"type_id":0}}));
        }
    }
    let processor = if add_bos || add_eos {
        let mut pair = template.clone();
        let at = if add_eos { pair.len() - 1 } else { pair.len() };
        pair.insert(at, json!({"Sequence":{"id":"B","type_id":0}}));
        json!({"type":"TemplateProcessing","single":template,"pair":pair,"special_tokens":special})
    } else {
        Value::Null
    };
    let mut pre: Vec<Value> = profile.patterns.iter().map(|pattern| json!({"type":"Split","pattern":{"Regex":pattern},"behavior":"Isolated","invert":false})).collect();
    pre.push(json!({"type":"ByteLevel","add_prefix_space":flag(facts,"tokenizer.ggml.add_space_prefix",false)?,"trim_offsets":false,"use_regex":false}));
    let mut decoders = vec![
        json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}),
    ];
    if flag(facts, "tokenizer.ggml.clean_spaces", profile.clean_spaces)? {
        for (from, to) in [
            (" ?", "?"),
            (" !", "!"),
            (" .", "."),
            (" ,", ","),
            (" ' ", "'"),
            (" 's", "'s"),
            (" 'm", "'m"),
            (" 're", "'re"),
            (" 've", "'ve"),
        ] {
            decoders.push(json!({"type":"Replace","pattern":{"String":from},"content":to}));
        }
    }
    let json = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":added,"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":pre},"post_processor":processor,"decoder":{"type":"Sequence","decoders":decoders},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":profile.ignore_merges,"vocab":vocab,"merges":merges}});
    let bytes = serde_json::to_vec(&json).map_err(|e| {
        error(format!(
            "construct GGUF byte-BPE tokenizer {origin}: {e}; restore valid vocabulary facts"
        ))
    })?;
    Tokenizer::from_json_bytes(&bytes, origin)
}
