//! Explicit GGML byte-BPE vocabulary import. Profile identifiers are metadata
//! algorithm contracts, never inferred from model names or file extensions.
//! Regex/profile definitions follow llama.cpp e89795bf (MIT), src/llama-vocab.cpp.
use crate::{ModelIoError, Result, Tokenizer};
use nxrt_loader::{GgufMetadataValue as Fact, GgufScalarType, LoaderError};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

mod attributes;
mod sentencepiece;

type Facts<'a> = BTreeMap<&'a str, Fact<'a>>;
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";
const LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT4O_MARKS_BODY: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN_NUM3: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DEEPSEEK3_CJK: &str = "[一-龥぀-ゟ゠-ヿ]+";
const DEEPSEEK3_MAIN: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
struct Profile {
    patterns: &'static [&'static str],
    ignore_merges: bool,
    add_bos: bool,
    clean_spaces: bool,
    clear_default_bos: bool,
    byte_encode: bool,
    spm_metaspace: bool,
    default_prepend_always: bool,
    soprano_normalize: bool,
    ascii_lstrip: &'static [&'static str],
}
fn profile(name: &str) -> Result<Profile> {
    let (patterns, ignore_merges, add_bos, clean_spaces): (&[&str], _, _, _) = match name {
        "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de"
        | "a.x-4.0" | "mellum" | "modern-bert" | "mpt" | "olmo" | "jais" | "jina-v1-en"
        | "jina-v2-code" | "roberta-bpe" => (&[GPT2], false, false, true),
        "trillion" | "granite-docling" | "exaone4" => (&[GPT2], false, false, false),
        "default" => (
            &[r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"],
            false,
            false,
            true,
        ),
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
        | "jina-v5-nano" => (&[LLAMA3], true, true, true),
        "smaug-bpe" => (&[LLAMA3], false, false, true),
        "dbrx" | "chatglm-bpe" => (&[LLAMA3], false, false, false),
        "glm4" | "glm5" => (&[LLAMA3], true, false, false),
        "gpt-4o" | "o200k_base" | "llama4" | "kanana2" | "talkie" => {
            (&[GPT4O_MARKS_BODY, r"\p{N}{1,3}"], false, false, false)
        }
        "inkling2" => (&[GPT4O_MARKS_BODY, r"\p{N}{1,3}"], true, false, false),
        "tekken" | "pixtral" => (&[TEKKEN], true, true, false),
        "tekken-num3" => (&[TEKKEN_NUM3], true, true, false),
        "lfm2" => (&[LLAMA3], true, true, false),
        "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge" | "hunyuan"
        | "grok-2" | "solar-open" => (&[QWEN2], false, false, false),
        "stablelm2" | "megrez" => (&[QWEN2], false, false, true),
        "deepseek-v3" | "hunyuan-dense" | "hy_v4" | "joyai-llm" => (
            &[r"\p{N}{1,3}", DEEPSEEK3_CJK, DEEPSEEK3_MAIN],
            false,
            false,
            false,
        ),
        "spark2_5" => (
            &[
                r"\p{N}{1,3}",
                DEEPSEEK3_CJK,
                "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+",
                r"\p{N}",
            ],
            false,
            false,
            false,
        ),
        "deepseek-llm" => (
            &[
                r"[\r\n]",
                r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
                r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
                r"\s+$",
                r"[一-龥ࠀ-一가-퟿]+",
                r"\p{N}+",
            ],
            false,
            false,
            false,
        ),
        "minicpm5" => (
            &[
                r"\p{N}{1,3}",
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                r"\p{N}+",
            ],
            true,
            false,
            false,
        ),
        "bailingmoe" | "bailingmoe2" | "llada-moe" => (
            &[
                r"'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+",
                r"\p{N}",
            ],
            false,
            false,
            false,
        ),
        "minimax-m2" => (&[GPT4O_MARKS_BODY, r"\p{N}{1,3}"], false, false, false),
        "granite-embed-multi-97m" => (&[GPT4O_MARKS_BODY, r"\p{N}{1,3}"], true, false, false),
        "cohere2moe" | "tiny_aya" => (
            &[
                r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
                GPT4O_MARKS_BODY,
                r"\p{N}{1,3}",
            ],
            false,
            false,
            false,
        ),
        "youtu" => (
            &[
                r"[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+",
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                r"\p{N}",
            ],
            true,
            false,
            false,
        ),
        "jais-2" => (
            &[
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1}",
                r"\p{N}{1,3}",
            ],
            false,
            false,
            true,
        ),
        "exaone-moe" => (
            &[
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+",
                r"\p{N}",
            ],
            false,
            false,
            true,
        ),
        "chameleon" => (
            &[
                r"<sentinel:[0-9]+>",
                r"(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z",
                r"([\t\n]|    |  )",
                r"\p{N}",
                r"[\p{P}!-/:-@\[-`{-~]",
                GPT2,
            ],
            false,
            true,
            false,
        ),
        "seed-coder" => (
            &[
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+",
            ],
            false,
            false,
            false,
        ),
        "afmoe" => (
            &[
                r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
                r"[一-鿿㐀-䶿豈-﫿぀-ゟ゠-ヿ･-ﾟ⼀-⿟เ-๿຀-໿ក-៿က-႟ꩠ-ꩿꧠ-꧿가-힯ᄀ-ᇿ]+",
                DEEPSEEK3_MAIN,
            ],
            false,
            false,
            false,
        ),
        "laguna" => (&[r"[^\n]+|[\n]+", QWEN2], false, false, false),
        "mellum2" => (&[r"\p{N}", GPT2], false, false, false),
        "k2-horizon" => (
            &[
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u{200C}|\u{200D})+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ],
            false,
            false,
            false,
        ),
        "nemotron-3.5-embed" => (
            &[
                r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                r"\p{N}",
            ],
            true,
            true,
            true,
        ),
        "ufakzeka" => (
            &[
                r"[^\r\n\p{L}\p{N}]?\p{L}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                r"\p{N}",
            ],
            false,
            false,
            false,
        ),
        "raon" => (
            &[
                " ?[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+| ?(?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
            ],
            false,
            false,
            false,
        ),
        "bilge" => (
            &[
                r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ],
            false,
            false,
            false,
        ),
        "superbpe" => (&[r"\p{N}+", r"(?=(\d{3})+(?!\d))"], false, false, false),
        "zonos3" => (
            &[r" ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)", r"\p{N}{1,3}"],
            false,
            false,
            false,
        ),
        // The GGUF reference tables for this split use Unicode 15.1.
        // Newer assignments (e.g. U+13E80) otherwise change punctuation
        // attachment and hence the byte pairs presented to the model.
        "qwen35" | "qwen4" => (
            &[
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n[\p{L}\p{N}&&\p{Age=15.1}]]?[\p{L}\p{M}&&\p{Age=15.1}]+|[\p{N}&&\p{Age=15.1}]| ?[^\s[\p{L}\p{M}\p{N}&&\p{Age=15.1}]]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ],
            name == "qwen4",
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
        "gemma4" | "sarvam-moe" | "domyn-small" | "mmbert" => {
            (&[r"[^\n]+|[\n]+"], false, false, false)
        }
        "soprano" => (
            &[r"\p{N}", r"\s+|[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]+"],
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
    let clear_default_bos = matches!(name, "chatglm-bpe" | "glm4" | "glm5" | "inkling2");
    let spm_metaspace = matches!(name, "gemma4" | "sarvam-moe" | "domyn-small" | "mmbert");
    let default_prepend_always = name == "mmbert";
    let soprano_normalize = name == "soprano";
    let byte_encode = !(spm_metaspace || soprano_normalize);
    let ascii_lstrip: &'static [&'static str] = match name {
        "jina-v2-de" | "jina-v2-es" => &["<mask>"],
        _ => &[],
    };
    Ok(Profile {
        patterns,
        ignore_merges,
        add_bos,
        clean_spaces,
        clear_default_bos,
        byte_encode,
        spm_metaspace,
        default_prepend_always,
        soprano_normalize,
        ascii_lstrip,
    })
}
fn read_error(key: &str, source: LoaderError) -> ModelIoError {
    ModelIoError::BackendExecution {
        backend: "GGUF",
        operation: format!("read raw vocabulary metadata {key}"),
        source: Box::new(source),
    }
}
fn error(message: String) -> ModelIoError {
    ModelIoError::Tokenizer(message)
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
    let id = attributes::numeric_id_value(facts.get(key)).and_then(|id| usize::try_from(id).ok());
    id.filter(|id| *id < count).ok_or_else(|| error(format!("GGUF {key} must name an explicit in-range token ID below {count}; provide the control token required by the enabled policy")))
}

// The explicit gpt2 GGUF algorithm assigns both boundaries to ID 11 before
// metadata overrides (pinned b12887 llama-vocab.cpp). This is an algorithm
// format default, independent of model identity or the token's lexical kind.
const BYTE_BPE_DEFAULT_BOUNDARY_ID: usize = 11;
fn boundary_id(facts: &Facts<'_>, key: &str, count: usize) -> Result<usize> {
    if facts.contains_key(key) {
        return token_id(facts, key, count);
    }
    if BYTE_BPE_DEFAULT_BOUNDARY_ID < count {
        Ok(BYTE_BPE_DEFAULT_BOUNDARY_ID)
    } else {
        Err(error(format!(
            "GGUF {key} is absent and byte-BPE default ID {BYTE_BPE_DEFAULT_BOUNDARY_ID} is outside {count} vocabulary rows; declare an in-range boundary ID"
        )))
    }
}

fn selected_profile(facts: &Facts<'_>, model: &str) -> Result<Profile> {
    let default_name = if model == "gemma4" {
        "gemma4"
    } else {
        "default"
    };
    let name = match facts.get("tokenizer.ggml.pre") {
        None => default_name,
        Some(Fact::String("")) => default_name,
        Some(Fact::String(name)) => name,
        value => {
            return Err(error(format!(
                "GGUF tokenizer.ggml.pre must be STRING, got {value:?}"
            )));
        }
    };
    profile(name)
}

fn bpe_declared_types(
    facts: &Facts<'_>,
    count: usize,
    allow_byte_fallback: bool,
) -> Result<Vec<crate::TokenEventKind>> {
    let types = if let Some(value) = facts.get("tokenizer.ggml.token_type") {
        let Fact::Array(array) = value else {
            return Err(error(
                "GGUF tokenizer.ggml.token_type must be an integer array".into(),
            ));
        };
        if !matches!(
            array.element_type(),
            GgufScalarType::Int32 | GgufScalarType::Uint32
        ) || array.len() != count
        {
            return Err(error(format!(
                "GGUF tokenizer.ggml.token_type must contain {count} INT32/UINT32 entries; restore matching token attributes"
            )));
        }
        let mut types = Vec::new();
        types.try_reserve_exact(count).map_err(|e| {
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
            let Some(value) =
                value.filter(|n| (1..=5).contains(n) || (allow_byte_fallback && *n == 6))
            else {
                return Err(error(format!(
                    "GGUF token attribute at ID {id} is unsupported for byte-BPE: {value:?}; use the matching algorithm for byte-fallback/other token types"
                )));
            };
            types.push(value);
        }
        types
    } else {
        vec![1u32; count]
    };
    let declared = types
        .into_iter()
        .map(crate::TokenEventKind::from_gguf)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(error)?;
    Ok(declared)
}

pub(in crate::tokenizer) fn generation_facts_for_json(
    facts: &Facts<'_>,
    tokenizer: &Tokenizer,
) -> (Result<nxrt_metadata::TokenFacts>, Option<u32>) {
    let model = match facts.get("tokenizer.ggml.model") {
        Some(Fact::String(model)) => Some(*model),
        None => None,
        value => {
            return (
                Err(error(format!(
                    "GGUF tokenizer.ggml.model must be STRING or absent for explicit JSON roles, got {value:?}; restore the declared algorithm contract"
                ))),
                None,
            );
        }
    };
    if facts.contains_key("tokenizer.ggml.tokens")
        && matches!(model, Some("gpt2" | "llama" | "gemma4"))
    {
        let resolved = (|| {
            let tokens = vocabulary(facts)?;
            for (id, token) in tokens.iter().enumerate() {
                let id = u32::try_from(id)
                    .map_err(|_| error("GGUF tokenizer input IDs exceed u32".into()))?;
                if tokenizer.inner().id_to_token(id).as_deref() != Some(token.as_ref()) {
                    return Err(error(format!(
                        "embedded JSON token ID {id} disagrees with declared GGML input vocabulary; restore matching tokenizer representations before deriving stopping roles"
                    )));
                }
            }
            if let Some(m @ ("gpt2" | "gemma4")) = model {
                selected_profile(facts, m)?;
            }
            let (kinds, default_eos) = if let Some(m @ ("gpt2" | "gemma4")) = model {
                (
                    bpe_declared_types(facts, tokens.len(), true)?,
                    if m == "gemma4" {
                        1
                    } else {
                        BYTE_BPE_DEFAULT_BOUNDARY_ID
                    },
                )
            } else {
                (sentencepiece::declared_types(facts, tokens.len())?, 2)
            };
            if !facts.contains_key("tokenizer.ggml.eos_token_id") && default_eos >= tokens.len() {
                return Err(error("declared GGML algorithm default EOS is outside the embedded JSON input inventory; provide explicit numeric roles or consistent source vocabulary".into()));
            }
            let mut resolved = attributes::resolve(facts, &tokens, &kinds, Some(default_eos))?;
            if model == Some("gpt2") {
                let bos = u32::try_from(boundary_id(
                    facts,
                    "tokenizer.ggml.bos_token_id",
                    tokens.len(),
                )?)
                .map_err(|_| error("GGUF BOS ID exceeds u32".into()))?;
                if let Ok(facts) = &mut resolved.facts {
                    facts.bos_token_id = Some(bos);
                }
            }
            Ok(resolved)
        })();
        return match resolved {
            Ok(resolved) => (resolved.facts, resolved.primary_eos_token_id),
            Err(error) => (Err(error), None),
        };
    }
    // Without a registered GGML algorithm/inventory, numeric declarations are
    // authoritative. Never infer EOG from arbitrary embedded JSON spellings.
    (
        attributes::numeric_facts(facts, |id| tokenizer.token_id_inventory().contains(id)),
        attributes::numeric_id_value(facts.get("tokenizer.ggml.eos_token_id")),
    )
}

pub(in crate::tokenizer) fn load(
    facts: &Facts<'_>,
    origin: &str,
) -> Result<super::LoadedGgufTokenizer> {
    let model = text(facts, "tokenizer.ggml.model")?;
    if model == "llama" {
        return sentencepiece::load(facts, origin);
    }
    if model == "bert" {
        return load_wordpiece(facts, origin);
    }
    if model == "t5" {
        return load_unigram(facts, origin);
    }
    if model != "gpt2" && model != "gemma4" {
        return Err(error(format!(
            "GGUF tokenizer.ggml.model={model:?} is not an implemented vocabulary algorithm; supported algorithms are gpt2, gemma4, llama, bert, t5, or embedded Hugging Face JSON"
        )));
    }
    let profile = selected_profile(facts, model)?;
    // The HF byte-level decoder consumes spellings directly, including literal
    // empties. Canonical placeholders require the typed token-event projection.
    let tokens = vocabulary(facts)?;
    if tokens.is_empty() || u32::try_from(tokens.len()).is_err() {
        return Err(error(format!(
            "GGUF tokenizer.ggml.tokens has invalid cardinality {}; provide a nonempty vocabulary addressable by u32 IDs",
            tokens.len()
        )));
    }
    let mut vocab = BTreeMap::new();
    for (id, token) in tokens.iter().enumerate() {
        if vocab.insert(token.as_ref(), id).is_some() {
            return Err(error(format!(
                "GGUF tokenizer.ggml.tokens repeats {token:?} at ID {id}; restore unique token spellings so IDs remain unambiguous"
            )));
        }
    }
    // A byte-BPE model must represent every input byte; otherwise a tokenizer
    // without an unknown token could silently omit unsupported input bytes.
    if profile.byte_encode {
        for byte in 0..=u8::MAX {
            let symbol = crate::tokenizer::alphabet_symbol(byte).to_string();
            if !vocab.contains_key(symbol.as_str()) {
                return Err(error(format!(
                    "GGUF byte-BPE vocabulary lacks the symbol for byte {byte}; restore the complete byte alphabet or use a different declared algorithm"
                )));
            }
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
    let declared = bpe_declared_types(facts, tokens.len(), !profile.byte_encode)?;
    let default_eos = if model == "gemma4" {
        1
    } else {
        BYTE_BPE_DEFAULT_BOUNDARY_ID
    };
    let resolved = attributes::resolve(facts, &tokens, &declared, Some(default_eos))?;
    let primary_eos_token_id = resolved.primary_eos_token_id;
    let types = resolved.kinds;
    let mut token_facts = resolved.facts;
    let scheme = match facts.get("tokenizer.ggml.metaspace.prepend_scheme") {
        None => {
            if profile.default_prepend_always {
                crate::TokenEventPrependScheme::Always
            } else {
                crate::TokenEventPrependScheme::Never
            }
        }
        Some(Fact::String("never")) => crate::TokenEventPrependScheme::Never,
        Some(Fact::String("always")) => crate::TokenEventPrependScheme::Always,
        Some(Fact::String("first")) => crate::TokenEventPrependScheme::First,
        value => {
            return Err(error(format!(
                "GGUF tokenizer.ggml.metaspace.prepend_scheme must be always/first/never, got {value:?}; restore the declared prefix policy"
            )));
        }
    };
    let added: Vec<Value> = tokens.iter().zip(types.iter().copied()).enumerate().filter(|(_, (_, kind))| matches!(kind, crate::TokenEventKind::Unknown | crate::TokenEventKind::Control | crate::TokenEventKind::UserDefined)).map(|(id, (token, kind))| json!({"id":id,"content":token,"single_word":false,"lstrip":profile.ascii_lstrip.contains(&token.as_ref()),"rstrip":false,"strip_whitespace":"ascii","normalized":false,"special":kind.is_special()})).collect();
    let add_bos = flag(facts, "tokenizer.ggml.add_bos_token", profile.add_bos)?;
    let add_eos = flag(facts, "tokenizer.ggml.add_eos_token", false)?;
    let bos_id = if profile.clear_default_bos && !facts.contains_key("tokenizer.ggml.bos_token_id")
    {
        None
    } else {
        Some(boundary_id(
            facts,
            "tokenizer.ggml.bos_token_id",
            tokens.len(),
        )?)
    };
    let eos_id = boundary_id(facts, "tokenizer.ggml.eos_token_id", tokens.len())?;
    let mut template = Vec::new();
    let mut special = Map::new();
    for (enabled, id, before) in [(add_bos, bos_id, true), (add_eos, Some(eos_id), false)] {
        let Some(id) = id else {
            continue;
        };
        if before {
            if enabled {
                let token = tokens[id].as_ref();
                special.insert(
                    token.to_owned(),
                    json!({"id":token,"ids":[id],"tokens":[token]}),
                );
                template.push(json!({"SpecialToken":{"id":token,"type_id":0}}));
            }
            template.push(json!({"Sequence":{"id":"A","type_id":0}}));
        } else if enabled {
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
    let add_space_prefix = flag(facts, "tokenizer.ggml.add_space_prefix", false)?;
    let has_byte_fallback = !profile.byte_encode && vocab.contains_key("<0x00>");
    let unk_token: Option<&str> = if !profile.byte_encode
        && let Some(uid) =
            attributes::numeric_id_value(facts.get("tokenizer.ggml.unknown_token_id"))
                .and_then(|id| usize::try_from(id).ok())
                .filter(|&id| id < tokens.len())
    {
        Some(tokens[uid].as_ref())
    } else {
        None
    };
    let normalizer = if profile.soprano_normalize {
        json!({
            "type": "Sequence",
            "normalizers": [
                {"type": "Lowercase"},
                {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "}
            ]
        })
    } else {
        Value::Null
    };
    let mut decoders = if profile.byte_encode {
        // Pinned BPE encoding consumes First before regex/byte encoding, only
        // on the absolute first raw fragment. Added-token splits retain offsets.
        if scheme == crate::TokenEventPrependScheme::First {
            pre.insert(0, json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false,"replace_space":false}));
        }
        // add_space_prefix is a detokenization policy, independent of this encoder.
        pre.push(
            json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}),
        );
        // Always acts on the already byte-encoded regex words. Its raw U+2581
        // may be an actual vocabulary/merge symbol; do not UTF-8 encode it again.
        if scheme == crate::TokenEventPrependScheme::Always {
            pre.push(json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true,"replace_space":false}));
        }
        vec![
            json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}),
        ]
    } else if profile.spm_metaspace {
        let prepend = match scheme {
            crate::TokenEventPrependScheme::Always => "always",
            crate::TokenEventPrependScheme::First => "first",
            crate::TokenEventPrependScheme::Never => {
                if add_space_prefix {
                    "first"
                } else {
                    "never"
                }
            }
        };
        if scheme == crate::TokenEventPrependScheme::Always {
            // Upstream mmBERT applies `always` after newline splitting with `split: true`.
            pre.push(
                json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}),
            );
        } else {
            pre.insert(
                0,
                json!({"type":"Metaspace","replacement":"▁","prepend_scheme":prepend,"split":false}),
            );
        }
        let mut d = Vec::new();
        if has_byte_fallback {
            d.push(json!({"type":"ByteFallback"}));
        }
        d.push(
            json!({"type":"Metaspace","replacement":"▁","prepend_scheme":prepend,"split":false}),
        );
        d
    } else if has_byte_fallback {
        vec![json!({"type":"ByteFallback"})]
    } else {
        Vec::new()
    };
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
    let policy = crate::TokenEventDecodePolicy {
        token_types: types,
        add_space_prefix,
        prepend_scheme: scheme,
        add_bos,
        add_eos,
        bos_token_id: bos_id
            .map(|id| u32::try_from(id).map_err(|e| error(e.to_string())))
            .transpose()?,
        eos_token_id: Some(u32::try_from(eos_id).map_err(|e| error(e.to_string()))?),
        clean_spaces: flag(facts, "tokenizer.ggml.clean_spaces", profile.clean_spaces)?,
    };
    let resolved_bos = policy.bos_token_id;
    #[derive(serde::Serialize)]
    struct Encoder<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        dropout: Option<f32>,
        unk_token: Option<&'a str>,
        continuing_subword_prefix: Option<&'a str>,
        end_of_word_suffix: Option<&'a str>,
        fuse_unk: bool,
        byte_fallback: bool,
        ignore_merges: bool,
        vocab: BTreeMap<&'a str, usize>,
        merges: Vec<&'a str>,
    }

    #[derive(serde::Serialize)]
    struct Model<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        encoder: Encoder<'a>,
        tokens: &'a [std::borrow::Cow<'a, str>],
        decode_policy: crate::TokenEventDecodePolicy,
    }

    #[derive(serde::Serialize)]
    struct ByteBpeDocument<'a> {
        version: &'static str,
        truncation: (),
        padding: (),
        added_tokens: Vec<Value>,
        normalizer: Value,
        pre_tokenizer: Value,
        post_processor: Value,
        decoder: Value,
        model: Model<'a>,
    }

    #[derive(serde::Serialize)]
    struct RawBpeDocument<'a> {
        version: &'static str,
        truncation: (),
        padding: (),
        added_tokens: Vec<Value>,
        normalizer: Value,
        pre_tokenizer: Value,
        post_processor: Value,
        decoder: Value,
        model: Encoder<'a>,
    }

    // Serialize the large vocabulary and merge tables directly from borrowed
    // metadata. Passing either through json! builds an owned tree of Values.
    drop(unique);
    let encoder = Encoder {
        kind: "BPE",
        dropout: None,
        unk_token,
        continuing_subword_prefix: None,
        end_of_word_suffix: None,
        fuse_unk: false,
        byte_fallback: has_byte_fallback,
        ignore_merges: profile.ignore_merges,
        vocab,
        merges,
    };
    let bytes = if profile.byte_encode {
        let document = ByteBpeDocument {
            version: "1.0",
            truncation: (),
            padding: (),
            added_tokens: added,
            normalizer,
            pre_tokenizer: json!({"type":"Sequence","pretokenizers":pre}),
            post_processor: processor,
            decoder: json!({"type":"Sequence","decoders":decoders}),
            model: Model {
                kind: "GgufByteBPE",
                encoder,
                tokens: &tokens,
                decode_policy: policy,
            },
        };
        serde_json::to_vec(&document)
    } else {
        // Raw UTF-8 BPE profiles (`gemma4`, `sarvam-moe`, `domyn-small`, `mmbert`, `soprano`)
        // use standard HF `BPE` directly (supporting `byte_fallback` and non-GPT2 alphabets).
        let document = RawBpeDocument {
            version: "1.0",
            truncation: (),
            padding: (),
            added_tokens: added,
            normalizer,
            pre_tokenizer: json!({"type":"Sequence","pretokenizers":pre}),
            post_processor: processor,
            decoder: json!({"type":"Sequence","decoders":decoders}),
            model: encoder,
        };
        serde_json::to_vec(&document)
    }
    .map_err(|e| {
        error(format!(
            "construct GGUF BPE tokenizer {origin}: {e}; restore valid vocabulary facts"
        ))
    })?;
    let tokenizer = Tokenizer::from_json_bytes(&bytes, origin)?;
    if let Ok(facts) = &mut token_facts {
        facts.bos_token_id = resolved_bos;
    }
    Ok(super::LoadedGgufTokenizer {
        tokenizer,
        facts: token_facts,
        primary_eos_token_id,
    })
}

/// Match llm_tokenizer_wpm_session::preprocess. llama.cpp uses the first
/// canonical scalar per character (including Hangul), simple lowercase,
/// and recognizes whitespace before BERT's control-character cleanup.
pub(in crate::tokenizer) fn normalize_wordpiece(
    text: &mut String,
    lowercase: bool,
    strip_accents: bool,
) {
    use unicode_normalization::char::{decompose_canonical, is_combining_mark};
    // The GGUF reference classifies later assignments as undefined.
    // Do not apply a newer Unicode table's newly defined mark or case map.
    static ASSIGNED: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\p{Age=15.1}").expect("valid Unicode 15.1 age class")
    });
    static CONTROL: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"[\p{Cc}\p{Cf}\p{Co}]").expect("valid Unicode control class")
    });
    *text = text
        .chars()
        .filter_map(|mut c| {
            if c.is_whitespace() {
                return Some(' ');
            }
            if !c.is_ascii() && !ASSIGNED.is_match(c.encode_utf8(&mut [0; 4])) {
                return Some(c);
            }
            if c == '\u{fffd}'
                || c.is_ascii_control()
                || (!c.is_ascii() && CONTROL.is_match(c.encode_utf8(&mut [0; 4])))
            {
                return None;
            }
            if strip_accents && !c.is_ascii() {
                let mut first = None;
                decompose_canonical(c, |part| {
                    first.get_or_insert(part);
                });
                c = first.filter(|&part| !is_combining_mark(part))?;
            }
            if lowercase {
                c.to_lowercase().next()
            } else {
                Some(c)
            }
        })
        .collect();
}

fn load_wordpiece(facts: &Facts<'_>, origin: &str) -> Result<super::LoadedGgufTokenizer> {
    let tokens = vocabulary(facts)?;
    let count = tokens.len();
    if count == 0 || u32::try_from(count).is_err() {
        return Err(error(format!(
            "GGUF WordPiece vocabulary has invalid cardinality {count}; provide a nonempty u32-addressable vocabulary"
        )));
    }
    let declared = bpe_declared_types(facts, count, true)?;
    // Generation may fall back to SEP as a stopping condition. Only the
    // actual EOS declaration authorizes removing a terminal token on decode.
    let eos_id = attributes::optional_id(facts, "tokenizer.ggml.eos_token_id", count)?;
    let sep_id =
        attributes::optional_id(facts, "tokenizer.ggml.seperator_token_id", count)?.or(eos_id);
    let cls_id = attributes::optional_id(facts, "tokenizer.ggml.bos_token_id", count)?.or(
        attributes::optional_id(facts, "tokenizer.ggml.cls_token_id", count)?,
    );
    let resolved = attributes::resolve(facts, &tokens, &declared, sep_id)?;
    let primary_eos_token_id = resolved.primary_eos_token_id;
    let types = resolved.kinds;
    let token_facts = resolved.facts;
    let unk_id = attributes::optional_id(facts, "tokenizer.ggml.unknown_token_id", count)?
        .or_else(|| tokens.iter().position(|t| t.as_ref() == "[UNK]"))
        .ok_or_else(|| {
            error(
                "GGUF WordPiece tokenizer requires a valid tokenizer.ggml.unknown_token_id or [UNK] vocabulary entry"
                    .into(),
            )
        })?;
    // Keep GGUF word starts and continuations in their original spelling.
    // Translating them to HF keys loses the initial space, exposes "##" in
    // standalone decodes and can map two distinct rows to the same key.
    let uses_gguf_phantom_space = tokens.iter().zip(types.iter().copied()).any(|(t, k)| {
        k == crate::TokenEventKind::Normal && t.starts_with('▁') && t.len() > '▁'.len_utf8()
    });
    let unk_token = tokens[unk_id].as_ref();
    let mut vocab = BTreeMap::new();
    for (id, token) in tokens.iter().enumerate() {
        if let Some(first) = vocab.insert(token.as_ref().to_owned(), id) {
            return Err(error(format!(
                "GGUF WordPiece token IDs {first} and {id} have the same spelling (unknown_token_id {unk_id}); provide a unique spelling for each vocabulary row"
            )));
        }
    }
    // GGUF WordPiece defaults to lowercasing. Accent stripping follows
    // that setting unless the file supplies its own explicit policy.
    let lowercase = flag(facts, "tokenizer.ggml.normalizer.lowercase", true)?;
    let strip_accents = flag(facts, "tokenizer.ggml.normalizer.strip_accents", lowercase)?;
    let added: Vec<Value> = tokens
        .iter()
        .zip(types.iter().copied())
        .enumerate()
        .filter(|(_, (_, kind))| {
            matches!(
                kind,
                crate::TokenEventKind::Unknown
                    | crate::TokenEventKind::Control
                    | crate::TokenEventKind::UserDefined
            )
        })
        .map(|(id, (token, kind))| {
            json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": kind.is_special(),
            })
        })
        .collect();

    let add_bos = flag(facts, "tokenizer.ggml.add_bos_token", true)?;
    let add_sep = flag(facts, "tokenizer.ggml.add_sep_token", true)?;
    let mut single = Vec::new();
    let mut pair = Vec::new();
    let mut special = Map::new();
    if add_bos && let Some(id) = cls_id {
        let tok = tokens[id].as_ref();
        special.insert(
            tok.to_owned(),
            json!({"id": tok, "ids": [id], "tokens": [tok]}),
        );
        single.push(json!({"SpecialToken": {"id": tok, "type_id": 0}}));
        pair.push(json!({"SpecialToken": {"id": tok, "type_id": 0}}));
    }
    single.push(json!({"Sequence": {"id": "A", "type_id": 0}}));
    pair.push(json!({"Sequence": {"id": "A", "type_id": 0}}));
    if add_sep && let Some(id) = sep_id {
        let tok = tokens[id].as_ref();
        special.insert(
            tok.to_owned(),
            json!({"id": tok, "ids": [id], "tokens": [tok]}),
        );
        single.push(json!({"SpecialToken": {"id": tok, "type_id": 0}}));
        pair.push(json!({"SpecialToken": {"id": tok, "type_id": 0}}));
    }
    pair.push(json!({"Sequence": {"id": "B", "type_id": 1}}));
    if add_sep && let Some(id) = sep_id {
        let tok = tokens[id].as_ref();
        pair.push(json!({"SpecialToken": {"id": tok, "type_id": 1}}));
    }
    let post_processor = if !special.is_empty() {
        json!({
            "type": "TemplateProcessing",
            "single": single,
            "pair": pair,
            "special_tokens": special,
        })
    } else {
        Value::Null
    };

    #[derive(serde::Serialize)]
    struct WordPieceModel<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        unk_token: &'a str,
        continuing_subword_prefix: &'static str,
        max_input_chars_per_word: Option<usize>,
        vocab: BTreeMap<String, usize>,
    }
    #[derive(serde::Serialize)]
    struct WordPieceDocument<'a> {
        version: &'static str,
        truncation: (),
        padding: (),
        added_tokens: Vec<Value>,
        normalizer: Value,
        pre_tokenizer: Value,
        post_processor: Value,
        decoder: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        gguf_wordpiece: Option<crate::TokenEventDecodePolicy>,
        model: WordPieceModel<'a>,
    }
    let normalizer = json!({
        "type":"GgufWordPieceNormalizer", "strip_accents":strip_accents, "lowercase":lowercase
    });
    // Isolate the BERT CJK ranges in the split itself. BertNormalizer would
    // insert spaces that the raw grammar could not distinguish from input.
    // Match llama.cpp's is_chinese_char, including the gap before U+2B920.
    const ISOLATED: &str = concat!(
        r"[[:punct:][\p{P}&&\p{Age=15.1}]",
        r"\x{3400}-\x{4DBF}\x{4E00}-\x{9FFF}\x{F900}-\x{FAFF}",
        r"\x{20000}-\x{2A6DF}\x{2A700}-\x{2B81F}\x{2B920}-\x{2CEAF}\x{2F800}-\x{2FA1F}]",
    );
    let mut splits = vec![
        json!({"type":"WhitespaceSplit"}),
        json!({"type":"Split", "pattern":{"Regex":ISOLATED},
            "behavior":"Isolated", "invert":false}),
    ];
    let clean_spaces = flag(facts, "tokenizer.ggml.clean_spaces", true)?;
    let (decoder, gguf_wordpiece) = if uses_gguf_phantom_space {
        splits.push(json!({"type": "GgufWordStart"}));
        // Decode the original row kinds before filtering hidden tokens. A
        // skipped BOS consumes the optional prefix even though it emits no bytes.
        let policy = crate::TokenEventDecodePolicy {
            token_types: types,
            add_space_prefix: flag(facts, "tokenizer.ggml.add_space_prefix", false)?,
            prepend_scheme: crate::TokenEventPrependScheme::Never,
            add_bos: add_bos && cls_id.is_some(),
            bos_token_id: cls_id.map(|id| id as u32),
            add_eos: flag(facts, "tokenizer.ggml.add_eos_token", false)? && eos_id.is_some(),
            eos_token_id: eos_id.map(|id| id as u32),
            clean_spaces,
        };
        (Value::Null, Some(policy))
    } else {
        (
            json!({"type":"WordPiece","prefix":"##","cleanup":clean_spaces}),
            None,
        )
    };
    let document = WordPieceDocument {
        version: "1.0",
        truncation: (),
        padding: (),
        added_tokens: added,
        normalizer,
        pre_tokenizer: json!({"type":"Sequence","pretokenizers":splits}),
        post_processor,
        decoder,
        gguf_wordpiece,
        model: WordPieceModel {
            kind: "WordPiece",
            unk_token,
            continuing_subword_prefix: if uses_gguf_phantom_space { "" } else { "##" },
            // llama.cpp bounds the candidate piece length, not the word length.
            max_input_chars_per_word: (!uses_gguf_phantom_space).then_some(100),
            vocab,
        },
    };
    let bytes = serde_json::to_vec(&document).map_err(|e| {
        error(format!(
            "construct GGUF WordPiece tokenizer {origin}: {e}; restore valid vocabulary facts"
        ))
    })?;
    let tokenizer = Tokenizer::from_json_bytes(&bytes, origin)?;
    Ok(super::LoadedGgufTokenizer {
        tokenizer,
        facts: token_facts,
        primary_eos_token_id,
    })
}

fn load_unigram(facts: &Facts<'_>, origin: &str) -> Result<super::LoadedGgufTokenizer> {
    let tokens = vocabulary(facts)?;
    let count = tokens.len();
    if count == 0 || u32::try_from(count).is_err() {
        return Err(error(format!(
            "GGUF Unigram vocabulary has invalid cardinality {count}; provide a nonempty u32-addressable vocabulary"
        )));
    }
    let mut scores = vec![0.0f64; count];
    if let Some(Fact::Array(array)) = facts.get("tokenizer.ggml.scores") {
        for (i, item) in array.iter().take(count).enumerate() {
            if let Ok(Fact::Float32(v)) = item
                && v.is_finite()
            {
                scores[i] = f64::from(v);
            }
        }
    }
    let declared = bpe_declared_types(facts, count, true)?;
    let eos_id = attributes::numeric_id_value(facts.get("tokenizer.ggml.eos_token_id"))
        .and_then(|id| usize::try_from(id).ok())
        .filter(|&id| id < count);
    let resolved = attributes::resolve(facts, &tokens, &declared, eos_id)?;
    let primary_eos_token_id = resolved.primary_eos_token_id;
    let types = resolved.kinds;
    let token_facts = resolved.facts;
    let unk_id = attributes::numeric_id_value(facts.get("tokenizer.ggml.unknown_token_id"))
        .and_then(|id| usize::try_from(id).ok())
        .filter(|&id| id < count)
        .ok_or_else(|| {
            error("GGUF Unigram tokenizer requires a valid tokenizer.ggml.unknown_token_id".into())
        })?;
    let added: Vec<Value> = tokens
        .iter()
        .zip(types.iter().copied())
        .enumerate()
        .filter(|(_, (_, kind))| {
            matches!(
                kind,
                crate::TokenEventKind::Unknown
                    | crate::TokenEventKind::Control
                    | crate::TokenEventKind::UserDefined
            )
        })
        .map(|(id, (token, kind))| {
            json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": kind.is_special(),
            })
        })
        .collect();
    let add_space_prefix = flag(facts, "tokenizer.ggml.add_space_prefix", true)?;
    let remove_extra_ws = flag(facts, "tokenizer.ggml.remove_extra_whitespaces", true)?;
    let add_eos = flag(facts, "tokenizer.ggml.add_eos_token", true)?;
    let mut normalizers = Vec::new();
    if let Some(Fact::Array(arr)) = facts.get("tokenizer.ggml.precompiled_charsmap")
        && !arr.is_empty()
    {
        let mut raw = Vec::with_capacity(arr.len());
        for item in arr.iter() {
            if let Ok(Fact::Uint8(b)) = item {
                raw.push(b);
            }
        }
        if !raw.is_empty() {
            normalizers.push(json!({
                "type": "Precompiled",
                "precompiled_charsmap": encode_base64(&raw),
            }));
        }
    }
    if remove_extra_ws {
        normalizers.push(json!({
            "type": "Replace",
            "pattern": {"Regex": " {2,}"},
            "content": " "
        }));
    }
    let normalizer = if normalizers.is_empty() {
        Value::Null
    } else if normalizers.len() == 1 {
        normalizers.pop().unwrap()
    } else {
        json!({"type": "Sequence", "normalizers": normalizers})
    };
    let prepend = if add_space_prefix { "always" } else { "never" };
    let post_processor = if add_eos && let Some(id) = eos_id {
        let tok = tokens[id].as_ref();
        let mut special = Map::new();
        special.insert(
            tok.to_owned(),
            json!({"id": tok, "ids": [id], "tokens": [tok]}),
        );
        json!({
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": tok, "type_id": 0}}
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": tok, "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": tok, "type_id": 0}}
            ],
            "special_tokens": special,
        })
    } else {
        Value::Null
    };
    let vocab: Vec<(&str, f64)> = tokens
        .iter()
        .zip(scores.iter().copied())
        .map(|(t, s)| (t.as_ref(), s))
        .collect();
    #[derive(serde::Serialize)]
    struct UnigramModel<'a> {
        #[serde(rename = "type")]
        kind: &'static str,
        unk_id: usize,
        vocab: Vec<(&'a str, f64)>,
        byte_fallback: bool,
    }
    #[derive(serde::Serialize)]
    struct UnigramDocument<'a> {
        version: &'static str,
        truncation: (),
        padding: (),
        added_tokens: Vec<Value>,
        normalizer: Value,
        pre_tokenizer: Value,
        post_processor: Value,
        decoder: Value,
        model: UnigramModel<'a>,
    }
    let document = UnigramDocument {
        version: "1.0",
        truncation: (),
        padding: (),
        added_tokens: added,
        normalizer,
        pre_tokenizer: json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": prepend, "split": true}),
        post_processor,
        decoder: json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": prepend, "split": true}),
        model: UnigramModel {
            kind: "Unigram",
            unk_id,
            vocab,
            byte_fallback: false,
        },
    };
    let bytes = serde_json::to_vec(&document).map_err(|e| {
        error(format!(
            "construct GGUF Unigram tokenizer {origin}: {e}; restore valid vocabulary facts"
        ))
    })?;
    let tokenizer = Tokenizer::from_json_bytes(&bytes, origin)?;
    Ok(super::LoadedGgufTokenizer {
        tokenizer,
        facts: token_facts,
        primary_eos_token_id,
    })
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod byte_bpe_profile_tests {
    use super::*;
    fn tokenizer(name: &str) -> Result<Tokenizer> {
        let p = profile(name)?;
        let mut pre = p.patterns.iter().map(|pattern| json!({"type":"Split","pattern":{"Regex":pattern},"behavior":"Isolated","invert":false})).collect::<Vec<_>>();
        let decoder = if p.byte_encode {
            pre.push(json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}));
            json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})
        } else if p.spm_metaspace {
            pre.insert(0, json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"never","split":false}));
            json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"never","split":false})
        } else {
            json!({"type":"Sequence","decoders":[]})
        };
        let document = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
            "pre_tokenizer":{"type":"Sequence","pretokenizers":pre},
            "decoder":decoder,
            "post_processor":null,"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,
            "ignore_merges":p.ignore_merges,"vocab":{"a":0,"b":1,"ab":2,"1":3,"2":4,"3":5,"123":6},"merges":[]}});
        Tokenizer::from_json_bytes(
            &serde_json::to_vec(&document).unwrap(),
            "explicit GGUF pre-tokenizer control",
        )
    }
    #[test]
    fn qwen4_profile_selects_whole_piece_before_merges_and_preserves_qwen35() -> Result<()> {
        let qwen4 = profile("qwen4")?;
        let qwen35 = profile("qwen35")?;
        assert_eq!(qwen4.patterns, qwen35.patterns);
        assert!(qwen4.ignore_merges && !qwen35.ignore_merges);
        assert!(!qwen4.add_bos && !qwen4.clean_spaces);
        // Actual vocab row ab exists but no merge path creates it. The flag
        // must change real token IDs, not just serialized metadata.
        let qwen4 = tokenizer("qwen4")?;
        assert_eq!(qwen4.encode("ab")?, vec![2]);
        assert_eq!(qwen4.decode(&[2])?, "ab");
        assert_eq!(tokenizer("qwen35")?.encode("ab")?, vec![0, 1]);
        assert!(profile("unknown-pre-profile").is_err());
        assert_eq!(tokenizer("qwen4")?.encode("ab")?, vec![2]);
        Ok(())
    }

    #[test]
    fn lfm2_profile_keeps_trained_digit_blocks_and_does_not_clean_spaces() -> Result<()> {
        let lfm2 = tokenizer("lfm2")?;
        assert_eq!(lfm2.encode("123123")?, vec![6, 6]);
        assert_eq!(lfm2.decode(&[6, 6])?, "123123");
        assert!(profile("lfm2")?.add_bos);
        assert!(!profile("lfm2")?.clean_spaces);
        assert_eq!(
            tokenizer("qwen4")?.encode("123123")?,
            vec![3, 4, 5, 3, 4, 5]
        );
        Ok(())
    }

    #[test]
    fn smaug_bpe_and_dbrx_profiles_match_llama3_regex_without_bos_or_ignore_merges() -> Result<()> {
        let llama3 = profile("llama3")?;
        let smaug = profile("smaug-bpe")?;
        let dbrx = profile("dbrx")?;
        assert_eq!(smaug.patterns, llama3.patterns);
        assert_eq!(dbrx.patterns, llama3.patterns);
        assert!(!smaug.ignore_merges && !smaug.add_bos && smaug.clean_spaces);
        assert!(!dbrx.ignore_merges && !dbrx.add_bos && !dbrx.clean_spaces);
        // `ignore_merges=false` splits `ab` into `[a, b]` instead of selecting
        // the unmerged whole piece `ab` (unlike `llama3`).
        assert_eq!(tokenizer("smaug-bpe")?.encode("ab")?, vec![0, 1]);
        assert_eq!(tokenizer("llama3")?.encode("ab")?, vec![2]);
        let gpt4o = profile("gpt-4o")?;
        assert_eq!(gpt4o.patterns, &[super::GPT4O_MARKS_BODY, r"\p{N}{1,3}"]);
        assert!(!gpt4o.ignore_merges && !gpt4o.add_bos && !gpt4o.clean_spaces);
        assert_eq!(tokenizer("gpt-4o")?.encode("ab")?, vec![0, 1]);
        assert!(profile("glm4")?.clear_default_bos && profile("inkling2")?.clear_default_bos);
        let tekken = profile("tekken")?;
        assert_eq!(tekken.patterns, &[super::TEKKEN]);
        assert!(tekken.ignore_merges && tekken.add_bos && !tekken.clean_spaces);
        // `ignore_merges=true` matches whole piece `ab` (id 2), and `add_bos=true` defaults BOS on.
        assert_eq!(tokenizer("tekken")?.encode("ab")?, vec![2]);
        // Combining marks stay inside letter runs: `"a\u{0301}b"` stays one pre-tokenized piece.
        // Byte-level UTF-8 of U+0301 is 0xCC (U+00CC 'Ì') + 0x81 (U+0123 'ģ').
        let tekken_pre = vec![
            json!({"type":"Split","pattern":{"Regex":super::TEKKEN},"behavior":"Isolated","invert":false}),
            json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}),
        ];
        let tekken_doc = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
            "pre_tokenizer":{"type":"Sequence","pretokenizers":tekken_pre},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "post_processor":null,"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,
            "ignore_merges":true,"vocab":{"a":0,"b":1,"a\u{00CC}\u{0123}b":7},"merges":[]}});
        let tekken_tok = Tokenizer::from_json_bytes(
            &serde_json::to_vec(&tekken_doc).unwrap(),
            "tekken combining-mark control",
        )?;
        assert_eq!(tekken_tok.encode("a\u{0301}b")?, vec![7]);
        // Verify every newly added llama.cpp byte-BPE profile compiles cleanly and encodes.
        for name in [
            "llama4",
            "kanana2",
            "talkie",
            "inkling2",
            "pixtral",
            "tekken-num3",
            "chatglm-bpe",
            "glm4",
            "glm5",
            "deepseek-llm",
            "deepseek-v3",
            "hunyuan-dense",
            "hy_v4",
            "joyai-llm",
            "spark2_5",
            "youtu",
            "jais-2",
            "minicpm5",
            "minimax-m2",
            "bailingmoe",
            "bailingmoe2",
            "llada-moe",
            "grok-2",
            "solar-open",
            "seed-coder",
            "exaone-moe",
            "chameleon",
            "granite-embed-multi-97m",
            "cohere2moe",
            "tiny_aya",
            "superbpe",
            "zonos3",
            "afmoe",
            "laguna",
            "mellum2",
            "k2-horizon",
            "nemotron-3.5-embed",
            "ufakzeka",
            "raon",
            "bilge",
            "jina-v1-en",
            "jina-v2-code",
            "roberta-bpe",
            "gemma4",
            "sarvam-moe",
            "domyn-small",
            "mmbert",
            "soprano",
        ] {
            let tok = tokenizer(name)?;
            assert!(
                !tok.encode("ab")?.is_empty(),
                "profile {name} must encode non-empty token IDs"
            );
        }
        Ok(())
    }
}
