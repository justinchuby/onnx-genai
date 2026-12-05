//! Bounded acceptance driver: original full-vocab GGUF and official vectors.
//! This proves tokenizer modes, not a complete Rust chat encoder/model.
use onnx_genai_metadata::TokenizerArtifactFormat;
use onnx_genai_model_io::{TokenizationOptions, Tokenizer, TokenizerAsset};
use serde_json::{Value, json};
use std::{fs, io::Write, path::PathBuf};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn require(ok: bool, message: impl std::fmt::Display) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(std::io::Error::other(message.to_string()).into())
    }
}
fn ids(value: &Value) -> Result<Vec<u32>> {
    Ok(serde_json::from_value(value.clone())?)
}
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    require(
        args.len() == 4,
        "usage: gguf_tokenizer_vector_proof <full-vocab.gguf> <official-vectors.json> <original-compat-tokenizer.json> <new-receipt.json>",
    )?;
    let gguf = PathBuf::from(&args[0]);
    let source = fs::read(&gguf)?;
    let vectors: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let tokenizer = TokenizerAsset {
        path: gguf.clone(),
        format: TokenizerArtifactFormat::GgufVocabulary,
    }
    .load()?;
    let compat_bytes = fs::read(&args[2])?;
    let compat = Tokenizer::from_json_bytes(&compat_bytes, &args[2])?;
    let mut ordinary = 0;
    let mut known_controls = 0;
    let mut unsupported_reserved = Vec::new();
    for case in vectors["ordinary"]
        .as_array()
        .ok_or("official ordinary vector array missing")?
    {
        let text = case["text"].as_str().ok_or("ordinary text missing")?;
        let expected = ids(&case["ids"])?;
        let actual = tokenizer.encode_with_options(
            text,
            TokenizationOptions {
                add_special: false,
                parse_special: false,
            },
        )?;
        require(
            actual == expected,
            format!(
                "GGUF ordinary IDs differ for {text:?}: actual={actual:?}, official={expected:?}"
            ),
        )?;
        require(
            tokenizer.decode_with_special_tokens(&actual)? == text,
            format!("GGUF ordinary text roundtrip differs for {text:?}"),
        )?;
        ordinary += 1;
        let expected_special = ids(&case["allowed_special_ids"])?;
        let actual_special = tokenizer.encode_with_options(
            text,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )?;
        // Native creates names for all reserved slots; published GGUF converter
        // explicitly stores unknown slots as UNUSED [PAD{id}], not aliases.
        if text == "<|reserved_token_248319|>" {
            require(
                expected_special == [248319] && actual_special != expected_special,
                "expected original native reserved spelling vs actual GGUF-unused distinction",
            )?;
            unsupported_reserved.push(json!({"text":text,"native_ids":expected_special,"gguf_ids":actual_special,"reason":"source converter represents unnamed row as UNUSED [PAD248319]; no alias invented"}));
        } else {
            require(
                actual_special == expected_special,
                format!("GGUF declared-control IDs differ for {text:?}"),
            )?;
            known_controls += 1;
        }
    }
    let mut chats = 0;
    for case in vectors["chat"]
        .as_array()
        .ok_or("official chat vector array missing")?
    {
        let mut actual = Vec::new();
        let segments = case["segments"]
            .as_array()
            .ok_or("official segments missing")?;
        require(
            !segments.is_empty(),
            "official native chat case needs actual segments; an empty segment array is not a mode-consumption proof",
        )?;
        for segment in segments {
            actual.extend(
                tokenizer.encode_with_options(
                    segment["text"].as_str().ok_or("segment text missing")?,
                    TokenizationOptions {
                        add_special: false,
                        parse_special: segment["allow_special"]
                            .as_bool()
                            .ok_or("segment policy missing")?,
                    },
                )?,
            );
        }
        let expected = ids(&case["ids"])?;
        require(
            actual == expected,
            format!(
                "GGUF per-segment tokenizer modes differ for {}: actual={actual:?}, official={expected:?}",
                case["name"]
            ),
        )?;
        require(
            tokenizer.decode_with_special_tokens(&actual)?
                == case["flat_text"]
                    .as_str()
                    .ok_or("official flattened text missing")?,
            "chat decoded text differs",
        )?;
        if case["name"] == "high_injection" {
            let flat = tokenizer.encode_with_options(
                case["flat_text"].as_str().unwrap(),
                TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )?;
            require(
                flat != actual,
                "flat special parsing must expose the actual native segmented difference",
            )?;
        }
        chats += 1;
    }
    let mut compat_cases = 0;
    for case in vectors["hf_compatibility"]
        .as_array()
        .ok_or("compatibility vectors missing")?
    {
        let actual = compat.encode_with_options(
            case["text"].as_str().ok_or("compat text missing")?,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )?;
        require(
            actual == ids(&case["ids"])?,
            format!(
                "Rust original compatibility JSON IDs differ: {}",
                case["text"]
            ),
        )?;
        require(
            compat.decode_with_special_tokens(&actual)?
                == case["decode"].as_str().ok_or("compat decode missing")?,
            "compatibility JSON decode differs",
        )?;
        compat_cases += 1;
    }
    require(
        ordinary > 0 && known_controls > 0 && chats > 0 && compat_cases > 0,
        "tokenizer proof requires nonempty ordinary/control, native-segment and compatibility vector cohorts; provide actual reference vectors rather than empty arrays",
    )?;
    require(
        fs::read(&gguf)? == source,
        "original tokenizer-only GGUF changed",
    )?;
    require(
        fs::read(&args[2])? == compat_bytes,
        "original compatibility JSON changed",
    )?;
    let mut receipt = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[3])?;
    receipt.write_all(&serde_json::to_vec_pretty(
            &json!({"status":"passed","ordinary_cases":ordinary,"declared_control_cases":known_controls,"native_segment_consumption_cases":chats,"hf_compatibility_cases":compat_cases,"reserved_source_difference_controls":unsupported_reserved,"gguf_source_bytes":source.len(),"compatibility_source_bytes":compat_bytes.len(),"source_unchanged":true,"scope":"tokenizer mode consumer over full original vocabulary; NOT Rust chat protocol construction/model execution"}),
        )?)?;
    Ok(())
}
