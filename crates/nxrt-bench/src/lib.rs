use std::path::PathBuf;

use hf_tokenizers::Tokenizer;
use nxrt_engine::logits::{
    LlguidanceConstraint, MinPProcessor, PenaltiesProcessor, ProcessorChain, TemperatureProcessor,
    TopKProcessor, TopPProcessor,
};
use nxrt_engine::{ProcessorContext, TokenId};

pub mod decode_gap;
#[cfg(feature = "bench-native")]
pub mod model_io;
#[cfg(feature = "bench-native")]
pub mod synthetic_decoder;

pub const VOCAB_SIZE: usize = 32_000;

pub fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

pub fn tokenizer() -> Tokenizer {
    hf_tokenizers::from_file(fixture_path("tiny-llm").join("tokenizer.json"))
        .expect("committed tiny tokenizer must load")
}

/// Encode one already-rendered prompt. Keep configured padding and truncation,
/// but don't let the postprocessor add a second set of control tokens.
pub fn encode_prompt(
    tokenizer: &Tokenizer,
    prompt: &str,
) -> anyhow::Result<hf_tokenizers::Encoding> {
    let encodings = tokenizer
        .encode(prompt, &hf_tokenizers::EncodeOptions::no_specials())
        .wait()
        .map_err(|err| anyhow::anyhow!("encode benchmark prompt: {err}"))?;
    let count = encodings.len();
    let [encoding] = <[_; 1]>::try_from(encodings).map_err(|_| {
        anyhow::anyhow!("expected one encoding for one benchmark prompt, got {count}")
    })?;
    Ok(encoding)
}

pub fn synthetic_logits() -> Vec<f32> {
    (0..VOCAB_SIZE)
        .map(|index| ((index * 17 % 997) as f32 - 498.0) / 73.0)
        .collect()
}

const fn fixture_tokens<const N: usize>(modulus: TokenId) -> [TokenId; N] {
    let mut result = [0; N];
    let mut i = 0;
    while i < N {
        result[i] = i as TokenId % modulus;
        i += 1;
    }
    result
}
const PROMPT_CONTEXT: [TokenId; 128] = fixture_tokens(97);
const GENERATED_CONTEXT: [TokenId; 64] = fixture_tokens(31);
pub fn processor_context() -> ProcessorContext<'static> {
    ProcessorContext {
        prompt_tokens: &PROMPT_CONTEXT,
        generated_tokens: &GENERATED_CONTEXT,
        generated_text: "hello world hello world hello world hello world hello world hello world hello world hello world ",
        step: 64,
    }
}

pub fn logit_processor_chain() -> ProcessorChain {
    let mut chain = ProcessorChain::new(nxrt_engine::ProcessorAllocationScope::standalone(
        1024 * 1024 * 1024,
    ));
    chain.add(Box::new(PenaltiesProcessor {
        repetition_penalty: 1.1,
        frequency_penalty: 0.2,
        presence_penalty: 0.1,
        window: None,
    }));
    chain.add(Box::new(TemperatureProcessor {
        temperature: 0.8,
        dynamic: None,
    }));
    chain.add(Box::new(TopKProcessor { top_k: 50 }));
    chain.add(Box::new(TopPProcessor { top_p: 0.9 }));
    chain.add(Box::new(MinPProcessor { min_p: 0.05 }));
    chain
}

pub fn grammar_constraint(
    tokenizer: &Tokenizer,
    scope: &nxrt_engine::ProcessorAllocationScope,
    max_history_tokens: usize,
) -> LlguidanceConstraint {
    let vocab = tokenizer.get_vocab(true);
    let mut token_texts = vec![None; tokenizer.get_vocab_size(false)];
    for (text, id) in vocab {
        if let Some(slot) = token_texts.get_mut(id as usize) {
            *slot = Some(text);
        }
    }
    LlguidanceConstraint::from_token_texts(
        nxrt_engine::logits::GrammarConstraintKind::Regex,
        "hello( world)*",
        &token_texts,
        Some(3),
        scope,
        max_history_tokens,
    )
    .expect("tiny tokenizer must support the benchmark grammar")
}

#[cfg(test)]
mod tokenizer_tests {
    use super::*;

    #[test]
    fn configured_padding_and_truncation_survive_prompt_encoding() -> anyhow::Result<()> {
        let mut document: serde_json::Value = serde_json::from_slice(&std::fs::read(
            fixture_path("tiny-llm").join("tokenizer.json"),
        )?)?;
        document["padding"] = serde_json::json!({
            "strategy":{"Fixed":4}, "direction":"Left", "pad_to_multiple_of":null,
            "pad_id":0, "pad_type_id":0, "pad_token":"<pad>"
        });
        document["truncation"] = serde_json::json!({
            "max_length":4, "direction":"Right", "strategy":"LongestFirst", "stride":0
        });
        let bytes = serde_json::to_vec(&document)?;
        let runtime = nxrt_model_io::Tokenizer::from_json_bytes(&bytes, "padded tokenizer")?;
        let upstream = hf_tokenizers::from_bytes(&bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
        for (text, expected) in [
            ("hello world", [0, 0, 4, 5]),
            ("the quick brown fox jumps", [6, 7, 8, 9]),
        ] {
            assert_eq!(
                runtime.encode_with_options(text, Default::default())?,
                expected
            );
            assert_eq!(encode_prompt(&upstream, text)?.ids(), expected);
        }
        Ok(())
    }

    #[test]
    fn rendered_prompts_match_the_runtime_without_extra_special_tokens() {
        let upstream = tokenizer();
        let runtime =
            nxrt_model_io::Tokenizer::from_file(fixture_path("tiny-llm").join("tokenizer.json"))
                .unwrap();
        for text in ["", "hello world", "the quick brown fox.", "hello, 世界!"] {
            let encoding = encode_prompt(&upstream, text).unwrap();
            let ids = runtime
                .encode_with_options(text, Default::default())
                .unwrap();
            assert_eq!(encoding.ids(), ids, "{text:?}");
            assert_eq!(
                upstream
                    .decode(&ids, &hf_tokenizers::DecodeOptions::keep_specials())
                    .unwrap(),
                runtime.decode_with_special_tokens(&ids).unwrap(),
                "{text:?}"
            );
        }
        assert_ne!(
            encode_prompt(&upstream, "hello").unwrap().ids(),
            runtime.encode("hello").unwrap()
        );
    }
}
