use std::path::PathBuf;

use onnx_genai_engine::logits::{
    LlguidanceConstraint, MinPProcessor, PenaltiesProcessor, ProcessorChain, TemperatureProcessor,
    TopKProcessor, TopPProcessor,
};
use onnx_genai_engine::{ProcessorContext, TokenId};
use tokenizers::Tokenizer;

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
    Tokenizer::from_file(fixture_path("tiny-llm").join("tokenizer.json"))
        .expect("committed tiny tokenizer must load")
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
    let mut chain = ProcessorChain::new(onnx_genai_engine::ProcessorAllocationScope::standalone(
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
    scope: &onnx_genai_engine::ProcessorAllocationScope,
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
        onnx_genai_engine::logits::GrammarConstraintKind::Regex,
        "hello( world)*",
        &token_texts,
        Some(3),
        scope,
        max_history_tokens,
    )
    .expect("tiny tokenizer must support the benchmark grammar")
}
