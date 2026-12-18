use criterion::{
    BatchSize, BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main,
};
use nxrt_bench::{
    grammar_constraint, logit_processor_chain, processor_context, synthetic_logits, tokenizer,
};
use nxrt_engine::logits::{
    Constraint, LogitProcessor, MinPProcessor, TokenCandidate, TopKProcessor, TopPProcessor,
};
use nxrt_engine::{CategoricalSampler, GreedySampler, Sampler};
use nxrt_kv::{KvCacheOps, PagedKvCache};

fn tokenization(c: &mut Criterion) {
    let tokenizer = tokenizer();
    let text = "the quick brown fox jumps over the lazy dog. ".repeat(128);
    let encoded = nxrt_bench::encode_prompt(&tokenizer, &text).unwrap();
    let token_ids = encoded.ids().repeat(128);
    let mut group = c.benchmark_group("tokenization");

    group.throughput(Throughput::Elements(encoded.len() as u64));
    group.bench_function("encode_tokens_per_second", |b| {
        b.iter(|| nxrt_bench::encode_prompt(&tokenizer, black_box(text.as_str())).unwrap())
    });

    group.throughput(Throughput::Elements(token_ids.len() as u64));
    group.bench_function("decode_tokens_per_second", |b| {
        b.iter(|| {
            tokenizer
                .decode(
                    black_box(&token_ids),
                    &hf_tokenizers::DecodeOptions::keep_specials(),
                )
                .unwrap()
        })
    });
    group.finish();
}

fn sampling(c: &mut Criterion) {
    let scope = nxrt_engine::ProcessorAllocationScope::standalone(1024 * 1024 * 1024);
    let logits = synthetic_logits();
    let context = processor_context();
    let mut group = c.benchmark_group("sampling_latency");
    group.throughput(Throughput::Elements(1));

    group.bench_function("greedy_per_token", |b| {
        let mut sampler = GreedySampler;
        b.iter(|| sampler.sample(black_box(&logits), black_box(&context), &scope))
    });

    let policies: [(&str, Box<dyn LogitProcessor>); 3] = [
        ("top_k_per_token", Box::new(TopKProcessor { top_k: 50 })),
        ("top_p_per_token", Box::new(TopPProcessor { top_p: 0.9 })),
        ("min_p_per_token", Box::new(MinPProcessor { min_p: 0.05 })),
    ];
    for (name, processor) in policies {
        group.bench_function(name, |b| {
            let mut sampler = CategoricalSampler::new(0.42);
            b.iter_batched(
                || logits.clone(),
                |mut work| {
                    processor
                        .process_benchmark(&mut work, &context, &scope)
                        .expect("benchmark logits must process");
                    sampler.sample(black_box(&work), black_box(&context), &scope)
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn full_sort_top_k(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    let mut ranked: Vec<_> = logits
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, value)| !value.is_nan())
        .collect();
    ranked.sort_unstable_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap()
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut kept = vec![false; logits.len()];
    for &(id, _) in ranked.iter().take(top_k) {
        kept[id] = true;
    }
    for (id, logit) in logits.iter_mut().enumerate() {
        if !kept[id] {
            *logit = f32::NEG_INFINITY;
        }
    }
}

fn full_sort_top_p(logits: &mut [f32], top_p: f32) {
    if !top_p.is_finite() || top_p >= 1.0 || logits.is_empty() {
        return;
    }
    let maximum_logit = logits
        .iter()
        .copied()
        .filter(|value| !value.is_nan())
        .fold(f32::NEG_INFINITY, f32::max);
    if !maximum_logit.is_finite() {
        return;
    }
    let weights: Vec<_> = logits
        .iter()
        .map(|&logit| {
            if logit.is_nan() {
                0.0
            } else {
                (logit - maximum_logit).exp()
            }
        })
        .collect();
    let total: f32 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return;
    }
    let probabilities = weights
        .into_iter()
        .enumerate()
        .map(|(index, weight)| (index, weight / total));
    let mut ranked: Vec<_> = probabilities.collect();
    ranked.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });

    let cutoff = top_p.max(0.0);
    let mut cumulative = 0.0_f32;
    let mut keep_count = 0;
    for &(_, probability) in &ranked {
        keep_count += 1;
        cumulative += probability;
        if cumulative >= cutoff {
            break;
        }
    }
    for &(index, _) in ranked.iter().skip(keep_count) {
        logits[index] = f32::NEG_INFINITY;
    }
}

fn qwen3_sampling_logits() -> Vec<f32> {
    const VOCAB_SIZE: usize = 151_936;
    (0..VOCAB_SIZE)
        .map(|index| {
            let mixed = index.wrapping_mul(1_103_515_245).wrapping_add(12_345) % 1_048_573;
            mixed as f32 / 65_536.0 - 8.0
        })
        .collect()
}

fn qwen3_sampling_processors(c: &mut Criterion) {
    let scope = nxrt_engine::ProcessorAllocationScope::standalone(1024 * 1024 * 1024);
    let logits = qwen3_sampling_logits();
    let context = processor_context();
    let top_k = TopKProcessor { top_k: 20 };
    let top_p = TopPProcessor { top_p: 0.95 };

    let mut top_k_logits = logits.clone();
    top_k
        .process_benchmark(&mut top_k_logits, &context, &scope)
        .expect("benchmark logits must process");

    let mut group = c.benchmark_group("qwen3_sampling_processors");
    group.throughput(Throughput::Elements(1));
    group.bench_function("top_k_full_sort_baseline", |b| {
        b.iter_batched(
            || logits.clone(),
            |mut work| full_sort_top_k(black_box(&mut work), 20),
            BatchSize::SmallInput,
        )
    });
    group.bench_function("top_k_partial_selection", |b| {
        b.iter_batched(
            || logits.clone(),
            |mut work| {
                top_k
                    .process_benchmark(black_box(&mut work), black_box(&context), &scope)
                    .expect("benchmark logits must process")
            },
            BatchSize::SmallInput,
        )
    });
    group.bench_function("top_p_full_sort_after_top_k_baseline", |b| {
        b.iter_batched(
            || top_k_logits.clone(),
            |mut work| full_sort_top_p(black_box(&mut work), 0.95),
            BatchSize::SmallInput,
        )
    });
    group.bench_function("top_p_fast_after_top_k", |b| {
        b.iter_batched(
            || top_k_logits.clone(),
            |mut work| {
                top_p
                    .process_benchmark(black_box(&mut work), black_box(&context), &scope)
                    .expect("benchmark logits must process")
            },
            BatchSize::SmallInput,
        )
    });
    group.bench_function("top_k_top_p_full_sort_baseline", |b| {
        b.iter_batched(
            || logits.clone(),
            |mut work| {
                full_sort_top_k(black_box(&mut work), 20);
                full_sort_top_p(black_box(&mut work), 0.95);
            },
            BatchSize::SmallInput,
        )
    });
    group.bench_function("top_k_top_p_fast", |b| {
        b.iter_batched(
            || logits.clone(),
            |mut work| {
                top_k
                    .process_benchmark(black_box(&mut work), black_box(&context), &scope)
                    .expect("benchmark logits must process");
                top_p
                    .process_benchmark(black_box(&mut work), black_box(&context), &scope)
                    .expect("benchmark logits must process");
            },
            BatchSize::SmallInput,
        )
    });
    group.finish();
}

fn kv_cache(c: &mut Criterion) {
    const TOKENS: usize = 256;
    const PAGE_SIZE: usize = 16;
    let mut cache = PagedKvCache::new(PAGE_SIZE, 64);
    let mut group = c.benchmark_group("kv_cache");
    group.throughput(Throughput::Elements((TOKENS / PAGE_SIZE) as u64));
    group.bench_function("alloc_dealloc_pages", |b| {
        b.iter(|| {
            let sequence = cache.create_sequence();
            cache.append(sequence, TOKENS).unwrap();
            cache.remove(sequence).unwrap();
        })
    });
    group.finish();
}

fn logit_processing(c: &mut Criterion) {
    let logits = synthetic_logits();
    let context = processor_context();
    let chain = logit_processor_chain();
    let mut group = c.benchmark_group("logit_processing");
    group.throughput(Throughput::Elements(1));
    group.bench_function(
        format!("{}_processor_chain_per_step", chain.names().len()),
        |b| {
            b.iter_batched(
                || logits.clone(),
                |mut work| {
                    chain
                        .process(black_box(&mut work), black_box(&context))
                        .expect("benchmark logits must process")
                },
                BatchSize::SmallInput,
            )
        },
    );
    group.finish();
}

fn grammar_masking(c: &mut Criterion) {
    let tokenizer = tokenizer();
    let scope = nxrt_engine::ProcessorAllocationScope::standalone(8 * 1024 * 1024);
    // This workload repeatedly queries an empty committed prefix.
    let constraint = grammar_constraint(&tokenizer, &scope, 0);
    let vocab = tokenizer.get_vocab(true);
    let mut token_texts = vec![String::new(); tokenizer.get_vocab_size(false)];
    for (text, id) in vocab {
        if let Some(slot) = token_texts.get_mut(id as usize) {
            *slot = text;
        }
    }
    let candidates = token_texts
        .iter()
        .enumerate()
        .map(|(token_id, text)| TokenCandidate {
            token_id: token_id as u32,
            text: text.as_str(),
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    // This case measures a cached query at a valid grammar position. Sampler
    // history fixtures are arbitrary token ids and are not a grammar prefix.
    let context = nxrt_engine::ProcessorContext::default();
    let source = nxrt_engine::TokenCandidateSource::from_slice(&candidates);
    let mut mask = scope
        .allocate::<bool>(
            candidates.len(),
            nxrt_engine::ProcessorAllocationRole::Scratch,
        )
        .unwrap();
    let mut prepared = constraint.prepare(&context, &scope).unwrap();
    constraint
        .allowed_next_tokens(&context, source, mask.as_mut_slice(), &mut prepared)
        .expect("valid grammar benchmark context");
    assert!(
        mask.iter().any(|allowed| *allowed),
        "grammar benchmark must have a selectable token"
    );
    let mut group = c.benchmark_group("grammar_masking");
    group.throughput(Throughput::Elements(1));
    group.bench_with_input(
        BenchmarkId::new("llguidance_cached_mask", candidates.len()),
        &source,
        |b, source| {
            b.iter(|| {
                let mut prepared = constraint.prepare(&context, &scope).unwrap();
                constraint
                    .allowed_next_tokens(
                        black_box(&context),
                        black_box(*source),
                        mask.as_mut_slice(),
                        &mut prepared,
                    )
                    .expect("valid grammar benchmark context");
                black_box(mask.as_slice());
            })
        },
    );
    group.finish();
}

criterion_group!(
    benches,
    tokenization,
    sampling,
    qwen3_sampling_processors,
    kv_cache,
    logit_processing,
    grammar_masking
);
criterion_main!(benches);

// The benchmark executes the same required prepare/consume contract as Engine;
// its finite allocation scope is explicit and remains outside timed setup.
trait BenchmarkProcessor: nxrt_engine::logits::LogitProcessor {
    fn process_benchmark(
        &self,
        logits: &mut [f32],
        context: &nxrt_engine::ProcessorContext,
        scope: &nxrt_engine::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        let mut workspace = self.prepare(logits.len(), context, scope)?;
        self.process(logits, context, &mut workspace)
    }
}
impl<P: nxrt_engine::logits::LogitProcessor + ?Sized> BenchmarkProcessor for P {}
