use super::*;
use onnx_runtime_memory_api::Tier;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Observed(Arc<AtomicUsize>);
impl Constraint for Observed {
    fn allowed_next_tokens(
        &self,
        context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        mask: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        candidates.validate_mask(mask)?;
        prepared.begin(context)?;
        self.0.fetch_add(1, Ordering::Relaxed);
        mask.fill(true);
        Ok(())
    }
    fn name(&self) -> &str {
        "observed_mask"
    }
}
#[test]
fn prepared_constraint_mask_quota_denial_precedes_parser_callback_and_earlier_logits_bias() {
    let scope = ProcessorAllocationScope::standalone(1);
    let calls = Arc::new(AtomicUsize::new(0));
    let mut chain = ProcessorChain::new(scope);
    chain.add(Box::new(LogitBiasProcessor {
        biases: std::collections::BTreeMap::from([(0, LogitBias::Add(1.))]),
    }));
    chain.add_constraint(
        Box::new(Observed(calls.clone())),
        vec![Some("a".into()), Some("b".into())],
        vec![],
    );
    let mut logits = [2., 3.];
    let original = logits;
    let error = chain
        .process(&mut logits, &ProcessorContext::default())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("prepare sampling stage 'observed_mask'"),
        "{error:#}"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(logits, original);
}
#[test]
fn llguidance_committed_history_is_staged_bounded_and_retryable_after_pressure_release() {
    let scope = ProcessorAllocationScope::standalone(24);
    let texts = vec![Some("a".into()), Some("b".into()), Some("<eos>".into())];
    let constraint = LlguidanceConstraint::from_token_texts(
        GrammarConstraintKind::Regex,
        "a*",
        &texts,
        Some(2),
        &scope,
        3,
    )
    .unwrap();
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        0,
        "a logical history bound is not an eager capacity allocation"
    );
    let source = TokenCandidateSource::vocabulary(&texts, &[2], 3).unwrap();
    let mut mask = scope
        .allocate::<bool>(3, ProcessorAllocationRole::Scratch)
        .unwrap();
    let blocker = scope
        .allocate::<u8>(16, ProcessorAllocationRole::Scratch)
        .unwrap();
    let failure = constraint
        .prepare(
            &ProcessorContext {
                generated_tokens: &[0, 0],
                ..Default::default()
            },
            &scope,
        )
        .err()
        .expect("new twelve-byte history must be refused under real pressure");
    assert!(format!("{failure:#}").contains("admit llguidance committed token history"));
    assert_eq!(constraint.inner.lock().unwrap().committed_tokens.len(), 0);
    assert_eq!(scope.memory_governor().used(Tier::Host), 19);
    drop(blocker);
    let context = ProcessorContext {
        generated_tokens: &[0],
        ..Default::default()
    };
    let mut prepared = constraint.prepare(&context, &scope).unwrap();
    assert_eq!(scope.memory_governor().used(Tier::Host), 11);
    assert_eq!(
        constraint.inner.lock().unwrap().committed_tokens.len(),
        0,
        "prepare must not publish replacement capacity"
    );
    assert!(
        constraint
            .allowed_next_tokens(
                &ProcessorContext {
                    generated_tokens: &[1],
                    ..Default::default()
                },
                source,
                mask.as_mut_slice(),
                &mut prepared
            )
            .is_err()
    );
    let other = LlguidanceConstraint::from_token_texts(
        GrammarConstraintKind::Regex,
        "a*",
        &texts,
        Some(2),
        &scope,
        3,
    )
    .unwrap();
    assert!(
        other
            .allowed_next_tokens(&context, source, mask.as_mut_slice(), &mut prepared)
            .is_err()
    );
    constraint
        .allowed_next_tokens(&context, source, mask.as_mut_slice(), &mut prepared)
        .unwrap();
    assert_eq!(mask.as_slice(), &[true, false, true]);
    let pointer = constraint.inner.lock().unwrap().committed_tokens.as_ptr();
    let failure = constraint
        .prepare(
            &ProcessorContext {
                generated_tokens: &[0, 0, 0, 0],
                ..Default::default()
            },
            &scope,
        )
        .err()
        .expect("explicit bounded request cannot exceed its declared history bound");
    assert!(format!("{failure:#}").contains("explicit limit 3"));
    assert_eq!(constraint.inner.lock().unwrap().committed_len, 1);
    assert_eq!(
        constraint.inner.lock().unwrap().committed_tokens.as_ptr(),
        pointer
    );
    assert_eq!(mask.as_slice(), &[true, false, true]);
    let context = ProcessorContext {
        generated_tokens: &[0, 0],
        ..Default::default()
    };
    let mut prepared = constraint.prepare(&context, &scope).unwrap();
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        23,
        "real old+new history backing must coexist before consume"
    );
    constraint
        .allowed_next_tokens(&context, source, mask.as_mut_slice(), &mut prepared)
        .unwrap();
    assert_eq!(scope.memory_governor().used(Tier::Host), 15);
    assert_eq!(mask.as_slice(), &[true, false, true]);
    assert!(
        constraint
            .allowed_next_tokens(&context, source, mask.as_mut_slice(), &mut prepared)
            .is_err()
    );
    drop(mask);
    drop(other);
    drop(constraint);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
}

struct SharedConstraint(Arc<LlguidanceConstraint>);
impl Constraint for SharedConstraint {
    fn prepare(
        &self,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        self.0.prepare(context, scope)
    }
    fn allowed_next_tokens(
        &self,
        context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        mask: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        self.0
            .allowed_next_tokens(context, candidates, mask, prepared)
    }
    fn name(&self) -> &str {
        self.0.name()
    }
}
#[test]
fn later_chain_refusal_releases_unpublished_constraint_history_and_retry_uses_original_state() {
    let required = 3 + 8 + 3 * std::mem::size_of::<usize>();
    let scope = ProcessorAllocationScope::standalone((required + 8) as u64);
    let texts = vec![Some("a".into()), Some("b".into()), Some("<eos>".into())];
    let constraint = Arc::new(
        LlguidanceConstraint::from_token_texts(
            GrammarConstraintKind::Regex,
            "a*",
            &texts,
            Some(2),
            &scope,
            usize::MAX,
        )
        .unwrap(),
    );
    let mut chain = ProcessorChain::new(scope.clone());
    chain.add_constraint(
        Box::new(SharedConstraint(constraint.clone())),
        texts,
        vec![2],
    );
    chain.add(Box::new(PenaltiesProcessor {
        repetition_penalty: 1.1,
        ..Default::default()
    }));
    let blocker = scope
        .allocate::<u8>(9, ProcessorAllocationRole::Scratch)
        .unwrap();
    let context = ProcessorContext {
        generated_tokens: &[0],
        ..Default::default()
    };
    let mut logits = [1., 2., 3.];
    assert!(chain.process(&mut logits, &context).is_err());
    assert_eq!(logits, [1., 2., 3.]);
    assert_eq!(constraint.inner.lock().unwrap().committed_tokens.len(), 0);
    assert_eq!(constraint.inner.lock().unwrap().committed_len, 0);
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        9,
        "later refusal must release both mask and staged history, preserving old occupancy"
    );
    drop(blocker);
    chain.process(&mut logits, &context).unwrap();
    assert_eq!(constraint.inner.lock().unwrap().committed_len, 1);
    assert_eq!(constraint.inner.lock().unwrap().committed_tokens.len(), 2);
    drop(chain);
    drop(constraint);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
}

#[test]
fn staged_constraint_advance_binds_only_one_unchanged_prefix_without_future_token_reservation() {
    let scope = ProcessorAllocationScope::standalone(7);
    let texts = vec![Some("a".into()), Some("b".into()), Some("<eos>".into())];
    let constraint = LlguidanceConstraint::from_token_texts(
        GrammarConstraintKind::Regex,
        "a",
        &texts,
        Some(2),
        &scope,
        usize::MAX,
    )
    .unwrap()
    .with_completion_only_eos(vec![2]);
    let previous = ProcessorContext::default();
    let mut prepared = constraint.prepare_advance(&previous, &scope).unwrap();
    assert!(
        prepared.validate_context(&previous).is_err(),
        "an unbound future proof cannot consume the old context"
    );
    let mut mask = scope
        .allocate::<bool>(3, ProcessorAllocationRole::Scratch)
        .unwrap();
    assert_eq!(scope.memory_governor().used(Tier::Host), 7);
    let invalid = ProcessorContext {
        generated_tokens: &[0, 0],
        step: 2,
        ..Default::default()
    };
    assert!(prepared.bind_successor(&invalid).is_err());
    let next = ProcessorContext {
        generated_tokens: &[0],
        step: 1,
        ..Default::default()
    };
    prepared.bind_successor(&next).unwrap();
    assert!(
        prepared.bind_successor(&next).is_err(),
        "binding is single use"
    );
    let candidates = TokenCandidateSource::vocabulary(&texts, &[2], 3).unwrap();
    constraint
        .allowed_next_tokens(&next, candidates, mask.as_mut_slice(), &mut prepared)
        .unwrap();
    assert!(mask[2]);
    assert_eq!(
        constraint.inner.lock().unwrap().committed_tokens.len(),
        1,
        "completion synchronizes one emitted token without reserving the next token's doubled capacity"
    );
    assert_eq!(scope.memory_governor().used(Tier::Host), 7);

    let context = ProcessorContext {
        generated_tokens: &[0],
        step: 1,
        ..Default::default()
    };
    let mut proof = crate::PreparedConstraint::empty(&context, &scope).for_successor(&context);
    let changed_prefix = ProcessorContext {
        generated_tokens: &[1],
        step: 1,
        ..Default::default()
    };
    assert!(proof.bind_successor(&changed_prefix).is_err());
    let changed_text = ProcessorContext {
        generated_text: "different",
        ..context
    };
    assert!(proof.bind_successor(&changed_text).is_err());
    proof.bind_successor(&context).unwrap();
}
