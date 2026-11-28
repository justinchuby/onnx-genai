//! Tests of the actual algorithms and quota ordering, not an inference mock.
use super::*;
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor};
use std::sync::Arc;

#[test]
fn chain_preflight_refusal_preserves_logits_and_sampling_rng_before_earlier_bias() {
    let scope = ProcessorAllocationScope::standalone((4 * std::mem::size_of::<usize>() - 1) as u64);
    let mut chain = ProcessorChain::new(scope);
    chain.add(Box::new(LogitBiasProcessor {
        biases: std::collections::BTreeMap::from([(0, LogitBias::Add(5.0))]),
    }));
    chain.add(Box::new(PenaltiesProcessor {
        repetition_penalty: 1.1,
        ..Default::default()
    }));
    let context = ProcessorContext::default();
    let mut logits = [1., 2., 3., 4.];
    let before = logits;
    let mut rng = crate::sampling::SamplingRng::new(Some(37));
    let mut original = rng.clone();
    let options = crate::GenerateOptions {
        greedy: false,
        ..Default::default()
    };
    let error = crate::processors::select_next_token_with_rng(
        &mut logits,
        &context,
        &options,
        &chain,
        &mut rng,
    )
    .unwrap_err();
    assert!(format!("{error:#}").contains("prepare sampling stage 'penalties'"));
    assert_eq!(logits.map(f32::to_bits), before.map(f32::to_bits));
    assert_eq!(
        rng.value_for(&options).to_bits(),
        original.value_for(&options).to_bits()
    );
}

struct Shared<P>(Arc<P>);
impl<P: LogitProcessor> LogitProcessor for Shared<P> {
    fn prepare(
        &self,
        len: usize,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        self.0.prepare(len, context, scope)
    }
    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        self.0.process(logits, context, workspace)
    }
    fn name(&self) -> &str {
        self.0.name()
    }
}
#[test]
fn failed_late_preflight_preserves_mirostat_probability_owner_and_xtc_rng_then_retries() {
    let limit = 16
        + 48
        + (16 + 4 * std::mem::size_of::<usize>())
        + (16 + 4 * std::mem::size_of::<bool>())
        + 4 * std::mem::size_of::<usize>()
        - 4;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        limit as u64,
        0,
    )));
    let manager = onnx_runtime_memory_governor::ProcessMemoryManager::new().unwrap();
    let scope = ProcessorAllocationScope::external_host(books.clone(), &manager).unwrap();
    let mirostat = Arc::new(MirostatProcessor::new(2., 0.1, MirostatVersion::V2));
    let xtc = Arc::new(XtcProcessor::new(1., 0.1, Some(7)));
    let mut chain = ProcessorChain::new(scope.clone());
    chain.add(Box::new(Shared(mirostat.clone())));
    let context = ProcessorContext::default();
    chain.process(&mut [0.1, 0.3, 0.6, 0.9], &context).unwrap();
    let previous = mirostat
        .state
        .lock()
        .unwrap()
        .previous_step
        .as_ref()
        .unwrap()
        .probabilities
        .as_ptr();
    let before_mu = mirostat.current_mu();
    let mut original_rng = xtc.rng.lock().unwrap().clone();
    chain.add(Box::new(Shared(xtc.clone())));
    chain.add(Box::new(PenaltiesProcessor {
        repetition_penalty: 1.1,
        ..Default::default()
    }));
    let blocker = scope
        .allocate::<u8>(48, ProcessorAllocationRole::Scratch)
        .unwrap();
    let used = books.used(Tier::Host);
    let mut logits = [0.9, 0.6, 0.3, 0.1];
    let before = logits;
    assert!(chain.process(&mut logits, &context).is_err());
    assert_eq!(logits.map(f32::to_bits), before.map(f32::to_bits));
    assert_eq!(mirostat.current_mu().to_bits(), before_mu.to_bits());
    assert_eq!(
        mirostat
            .state
            .lock()
            .unwrap()
            .previous_step
            .as_ref()
            .unwrap()
            .probabilities
            .as_ptr(),
        previous
    );
    let mut actual_rng = xtc.rng.lock().unwrap().clone();
    assert_eq!(
        actual_rng.random::<f32>().to_bits(),
        original_rng.random::<f32>().to_bits()
    );
    assert_eq!(
        books.used(Tier::Host),
        used,
        "all staged candidates must release after a later preparation fails"
    );
    drop(blocker);
    chain.process(&mut logits, &context).unwrap();
    drop(chain);
    drop(mirostat);
    drop(xtc);
    drop(scope);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn prepared_chain_rejects_another_source_reconfiguration_and_double_consumption_before_writes() {
    let scope = ProcessorAllocationScope::standalone(32);
    let context = ProcessorContext::default();
    let mut chain = ProcessorChain::new(scope.clone());
    chain.add(Box::new(TemperatureProcessor {
        temperature: 2.,
        dynamic: None,
    }));
    let mut prepared = chain.prepare(2, &context).unwrap();
    let mut other = ProcessorChain::new(scope);
    other.add(Box::new(TemperatureProcessor {
        temperature: 2.,
        dynamic: None,
    }));
    let mut logits = [2., 4.];
    assert!(
        other
            .process_prepared(&mut logits, &context, &mut prepared)
            .is_err()
    );
    assert_eq!(logits, [2., 4.]);
    chain
        .process_prepared(&mut logits, &context, &mut prepared)
        .unwrap();
    assert_eq!(logits, [1., 2.]);
    assert!(
        chain
            .process_prepared(&mut logits, &context, &mut prepared)
            .is_err()
    );
    assert_eq!(logits, [1., 2.]);
    let tagged = ProcessorContext {
        generated_text: "a",
        ..Default::default()
    };
    let mut tagged_prepared = chain.prepare(2, &tagged).unwrap();
    let changed = ProcessorContext {
        generated_text: "b",
        ..Default::default()
    };
    assert!(
        chain
            .process_prepared(&mut logits, &changed, &mut tagged_prepared)
            .is_err()
    );
    assert_eq!(
        logits,
        [1., 2.],
        "equal-length changed text must reject before any processor write"
    );
    let mut prepared = chain.prepare(2, &context).unwrap();
    chain.add(Box::new(TemperatureProcessor {
        temperature: 2.,
        dynamic: None,
    }));
    assert!(
        chain
            .process_prepared(&mut logits, &context, &mut prepared)
            .is_err()
    );
    assert_eq!(logits, [1., 2.]);
}
