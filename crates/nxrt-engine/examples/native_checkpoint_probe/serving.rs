//! Exercise independent decoder sessions under one resident FP16 weight limit.
//! Each thread owns its decoder and KV state. Only plans and timings cross threads.
use super::apple;
use anyhow::{Context, ensure};
use nxrt_engine::{Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use nxrt_ep_ane::prefill::{Admission, Counters, RegionEstimate};
use nxrt_scheduler::residency::{ResidencyOffer, plan_residency};
use serde::Deserialize;
use serde_json::json;
use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    time::Instant,
};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    ane_weight_bytes: u64,
    setup_us_per_region: u64,
    runs: NonZeroUsize,
    models: Vec<Model>,
    drift_search: Option<DriftSearch>,
}

/// Enumerate all subsets up to the operator's whole-graph session limit.
/// Reject an oversized search before loading a single checkpoint.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct DriftSearch {
    library: PathBuf,
    eligible: Vec<usize>,
    max_sessions: NonZeroUsize,
    max_candidates: NonZeroUsize,
    #[serde(default)]
    include_split: bool,
    /// Charge first-use work once per model over its expected requests.
    #[serde(default)]
    amortize_setup: bool,
    /// Also measure literal FP16 alternatives for blockwise models.
    #[serde(default)]
    compare_literal: bool,
    /// Model indices with both prefill executors retained for online trials.
    #[cfg(feature = "ane")]
    #[serde(default)]
    adaptive_prefill: Vec<usize>,
}

#[derive(Default, Clone, Debug, PartialEq, Eq, serde::Serialize)]
struct Placement {
    whole: Vec<usize>,
    decode_only: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    literal: Vec<usize>,
}

#[cfg(feature = "ane")]
impl Placement {
    fn with_adaptive(&self, indices: &[usize]) -> Self {
        let mut result = self.clone();
        // Both routes consume the same primary session. Never promote
        // a Host-only model or consume another whole-graph slot.
        result.whole.retain(|i| {
            if indices.contains(i) {
                result.decode_only.push(*i);
                false
            } else {
                true
            }
        });
        result
    }
}

impl Config {
    fn schedules(&self) -> &[Schedule] {
        // The HTTP router releases requests independently. Never optimize
        // deployment against a serial or staggered gate it cannot enforce.
        #[cfg(feature = "ane")]
        if self.models.iter().any(|m| m.id.is_some()) {
            return &[Schedule::Concurrent];
        }
        if self.models.len() == 1 {
            &[Schedule::Serial]
        } else {
            &[Schedule::Serial, Schedule::Concurrent, Schedule::Staggered]
        }
    }

    fn placements(&self) -> anyhow::Result<Vec<Placement>> {
        let mut plans = vec![Placement::default()];
        let Some(search) = &self.drift_search else {
            return Ok(plans);
        };
        ensure!(
            !search.eligible.is_empty(),
            "drift_search needs eligible model indices"
        );
        #[cfg(feature = "ane")]
        for (pos, &i) in search.adaptive_prefill.iter().enumerate() {
            ensure!(
                search.include_split
                    && search.eligible.contains(&i)
                    && !search.adaptive_prefill[..pos].contains(&i)
                    && self
                        .models
                        .get(i)
                        .is_some_and(|m| m.id.is_some() && m.decode_steps > 0),
                "adaptive_prefill index {i} requires include_split, a unique eligible model with an HTTP id and positive decode_steps"
            );
        }
        for (pos, &model) in search.eligible.iter().enumerate() {
            ensure!(
                model < self.models.len() && !search.eligible[..pos].contains(&model),
                "drift_search.eligible must contain unique zero-based model indices, got {model}"
            );
            for i in 0..plans.len() {
                if plans[i].whole.len() + plans[i].decode_only.len() < search.max_sessions.get() {
                    for split in [false, true] {
                        if split && (!search.include_split || self.models[model].decode_steps == 0)
                        {
                            continue;
                        }
                        ensure!(
                            plans.len() < search.max_candidates.get(),
                            "drift_search exceeds max_candidates including the mixed baseline. Reduce eligible models or max_sessions, or raise max_candidates"
                        );
                        let mut next = plans[i].clone();
                        if split {
                            next.decode_only.push(model);
                        } else {
                            next.whole.push(model);
                        }
                        plans.push(next);
                    }
                }
            }
        }
        if search.compare_literal {
            ensure!(
                self.models.iter().any(|m| m.ane_blockwise),
                "compare_literal needs at least one model with ane_blockwise enabled"
            );
            for (index, model) in self.models.iter().enumerate() {
                if !model.ane_blockwise {
                    continue;
                }
                for i in 0..plans.len() {
                    // A whole Drift session has no ANE constants to encode.
                    if plans[i].whole.contains(&index) {
                        continue;
                    }
                    ensure!(
                        plans.len() < search.max_candidates.get(),
                        "literal alternatives exceed max_candidates. Reduce blockwise models or raise max_candidates"
                    );
                    let mut next = plans[i].clone();
                    next.literal.push(index);
                    plans.push(next);
                }
            }
        }
        Ok(plans)
    }

    fn for_candidate(&self, placement: &Placement) -> std::borrow::Cow<'_, Self> {
        let mut config = std::borrow::Cow::Borrowed(self);
        for &i in &placement.literal {
            let model = &mut config.to_mut().models[i];
            model.ane_blockwise = false;
            // Literal weights use the fleet's ordinary setup estimate.
            model.setup_us_per_region = None;
        }
        config
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    #[cfg(feature = "ane")]
    id: Option<String>,
    path: PathBuf,
    host_bytes: NonZeroU64,
    context: NonZeroUsize,
    prompt: String,
    decode_steps: usize,
    expected_requests: NonZeroU64,
    setup_us_per_region: Option<u64>,
    #[serde(default)]
    ane_blockwise: bool,
    ane_decode: bool,
    drift_projection: Option<PathBuf>,
}

impl Model {
    fn setup_us(&self, config: &Config) -> u64 {
        self.setup_us_per_region
            .unwrap_or(config.setup_us_per_region)
    }
}

struct Ready {
    #[cfg(feature = "ane")]
    identity: Option<[u8; 32]>,
    offers: Vec<RegionEstimate>,
    admission: Arc<Admission>,
    counters: Arc<Counters>,
    tokens: usize,
}

#[derive(serde::Serialize)]
struct Measure {
    queue_ms: f64,
    prefill_ms: f64,
    handoff_ms: f64,
    decode_ms: f64,
    predicted: Vec<u32>,
}

enum Event {
    Prefilled,
    Finished(Measure),
}
struct Worker {
    start: mpsc::Sender<Instant>,
    results: mpsc::Receiver<anyhow::Result<Event>>,
    ready: mpsc::Receiver<anyhow::Result<Ready>>,
}

fn serve(
    model: &Model,
    drift: Option<&Path>,
    split: bool,
    ready: &mpsc::Sender<anyhow::Result<Ready>>,
    start: mpsc::Receiver<Instant>,
    results: &mpsc::Sender<anyhow::Result<Event>>,
) -> anyhow::Result<()> {
    // The two phase-specific sessions share the declared per-model ceiling.
    let allowance = model.host_bytes.get() / if split { 2 } else { 1 };
    ensure!(
        allowance > 0,
        "split prefill/decode needs a positive allowance per session"
    );
    let config = || {
        let mut config = EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            context_limit: Some(model.context),
            ..Default::default()
        };
        config.limits.host_ram_limit = nxrt_scheduler::ResourceLimit::Bytes(allowance);
        config.gguf_import.fixed_attention = drift.is_some();
        config
    };
    let admission = Arc::new(Admission::default());
    let mut target = config();
    if let Some(library) = drift {
        target.native_device = Some(NativeDecodeDevice::Plugin {
            library: library.to_owned(),
            registration_name: None,
            session_options: Default::default(),
            provider_name: "ml_drift:metal".into(),
            require_full_graph: true,
            dimension_overrides: Vec::new(),
            plugin_host_resources: Some(nxrt_engine::NativePluginHostResources::MappedWeights),
        });
    }
    let source = Engine::prepare_model_source(&model.path, &target, None, Default::default())?;
    let mut engine = if drift.is_some() {
        Some(Engine::from_prepared(source.clone(), target)?)
    } else {
        None
    };
    let mut host;
    let profile = apple::profile(model.ane_decode && !split);
    let (native, prompt, counters, mut decode) =
        if let Some(engine) = engine.as_mut().filter(|_| !split) {
            let prompt = engine.tokenize(&model.prompt)?;
            let native = engine
                .native_decode_session_mut()
                .context("missing Drift decoder")?;
            (native, prompt, Arc::default(), None)
        } else {
            let prepared = if split {
                Engine::prepare_model_source(&model.path, &config(), None, Default::default())?
            } else {
                source.clone()
            };
            let prompt = prepared
                .tokenizer()?
                .encode(&model.prompt)
                .map_err(|e| anyhow::anyhow!("tokenize serving prompt: {e}"))?;
            let mut counters = None;
            host = prepared.open_host_staged_decoder(&[], |fallback| {
                let provider = apple::provider(
                    fallback,
                    profile,
                    model.drift_projection.as_deref().filter(|_| !split),
                )?
                .with_admission(admission.clone());
                let provider = if model.ane_blockwise {
                    provider.with_blockwise_weights()
                } else {
                    provider
                };
                counters = Some(provider.counters());
                Ok(Arc::new(provider))
            })?;
            (
                &mut host,
                prompt,
                counters.context("missing mixed provider counters")?,
                if split {
                    Some(
                        engine
                            .as_mut()
                            .and_then(|e| e.native_decode_session_mut())
                            .context("missing split decode session")?,
                    )
                } else {
                    None
                },
            )
        };
    if let Some(next) = decode.as_deref() {
        native.share_fixed_prefix_outputs_with(next)?;
    }
    let rows = NonZeroUsize::new(prompt.len()).context("provide a nonempty serving prompt")?;
    ensure!(
        prompt
            .len()
            .checked_add(model.decode_steps)
            .is_some_and(|n| n <= model.context.get()),
        "prompt and decode steps exceed {} positions",
        model.context
    );
    let offers = if drift.is_some() && !split {
        vec![]
    } else {
        profile.estimate_regions(native.compiled_graph(), rows)?
    };
    if ready
        .send(Ok(Ready {
            #[cfg(feature = "ane")]
            identity: source.import_identity(),
            offers,
            admission,
            counters,
            tokens: prompt.len(),
        }))
        .is_err()
    {
        return Ok(());
    }
    while let Ok(arrival) = start.recv() {
        native.reset()?;
        if let Some(next) = decode.as_deref_mut() {
            next.reset()?;
        }
        let mut handoff_ms = 0.;
        let mut past = 0;
        let mut token = 0;
        let mut prefill_ms = 0.;
        let mut predicted = Vec::new();
        let before = Instant::now();
        for step in 0..=model.decode_steps {
            let input = if step == 0 {
                prompt.as_slice()
            } else {
                std::slice::from_ref(&token)
            };
            let active = if step == 0 {
                &mut *native
            } else {
                decode.as_deref_mut().unwrap_or(&mut *native)
            };
            let logits = active.decode_next_logits(input, past)?;
            past += input.len();
            let row = logits.iter().next_back().context("no logits returned")?;
            ensure!(
                row.iter().all(|x| x.is_finite()),
                "nonfinite logits at step {step}"
            );
            token = u32::try_from(
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .context("empty vocabulary")?
                    .0,
            )?;
            predicted.push(token);
            ensure!(
                active.current_len() == past,
                "KV length changed unexpectedly at step {step}"
            );
            drop(logits);
            if step == 0 {
                prefill_ms = before.elapsed().as_secs_f64() * 1000.;
                if let Some(next) = decode.as_deref_mut() {
                    let begin = Instant::now();
                    native.transfer_fixed_prefix_to(next)?;
                    handoff_ms = begin.elapsed().as_secs_f64() * 1000.;
                    ensure!(
                        native.current_len() == 0 && next.current_len() == past,
                        "prefix handoff lost cursor"
                    );
                }
                if results.send(Ok(Event::Prefilled)).is_err() {
                    return Ok(());
                }
            }
        }
        let decode_ms = before.elapsed().as_secs_f64() * 1000. - prefill_ms - handoff_ms;
        if results
            .send(Ok(Event::Finished(Measure {
                queue_ms: before.duration_since(arrival).as_secs_f64() * 1000.,
                prefill_ms,
                handoff_ms,
                decode_ms,
                predicted,
            })))
            .is_err()
        {
            break;
        }
    }
    Ok(())
}

type Assigned = Vec<Vec<(u32, NonZeroUsize)>>;
fn assign(config: &Config, ready: &[Ready]) -> anyhow::Result<Assigned> {
    let mut offers = vec![];
    let mut regions = vec![];
    for (i, (entry, model)) in ready.iter().zip(&config.models).enumerate() {
        for r in &entry.offers {
            let calls = model.expected_requests.get() as f64;
            offers.push(ResidencyOffer {
                bytes: NonZeroU64::new(r.weight_bytes.get() as u64).context("empty projection")?,
                prefill_savings_ns: (r.prefill_saved_us * calls * 1000.) as u64,
                decode_savings_ns: (r.decode_saved_us * calls * model.decode_steps as f64 * 1000.)
                    as u64,
                setup_ns: model
                    .setup_us(config)
                    .checked_mul(1000)
                    .context("setup time overflow")?,
            });
            regions.push((i, r));
        }
    }
    let plan = plan_residency(&offers, config.ane_weight_bytes);
    let mut selected = vec![vec![]; ready.len()];
    for idx in plan.selected {
        let (i, r) = regions[idx];
        selected[i].push(r);
    }
    let mut assigned = Vec::new();
    for (i, (entry, chosen)) in ready.iter().zip(selected).enumerate() {
        entry.admission.commit(chosen.iter().copied())?;
        let weight_bytes: usize = chosen.iter().map(|r| r.weight_bytes.get()).sum();
        assigned.push(chosen.iter().map(|r| (r.node.0, r.weight_bytes)).collect());
        let nodes: Vec<_> = chosen.iter().map(|r| r.node.0).collect();
        println!(
            "{}",
            json!({"model":i,"tokens":entry.tokens,"regions":entry.offers.len(),"selected":nodes,"fp16_bytes":weight_bytes})
        );
    }
    println!(
        "{}",
        json!({"budget":config.ane_weight_bytes,"assigned":plan.bytes,"estimated_savings_ms":plan.savings_ns as f64/1e6})
    );
    Ok(assigned)
}

#[derive(Clone, Copy, Debug, serde::Serialize, PartialEq, Eq)]
enum Schedule {
    Serial,
    Concurrent,
    // Keep prefill single-flight while earlier decoders continue autoregressively.
    Staggered,
}
impl Worker {
    fn prefilled(&self) -> anyhow::Result<()> {
        ensure!(
            matches!(self.results.recv()??, Event::Prefilled),
            "expected a completed prefill before decode"
        );
        Ok(())
    }
    fn finished(&self) -> anyhow::Result<Measure> {
        match self.results.recv()?? {
            Event::Finished(result) => Ok(result),
            Event::Prefilled => anyhow::bail!("duplicate prefill on one decoder"),
        }
    }
}

fn trial(
    workers: &[Worker],
    schedule: Schedule,
    phase: &str,
    round: usize,
    reference: &mut Vec<Vec<u32>>,
) -> anyhow::Result<(f64, Vec<Measure>)> {
    let mut measurements = Vec::with_capacity(workers.len());
    let start = Instant::now();
    for worker in workers {
        worker.start.send(start)?;
        if schedule != Schedule::Concurrent {
            worker.prefilled()?
        }
        if schedule == Schedule::Serial {
            measurements.push(worker.finished()?);
        }
    }
    if schedule != Schedule::Serial {
        for worker in workers {
            if schedule == Schedule::Concurrent {
                worker.prefilled()?
            }
            measurements.push(worker.finished()?);
        }
    }
    let wall_ms = start.elapsed().as_secs_f64() * 1000.;
    if reference.is_empty() {
        reference.extend(measurements.iter().map(|r| r.predicted.clone()));
    }
    for (i, result) in measurements.iter().enumerate() {
        ensure!(
            reference[i] == result.predicted,
            "model {i} greedy predictions changed in {schedule:?} round {round}"
        );
    }
    println!(
        "{}",
        json!({"phase":phase,"round":round,"schedule":schedule,"wall_ms":wall_ms,"requests":measurements})
    );
    Ok((wall_ms, measurements))
}

impl Measure {
    fn service_ms(&self) -> f64 {
        self.prefill_ms + self.handoff_ms + self.decode_ms
    }
}

// Paired serial requests isolate first-use work from both queueing and
// cross-device contention. The configured minimum protects against a warm
// compiler cache during search and a cold deployment. Do not add it twice.
fn setup_charge(config: &Config, assigned: &Assigned, cold: &[Measure], warm: &[Measure]) -> f64 {
    let mut total = 0.;
    for (i, model) in config.models.iter().enumerate() {
        let excess = (cold[i].service_ms() - warm[i].service_ms()).max(0.);
        let floor = model.setup_us(config) as f64 * assigned[i].len() as f64 / 1000.;
        let cost = excess.max(floor) / model.expected_requests.get() as f64;
        println!(
            "{}",
            json!({
                "model": i, "first_use_excess_ms": excess, "setup_floor_ms": floor,
                "expected_requests": model.expected_requests, "amortized_setup_ms": cost
            })
        );
        total += cost;
    }
    total
}

fn measure(
    config: &Config,
    workers: &[Worker],
    assigned: &Assigned,
    reference: &mut Vec<Vec<u32>>,
) -> anyhow::Result<(Schedule, f64, f64)> {
    let (_, cold) = trial(workers, Schedule::Serial, "warmup", 0, reference)?;
    let setup_ms = if config
        .drift_search
        .as_ref()
        .is_some_and(|s| s.amortize_setup)
    {
        let (_, warm) = trial(workers, Schedule::Serial, "setup_baseline", 0, reference)?;
        setup_charge(config, assigned, &cold, &warm)
    } else {
        0.
    };
    let schedules = config.schedules();
    let mut samples = vec![Vec::new(); schedules.len()];
    // Rotate the first candidate so one policy does not always follow warmup.
    for round in 0..config.runs.get() {
        for offset in 0..schedules.len() {
            let i = (round + offset) % schedules.len();
            samples[i].push(trial(workers, schedules[i], "calibration", round, reference)?.0);
        }
    }
    let medians = samples
        .into_iter()
        .map(|mut values| {
            values.sort_by(f64::total_cmp);
            let i = values.len() / 2;
            (values[i] + values[(values.len() - 1) / 2]) * 0.5
        })
        .collect::<Vec<_>>();
    let (winner, _) = medians
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .context("empty scheduling candidates")?;
    println!(
        "{}",
        json!({"schedules":schedules,"median_ms":medians,"selected_schedule":schedules[winner]})
    );
    Ok((schedules[winner], medians[winner], setup_ms))
}

fn verify(config: &Config, ready: &[Ready], drift: &Placement) -> anyhow::Result<()> {
    for (i, entry) in ready.iter().enumerate() {
        let (compiled, calls, rows) = entry.counters.snapshot();
        entry.admission.verify_bindings()?;
        let packed = entry.counters.packed_calls();
        println!(
            "{}",
            json!({"model":i,"whole_drift":drift.whole.contains(&i),"split":drift.decode_only.contains(&i),"compiled":compiled,"calls":calls,"rows":rows,"drift_calls":packed,"staged_bytes":entry.counters.staged_bytes()})
        );
        ensure!(
            drift.whole.contains(&i)
                || drift.decode_only.contains(&i)
                || config.models[i].drift_projection.is_none()
                || packed > 0,
            "model {i} did not execute requested Drift projections"
        );
    }
    Ok(())
}

pub fn run(path: &Path) -> anyhow::Result<()> {
    let config: Config = serde_json::from_reader(std::fs::File::open(path)?)?;
    ensure!(
        !config.models.is_empty(),
        "--serve-plan requires at least one model"
    );
    #[cfg(feature = "ane")]
    if config.models.iter().any(|m| m.id.is_some()) {
        let mut ids = std::collections::HashSet::new();
        for (i, m) in config.models.iter().enumerate() {
            ensure!(
                m.id.as_ref()
                    .is_some_and(|id| !id.trim().is_empty() && ids.insert(id)),
                "model {i} needs a unique nonempty id to export an HTTP placement"
            );
        }
    }
    let mut reference = vec![];
    let mut scores = Vec::new();
    for drift in config.placements()? {
        let config = config.for_candidate(&drift);
        println!("{}", json!({"calibrating_drift":drift}));
        let (schedule, ms, setup_ms) = with_workers(
            &config,
            &drift,
            config.drift_search.is_none(),
            |workers, assigned, _| {
                let score = measure(&config, workers, assigned, &mut reference)?;
                if config.drift_search.is_none() {
                    trial(workers, score.0, "validation", 0, &mut reference)?;
                }
                Ok(score)
            },
        )?;
        if config.drift_search.is_none() {
            // with_workers already emitted the validated plan as the final line.
            return Ok(());
        }
        println!(
            "{}",
            json!({"candidate":drift,"median_ms":ms,"amortized_setup_ms":setup_ms,"score_ms":ms+setup_ms})
        );
        scores.push((drift, schedule, ms, setup_ms));
    }
    if let Some(_search) = &config.drift_search {
        let (drift, schedule, ms, setup_ms) = scores
            .into_iter()
            .min_by(|a, b| (a.2 + a.3).total_cmp(&(b.2 + b.3)))
            .context("no measured placement")?;
        println!(
            "{}",
            json!({"selected_drift":drift,"selected_schedule":schedule,"median_ms":ms,"amortized_setup_ms":setup_ms,"score_ms":ms+setup_ms})
        );
        let config = config.for_candidate(&drift);
        // Reopen only the chosen sessions. No candidate KV or program pool
        // may leak into the validation workload.
        #[cfg(feature = "ane")]
        let deployed = drift.with_adaptive(&_search.adaptive_prefill);
        #[cfg(not(feature = "ane"))]
        let deployed = drift.clone();
        if deployed != drift {
            // Validate the winning primary before opening the additional
            // Host executors and ranking their regions under the same cap.
            with_workers(&config, &drift, false, |workers, _, _| {
                trial(workers, schedule, "primary_validation", 0, &mut reference)?;
                Ok(())
            })?;
            println!("{}", json!({"validating_prefill_alternatives":deployed}));
        }
        with_workers(&config, &deployed, true, |workers, _, _costs| {
            trial(workers, schedule, "validation_warmup", 0, &mut reference)?;
            trial(workers, schedule, "validation", 0, &mut reference)?;
            #[cfg(feature = "ane")]
            if deployed
                .decode_only
                .iter()
                .any(|i| _search.adaptive_prefill.contains(i))
            {
                // Simultaneous starts measure throughput. Compare live
                // primary latency against a warm, uncontended alternate.
                let mut samples = vec![[0u64; 3]; workers.len()];
                for round in 0..3 {
                    let (_, results) = trial(
                        workers,
                        Schedule::Serial,
                        "prefill_cost",
                        round,
                        &mut reference,
                    )?;
                    for (sample, result) in samples.iter_mut().zip(results) {
                        sample[round] = ((result.prefill_ms + result.handoff_ms) * 1e6) as u64;
                    }
                }
                for (cost, mut sample) in _costs.iter_mut().zip(samples) {
                    sample.sort_unstable();
                    *cost = NonZeroU64::new(sample[1]);
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn with_workers<T>(
    config: &Config,
    drift: &Placement,
    _validated: bool,
    run: impl FnOnce(&[Worker], &Assigned, &mut [Option<NonZeroU64>]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    std::thread::scope(|scope| {
        let mut workers = vec![];
        for (i, model) in config.models.iter().enumerate() {
            let library = config
                .drift_search
                .as_ref()
                .filter(|_| drift.whole.contains(&i) || drift.decode_only.contains(&i))
                .map(|s| s.library.as_path());
            let (ready_tx, ready) = mpsc::channel();
            let (start, rx) = mpsc::channel();
            let (tx, results) = mpsc::channel();
            scope.spawn(move || {
                if let Err(err) = serve(
                    model,
                    library,
                    drift.decode_only.contains(&i),
                    &ready_tx,
                    rx,
                    &tx,
                )
                .with_context(|| format!("serve {}", model.path.display()))
                {
                    // During setup the coordinator waits for Ready. After
                    // admission it waits for the next forward result.
                    let _ = ready_tx.send(Err(anyhow::anyhow!("{err:#}")));
                    let _ = tx.send(Err(err));
                }
            });
            workers.push(Worker {
                start,
                results,
                ready,
            });
        }
        let ready = workers
            .iter()
            .map(|w| w.ready.recv()?)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let assigned = assign(config, &ready)?;
        let mut costs = vec![None; workers.len()];
        let result = run(&workers, &assigned, &mut costs)?;
        verify(config, &ready, drift)?;
        #[cfg(feature = "ane")]
        if _validated && config.models.iter().any(|m| m.id.is_some()) {
            use nxrt_engine::apple::fleet::{Assignment, FleetPlan, Regions, Route};
            let mut models = vec![];
            for (i, slots) in assigned.into_iter().enumerate() {
                let m = &config.models[i];
                let regions = Regions(slots);
                let route = if drift.whole.contains(&i) {
                    Route::Drift
                } else if drift.decode_only.contains(&i) {
                    if config
                        .drift_search
                        .as_ref()
                        .is_some_and(|s| s.adaptive_prefill.contains(&i))
                    {
                        Route::Adaptive {
                            regions,
                            host_ns: costs[i]
                                .context("adaptive route needs a positive measured prefill cost")?,
                        }
                    } else {
                        Route::Split { regions }
                    }
                } else {
                    Route::Host {
                        regions,
                        decode: m.ane_decode,
                        drift_projection: m.drift_projection.is_some(),
                    }
                };
                models.push(Assignment {
                    identity: ready[i]
                        .identity
                        .context("Apple plan export requires an imported checkpoint")?,
                    ane_blockwise: m.ane_blockwise && !drift.whole.contains(&i),
                    id: m.id.clone().with_context(|| {
                        format!("supply an id for model {i} to export the validated placement")
                    })?,
                    path: m
                        .path
                        .canonicalize()
                        .with_context(|| format!("resolve {}", m.path.display()))?,
                    context: m.context,
                    prompt_rows: NonZeroUsize::new(ready[i].tokens)
                        .context("empty validation prompt")?,
                    route,
                });
            }
            let plan = FleetPlan {
                load: Default::default(),
                ane_weight_bytes: config.ane_weight_bytes,
                models,
            };
            plan.validate()?;
            println!("{}", serde_json::to_string(&plan)?);
        }
        Ok(result)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(expected_requests: u64) -> Model {
        Model {
            #[cfg(feature = "ane")]
            id: None,
            path: PathBuf::new(),
            host_bytes: NonZeroU64::MIN,
            context: NonZeroUsize::MIN,
            prompt: "test".to_owned(),
            decode_steps: 4,
            expected_requests: NonZeroU64::new(expected_requests).unwrap(),
            setup_us_per_region: None,
            ane_blockwise: false,
            ane_decode: true,
            drift_projection: None,
        }
    }

    fn ready() -> Ready {
        Ready {
            #[cfg(feature = "ane")]
            identity: None,
            offers: vec![RegionEstimate {
                node: nxrt_ir::NodeId(42),
                weight_bytes: NonZeroUsize::new(100).unwrap(),
                prefill_saved_us: 5.,
                decode_saved_us: 1.,
            }],
            admission: Arc::default(),
            counters: Arc::default(),
            tokens: 8,
        }
    }
    #[cfg(feature = "ane")]
    #[test]
    fn fleet_export_compares_only_independently_released_requests() {
        let mut config = Config {
            ane_weight_bytes: 100,
            setup_us_per_region: 0,
            runs: NonZeroUsize::MIN,
            models: vec![model(1), model(1)],
            drift_search: None,
        };
        assert_eq!(config.schedules().len(), 3);
        for (i, m) in config.models.iter_mut().enumerate() {
            m.id = Some(i.to_string());
        }
        assert_eq!(config.schedules(), [Schedule::Concurrent]);
    }

    #[test]
    fn setup_charge_uses_funded_slots_and_excludes_queue_time() {
        let mut config = Config {
            ane_weight_bytes: 100,
            setup_us_per_region: 20_000,
            runs: NonZeroUsize::MIN,
            models: vec![model(2), model(10), model(1)],
            drift_search: None,
        };
        config.models[0].setup_us_per_region = Some(50_000);
        let slot = (42, NonZeroUsize::MIN);
        let slots = vec![vec![slot, (43, NonZeroUsize::MIN)], vec![slot], vec![]];
        let response = |queue_ms, prefill_ms, handoff_ms, decode_ms| Measure {
            queue_ms,
            prefill_ms,
            handoff_ms,
            decode_ms,
            predicted: vec![],
        };
        let cold = [
            response(0., 2., 0., 1.),
            response(999., 31., 10., 21.),
            response(500., 1., 0., 1.),
        ];
        let warm = [
            response(0., 4., 0., 1.),
            response(0., 1., 0., 1.),
            response(0., 1., 0., 1.),
        ];
        // Two funded regions priced at 50 ms each over two requests.
        // The next model shows 60 ms actual excess over ten requests.
        assert_eq!(setup_charge(&config, &slots, &cold, &warm), 56.);
        config.models[0].expected_requests = NonZeroU64::new(100).unwrap();
        assert_eq!(setup_charge(&config, &slots, &cold, &warm), 7.);
    }

    #[test]
    fn shared_budget_is_committed_per_model_after_setup_and_traffic() {
        let config = Config {
            ane_weight_bytes: 100,
            setup_us_per_region: 10,
            runs: NonZeroUsize::MIN,
            models: vec![model(1), model(20)],
            drift_search: None,
        };
        let sessions = [ready(), ready()];
        let slots = assign(&config, &sessions).unwrap();
        assert!(slots[0].is_empty());
        assert_eq!(slots[1], [(42, NonZeroUsize::new(100).unwrap())]);
        // Only the second worker has a region left to bind.
        assert!(sessions[0].admission.verify_bindings().is_ok());
        assert!(sessions[1].admission.verify_bindings().is_err());
        let mut config = config;
        config.models[0].setup_us_per_region = Some(0);
        config.models[1].setup_us_per_region = Some(200);
        let slots = assign(&config, &[ready(), ready()]).unwrap();
        assert_eq!(slots[0].len(), 1);
        assert!(slots[1].is_empty());
    }

    #[test]
    fn search_enumerates_eligible_subsets_and_enforces_both_limits() {
        let mut config = Config {
            ane_weight_bytes: 100,
            setup_us_per_region: 0,
            runs: NonZeroUsize::MIN,
            models: vec![model(1), model(2), model(3)],
            drift_search: None,
        };
        assert_eq!(config.placements().unwrap(), vec![Placement::default()]);
        let search = |eligible, limit, candidates| {
            Some(DriftSearch {
                library: "test.dylib".into(),
                eligible,
                max_sessions: NonZeroUsize::new(limit).unwrap(),
                max_candidates: NonZeroUsize::new(candidates).unwrap(),
                include_split: false,
                amortize_setup: false,
                compare_literal: false,
                #[cfg(feature = "ane")]
                adaptive_prefill: vec![],
            })
        };
        let whole = |c: &Config| {
            c.placements()
                .unwrap()
                .into_iter()
                .map(|p| p.whole)
                .collect::<Vec<_>>()
        };
        config.drift_search = search(vec![0, 2], 1, 3);
        assert_eq!(whole(&config), vec![vec![], vec![0], vec![2]]);
        config.drift_search = search(vec![0, 2], 2, 3);
        assert!(config.placements().is_err());
        config.drift_search = search(vec![0, 2], 2, 4);
        assert_eq!(whole(&config), vec![vec![], vec![0], vec![2], vec![0, 2]]);
        config.drift_search = search(vec![0, 2], 2, 9);
        config.drift_search.as_mut().unwrap().include_split = true;
        let plans = config.placements().unwrap();
        assert_eq!(plans.len(), 9);
        assert!(
            plans
                .iter()
                .all(|p| p.whole.iter().all(|i| !p.decode_only.contains(i)))
        );
        #[cfg(feature = "ane")]
        {
            config.drift_search.as_mut().unwrap().adaptive_prefill = vec![0];
            assert!(config.placements().is_err());
            config.models[0].id = Some("first".into());
            assert_eq!(config.placements().unwrap().len(), 9);
            let selected = Placement {
                whole: vec![0],
                decode_only: vec![2],
                literal: vec![],
            };
            let adapted = selected.with_adaptive(&[0, 1, 2]);
            assert_eq!(adapted.decode_only, [2, 0]);
            assert!(adapted.whole.is_empty());
            config.drift_search.as_mut().unwrap().adaptive_prefill = vec![0, 0];
            assert!(config.placements().is_err());
            config
                .drift_search
                .as_mut()
                .unwrap()
                .adaptive_prefill
                .clear();
        }
        config.drift_search.as_mut().unwrap().compare_literal = true;
        assert!(config.placements().is_err());
        config.models[0].ane_blockwise = true;
        config.models[0].setup_us_per_region = Some(500);
        assert!(config.placements().is_err()); // 9 slots cannot hold the six extra alternatives.
        config.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(15).unwrap();
        let plans = config.placements().unwrap();
        assert_eq!(plans.len(), 15);
        assert!(
            plans
                .iter()
                .filter(|p| p.whole.contains(&0))
                .all(|p| p.literal.is_empty())
        );
        let literal = plans
            .iter()
            .find(|p| p.literal == [0] && p.decode_only.contains(&0))
            .unwrap();
        let trial = config.for_candidate(literal);
        assert!(!trial.models[0].ane_blockwise);
        assert_eq!(trial.models[0].setup_us(&trial), config.setup_us_per_region);
        assert_eq!(config.models[0].setup_us(&config), 500);
        config.drift_search.as_mut().unwrap().compare_literal = false;
        config.models[0].decode_steps = 0;
        assert_eq!(config.placements().unwrap().len(), 6);
        for bad in [vec![], vec![0, 0], vec![3]] {
            config.drift_search = search(bad, 2, 4);
            assert!(config.placements().is_err());
        }
    }

    #[test]
    fn worker_failure_propagates_before_any_decode_event() {
        let (ready_tx, ready) = mpsc::channel();
        let (start, rx) = mpsc::channel();
        let (tx, results) = mpsc::channel();
        let worker = Worker {
            ready,
            start,
            results,
        };
        tx.send(Err(anyhow::anyhow!("prefill failed"))).unwrap();
        assert_eq!(
            worker.prefilled().unwrap_err().to_string(),
            "prefill failed"
        );
        drop((ready_tx, rx));
    }
}
