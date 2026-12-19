//! Compare serial and overlapping two-request schedules on one checkpoint.
use super::apple;
use anyhow::{Context, Result, ensure};
use nxrt_engine::engine::{FixedResidual, PipelineScope};
use nxrt_engine::{
    DeviceCompatibilityDomain, DeviceMemoryAuthority, Engine, EngineConfig, EngineDecodeBackend,
    HostMemoryAuthority, MemoryAuthorityProvider, NativeDecodeDevice, NativePluginHostResources,
};
use nxrt_memory_governor::{ProcessMemoryLimits, ProcessMemoryManager};
use serde::Deserialize;
use serde_json::json;
use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, mpsc},
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    path: PathBuf,
    library: PathBuf,
    host_bytes: u64,
    context: NonZeroUsize,
    prompts: [String; 2],
    decode_steps: NonZeroUsize,
    runs: NonZeroUsize,
    cuts: Vec<NonZeroUsize>,
    min_gain_percent: Option<f64>,
    /// Include two independent mapped decoders under the same total Host cap.
    #[serde(default)]
    compare_replicas: bool,
    #[serde(default)]
    ane_linear: bool,
    ane_tile_rows: Option<NonZeroUsize>,
    #[cfg(feature = "ane")]
    ane_tile_search_max: Option<NonZeroUsize>,
    #[cfg(feature = "ane")]
    id: Option<String>,
    #[cfg(feature = "ane")]
    decode_pair_us: Option<std::num::NonZeroU16>,
    cpu_cores: Option<NonZeroUsize>,
}

impl Config {
    fn profile(&self, decode: bool) -> nxrt_ep_ane::prefill::Profile {
        let mut p = apple::profile(decode);
        p.linear_prefill = self.ane_linear;
        if let Some(rows) = self.ane_tile_rows {
            p.tile_rows = rows;
        }
        p
    }

    fn prepare(&self) -> Result<Arc<nxrt_engine::PreparedModel>> {
        let mut config = EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            context_limit: Some(self.context),
            ..Default::default()
        };
        ensure!(
            self.host_bytes >= 2,
            "provide a Host budget for both workers"
        );
        config.limits.host_ram_limit = nxrt_scheduler::ResourceLimit::Bytes(self.host_bytes / 2);
        config.gguf_import.fixed_attention = true;
        Engine::prepare_model_source(&self.path, &config, None, Default::default())
    }
}

struct Chunk {
    stream: usize,
    decode: bool,
    hidden: FixedResidual,
}
type Slots = [[Option<FixedResidual>; 2]; 2];

struct Reply {
    chunk: Chunk,
    token: u32,
    done: Instant,
    ms: f64,
}

fn receive(
    rx: &mpsc::Receiver<Reply>,
    slots: &mut Slots,
    stream: usize,
    decode: bool,
) -> Result<(u32, f64, Instant)> {
    let Reply {
        chunk,
        token,
        ms,
        done,
    } = rx.recv()?;
    ensure!(
        chunk.stream == stream && chunk.decode == decode,
        "out-of-order pipeline reply"
    );
    slots[stream][usize::from(decode)] = Some(chunk.hidden);
    Ok((token, ms, done))
}

fn suffix(
    config: &Config,
    cut: usize,
    rx: mpsc::Receiver<Chunk>,
    tx: mpsc::SyncSender<Reply>,
    ready: mpsc::Sender<Slots>,
) -> Result<()> {
    let model = config.prepare()?;
    let device = plugin(config);
    let mut stage = model.open_fixed_suffix(cut, device)?;
    let tokenizer = model.tokenizer()?;
    let buffers = |text: &str| -> Result<_> {
        let rows = tokenizer
            .encode(text)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?
            .len();
        Ok([Some(stage.residual(rows)?), Some(stage.residual(1)?)])
    };
    let slots = [buffers(&config.prompts[0])?, buffers(&config.prompts[1])?];
    if ready.send(slots).is_err() {
        return Ok(());
    }
    for mut chunk in rx {
        let start = Instant::now();
        let logits = stage.decode(&mut chunk.hidden)?;
        let vocab = *logits.shape.last().context("missing logits dimension")?;
        let data = logits
            .try_as_slice_f32()
            .context("expected contiguous f32 logits")?;
        let offset = data
            .len()
            .checked_sub(vocab)
            .context("suffix logits shorter than the vocabulary; check the output shape")?;
        let token = super::greedy_token(&data[offset..]).context("pipeline suffix logits")?;
        let done = Instant::now();
        if tx
            .send(Reply {
                chunk,
                token,
                done,
                ms: done.duration_since(start).as_secs_f64() * 1000.,
            })
            .is_err()
        {
            break;
        }
    }
    Ok(())
}

struct Candidate {
    choice: Option<Choice>,
    #[cfg(feature = "ane")]
    plans: Vec<nxrt_apple_placement::fleet::FleetPlan>,
}

fn prefix(
    config: &Config,
    cut: usize,
    baseline: &Reference,
    tx: mpsc::SyncSender<Chunk>,
    rx: mpsc::Receiver<Reply>,
    ready: mpsc::Receiver<Slots>,
) -> Result<Candidate> {
    let model = config.prepare()?;
    let tokenizer = model.tokenizer()?;
    let prompts = config
        .prompts
        .iter()
        .map(|s| {
            tokenizer
                .encode(s)
                .map_err(|e| anyhow::anyhow!("tokenize: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        prompts.iter().all(|p| !p.is_empty()
            && p.len()
                .checked_add(config.decode_steps.get())
                .is_some_and(|n| n <= config.context.get())),
        "prompts and decode steps must fit the context"
    );
    let mut counters = None;
    let mut stage = model.open_fixed_prefix(cut, |cpu| {
        let ep = apple::provider(cpu, config.profile(true), None)?;
        ep.counters().enable_timing();
        counters = Some(ep.counters());
        Ok(Arc::new(ep))
    })?;
    let mut slots = ready.recv()?;
    let mut reference = None;
    let mut costs = [Vec::new(), Vec::new()];
    for round in 0..=config.runs.get() {
        for overlap in [round % 2 == 1, round % 2 == 0] {
            let start = Instant::now();
            let mut predicted = [vec![], vec![]];
            let mut bytes = 0;
            let mut front_ms = 0.;
            let mut back_ms = 0.;
            let mut decode = start;
            let mut first_prefix = None;
            for step in 0..=config.decode_steps.get() {
                for stream in 0..2 {
                    // Two credits, one per stream. Only wait for the same stream's
                    // previous token, so the other suffix may still be running.
                    if overlap && step > 0 {
                        let (token, ms, done) = receive(&rx, &mut slots, stream, step > 1)?;
                        predicted[stream].push(token);
                        if step == 1 {
                            // FIFO suffix replies put the second prefill before
                            // any decode result, even if its prefix ran early.
                            decode = done;
                        } else {
                            back_ms += ms;
                        }
                    }
                    let t = Instant::now();
                    let is_decode = step != 0;
                    let (past, ids) = if is_decode {
                        (
                            prompts[stream].len() + step - 1,
                            std::slice::from_ref(&predicted[stream][step - 1]),
                        )
                    } else {
                        (0, prompts[stream].as_slice())
                    };
                    let mut hidden = slots[stream][usize::from(is_decode)]
                        .take()
                        .context("pipeline credit exhausted")?;
                    stage.encode(stream, past, ids, &mut hidden)?;
                    bytes += hidden.byte_len();
                    if is_decode {
                        let done = Instant::now();
                        front_ms += done.duration_since(t).as_secs_f64() * 1000.;
                        first_prefix.get_or_insert((t, done));
                    }
                    tx.send(Chunk {
                        stream,
                        decode: is_decode,
                        hidden,
                    })
                    .map_err(|_| anyhow::anyhow!("suffix exited"))?;
                    if !overlap {
                        let (token, ms, done) = receive(&rx, &mut slots, stream, is_decode)?;
                        predicted[stream].push(token);
                        if is_decode {
                            back_ms += ms;
                        } else {
                            decode = done;
                        }
                    }
                }
            }
            if overlap {
                for (stream, target) in predicted.iter_mut().enumerate() {
                    let (token, ms, _) = receive(&rx, &mut slots, stream, true)?;
                    target.push(token);
                    back_ms += ms;
                }
            }
            let (begin, end) = first_prefix.context("missing decode prefix timing")?;
            let early = decode.min(end).saturating_duration_since(begin);
            let elapsed = decode.elapsed().as_secs_f64();
            let wall = start.elapsed().as_secs_f64();
            println!(
                "{}",
                json!({"round":round,"overlap":overlap,"cut":cut,"wall_ms":wall*1000.,"decode_ms":elapsed*1000.,"front_decode_ms":front_ms,"early_decode_ms":early.as_secs_f64()*1000.,"back_decode_ms":back_ms,"aggregate_decode_tps":2.*config.decode_steps.get() as f64/elapsed,"residual_bytes":bytes,"predicted":predicted})
            );
            if round > 0 {
                costs[usize::from(overlap)].push(wall);
            }
            ensure!(
                reference.get_or_insert_with(|| predicted.clone()) == &predicted,
                "pipeline changed greedy output"
            );
        }
    }
    let counters = counters.context("missing stage counters")?;
    println!(
        "{}",
        json!({"ane":counters.snapshot(),"ane_timings":counters.timings(),"staged_bytes":counters.staged_bytes()})
    );
    let serial = median(&mut costs[0]);
    let parallel = median(&mut costs[1]);
    let predictions =
        reference.context("pipeline produced no predictions. Use at least one timed round")?;
    let matches = predictions == baseline.tokens;
    if !matches {
        for (stream, (actual, expected)) in predictions.iter().zip(&baseline.tokens).enumerate() {
            if let Some(step) = actual.iter().zip(expected).position(|(a, b)| a != b) {
                println!(
                    "{}",
                    json!({"rejected_cut":cut,"stream":stream,"step":step,"expected":expected[step],"actual":actual[step]})
                );
            }
        }
    }
    println!(
        "{}",
        json!({"cut":cut,"matches_whole":matches,"serial_ms":serial*1000.,"overlap_ms":parallel*1000.})
    );
    // The worker layout can use the prefix only during prefill. A mismatch
    // after a split decode must not veto this independently verified route.
    #[cfg(feature = "ane")]
    let mut plans = Vec::new();
    #[cfg(feature = "ane")]
    if let Some(id) = config.id.as_deref() {
        let cut = NonZeroUsize::new(cut).context("empty prefix")?;
        let mut offer = |graph: &nxrt_ir::Graph,
                         scope: PipelineScope,
                         profile: nxrt_ep_ane::prefill::Profile|
         -> Result<()> {
            let offers = profile.estimate_regions(graph, baseline.rows)?;
            if !offers.is_empty() {
                let prefix = Prefix {
                    cut,
                    offers,
                    scope,
                    tile_rows: profile.tile_rows,
                };
                plans.push(assignment(config, baseline, id, Some(prefix), true)?);
            }
            Ok(())
        };
        if matches {
            offer(
                stage.compiled_graph(),
                PipelineScope::All,
                config.profile(true),
            )?;
        }
        if baseline.rows.get() > 1 {
            // Node IDs and bank sizes belong to the graph compiled for
            // that phase and width. Release each stage before opening another.
            drop(stage);
            let open = |profile| {
                model.open_fixed_prefix(cut.get(), |cpu| {
                    Ok(Arc::new(apple::provider(cpu, profile, None)?))
                })
            };
            let base = config.profile(false);
            let prefill = open(base)?;
            let graph = prefill.compiled_graph();
            let mut alternatives = std::collections::BTreeMap::<_, Vec<_>>::new();
            let mut scopes = vec![PipelineScope::Prefill];
            if prompts
                .iter()
                .any(|p| p.len() > 1 && p.len() < baseline.rows.get())
            {
                scopes.push(PipelineScope::Exact(baseline.rows));
            }
            for scope in scopes {
                offer(graph, scope, base)?;
                if let Some(max) = config.ane_tile_search_max {
                    let lengths = prompts
                        .iter()
                        .filter(|p| scope.accepts(p.len()))
                        .filter_map(|p| NonZeroUsize::new(p.len()))
                        .collect::<Vec<_>>();
                    if let Some(tile) = base.workload_prefill_tile(graph, &lengths, max)? {
                        alternatives.entry(tile).or_default().push(scope);
                    }
                }
            }
            drop(prefill);
            for (tile_rows, scopes) in alternatives {
                let profile = nxrt_ep_ane::prefill::Profile { tile_rows, ..base };
                let stage = open(profile)?;
                for scope in scopes {
                    offer(stage.compiled_graph(), scope, profile)?;
                }
            }
        }
    }
    Ok(Candidate {
        #[cfg(feature = "ane")]
        plans,
        choice: matches.then_some(Choice {
            cut,
            overlap: parallel < serial,
            seconds: serial.min(parallel),
        }),
    })
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    (samples[(n - 1) / 2] + samples[n / 2]) / 2.
}

#[derive(Clone, Copy, serde::Serialize)]
struct Choice {
    cut: usize,
    overlap: bool,
    seconds: f64,
}

fn settings(config: &Config) -> EngineConfig {
    let mut settings = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(plugin(config)),
        context_limit: Some(config.context),
        ..Default::default()
    };
    settings.limits.host_ram_limit = nxrt_scheduler::ResourceLimit::Bytes(config.host_bytes);
    settings.gguf_import.fixed_attention = true;
    settings
}

#[derive(serde::Serialize)]
struct Timing {
    prefill_ms: f64,
    decode_ms: f64,
}

fn generate(
    engine: &mut Engine,
    prompt: &[u32],
    steps: usize,
    out: &mut Vec<u32>,
) -> Result<Timing> {
    let begin = Instant::now();
    let native = engine
        .native_decode_session_mut()
        .context("missing whole-model decoder")?;
    native.reset()?;
    let mut past = 0;
    let mut token = 0;
    let mut decode = Instant::now();
    for step in 0..=steps {
        let ids = if step == 0 {
            prompt
        } else {
            std::slice::from_ref(&token)
        };
        let logits = native.decode_next_logits(ids, past)?;
        past += ids.len();
        let row = logits
            .iter()
            .next_back()
            .context("missing whole-model logits")?;
        token = super::greedy_token(row)
            .with_context(|| format!("whole Drift logits at step {step}"))?;
        out.push(token);
        drop(logits);
        if step == 0 {
            decode = Instant::now();
        }
    }
    Ok(Timing {
        prefill_ms: decode.duration_since(begin).as_secs_f64() * 1000.,
        decode_ms: decode.elapsed().as_secs_f64() * 1000.,
    })
}

struct Reference {
    serial: Choice,
    tokens: [Vec<u32>; 2],
    identity: Option<[u8; 32]>,
    #[cfg(feature = "ane")]
    rows: NonZeroUsize,
}

fn whole(config: &Config) -> Result<Reference> {
    let target = settings(config);
    let source = Engine::prepare_model_source(&config.path, &target, None, Default::default())?;
    let identity = source.import_identity();
    let mut engine = Engine::from_prepared(source, target)?;
    let prompts = [
        engine.tokenize(&config.prompts[0])?,
        engine.tokenize(&config.prompts[1])?,
    ];
    ensure!(
        prompts.iter().all(|p| !p.is_empty()
            && p.len()
                .checked_add(config.decode_steps.get())
                .is_some_and(|n| n <= config.context.get())),
        "prompts and decode steps must fit the context"
    );
    let mut samples = Vec::new();
    let mut reference = None;
    for round in 0..=config.runs.get() {
        let start = Instant::now();
        let mut predicted = [vec![], vec![]];
        let mut elapsed = 0.;
        for (prompt, out) in prompts.iter().zip(&mut predicted) {
            elapsed +=
                generate(&mut engine, prompt, config.decode_steps.get(), out)?.decode_ms / 1000.;
        }
        let wall = start.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"round":round,"cut":0,"wall_ms":wall*1000.,"aggregate_decode_tps":2.*config.decode_steps.get() as f64/elapsed,"predicted":predicted})
        );
        ensure!(
            reference.get_or_insert_with(|| predicted.clone()) == &predicted,
            "unstable whole-model predictions"
        );
        if round > 0 {
            samples.push(wall);
        }
    }
    Ok(Reference {
        identity,
        #[cfg(feature = "ane")]
        rows: NonZeroUsize::new(prompts[0].len().max(prompts[1].len())).context("empty prompts")?,
        serial: Choice {
            cut: 0,
            overlap: false,
            seconds: median(&mut samples),
        },
        tokens: reference.unwrap(),
    })
}

// Both owners share a process budget, immutable source and compiled programs.
// Mutable KV and residual buffers remain private to each owner.
struct PairBudget {
    manager: ProcessMemoryManager,
    host: OnceLock<HostMemoryAuthority>,
    device: OnceLock<DeviceMemoryAuthority>,
}

impl MemoryAuthorityProvider for PairBudget {
    fn process_memory_manager(&self) -> ProcessMemoryManager {
        self.manager.clone()
    }
    fn host_authority(&self, host: u64, disk: u64) -> Result<HostMemoryAuthority> {
        let shared = self
            .host
            .get_or_init(|| HostMemoryAuthority::new(host, disk));
        ensure!(
            (shared.host_limit(), shared.disk_limit()) == (host, disk),
            "replicas requested different Host or disk limits. Use one shared budget for both workers"
        );
        Ok(shared.clone())
    }
    fn validate_limit(
        &self,
        domain: &DeviceCompatibilityDomain,
        _: nxrt_engine::ResourceLimit,
    ) -> Result<()> {
        ensure!(
            self.device.get().is_none_or(|v| v.domain() == domain),
            "replicas requested different devices. Use the same mapped Drift plugin for both workers"
        );
        Ok(())
    }
    fn authority(
        &self,
        domain: &DeviceCompatibilityDomain,
        bytes: u64,
    ) -> Result<DeviceMemoryAuthority> {
        let shared = self
            .device
            .get_or_init(|| DeviceMemoryAuthority::new(domain.clone(), bytes));
        ensure!(
            shared.domain() == domain && shared.limit_bytes() == bytes,
            "replica device or budget changed. Use the same mapped Drift plugin and limits for both workers"
        );
        Ok(shared.clone())
    }
}

fn expected_forwards(rounds: u64, total: u64, scope: PipelineScope, rows: usize) -> [u64; 3] {
    let split =
        rounds * u64::from(scope.accepts(rows)) + (total - rounds) * u64::from(scope.accepts(1));
    [total - split, split, 0]
}

fn verify_forwards(engine: &mut Engine, cut: usize, expected: [u64; 3]) -> Result<()> {
    let counts = engine
        .native_decode_session_mut()
        .context("missing worker")?
        .fixed_pipeline_counts();
    let required = (cut != 0).then_some(expected);
    ensure!(
        counts == required,
        "cut {cut} expected whole/split/ineligible counts {required:?}, got {counts:?}. Check fixed attention and the plugin Host bindings before deploying"
    );
    Ok(())
}

fn pairs(engine: &mut Engine) -> Result<usize> {
    Ok(engine
        .native_decode_session_mut()
        .context(
            "lost Native worker while counting paired calls. Recheck the plugin configuration",
        )?
        .fixed_pipeline_pairs())
}

#[derive(Clone, Copy)]
struct Trial {
    choice: Choice,
    mean_prefill_ms: f64,
    pairs: usize,
}

fn replicas(
    config: &Config,
    reference: &Reference,
    target: EngineConfig,
    cut: usize,
) -> Result<Trial> {
    let budget: Arc<dyn MemoryAuthorityProvider> = Arc::new(PairBudget {
        manager: ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: config.host_bytes,
            ..ProcessMemoryLimits::UNLIMITED
        })?,
        host: OnceLock::new(),
        device: OnceLock::new(),
    });
    let steps = config.decode_steps.get();
    let pipeline_scope = target.fixed_pipeline.as_ref().map(|p| p.scope);
    let total = config
        .runs
        .get()
        .checked_add(1)
        .and_then(|r| r.checked_mul(steps.checked_add(1)?))
        .context("too many forwards")? as u64;
    let expected = |rows| {
        expected_forwards(
            config.runs.get() as u64 + 1,
            total,
            pipeline_scope.unwrap_or_default(),
            rows,
        )
    };
    let source = Engine::prepare_model_source(
        &config.path,
        &target,
        Some(budget.clone()),
        Default::default(),
    )?;
    ensure!(
        source.import_identity() == reference.identity,
        "checkpoint identity changed during calibration. Restore the original source and tokenizer, then retry"
    );
    let mut local = Engine::from_prepared_with_memory_authority_provider(
        source,
        target.clone(),
        budget.clone(),
    )?;
    let factory = local.native_worker_factory(config.path.clone(), target, budget, true)?;
    let prompt = local.tokenize(&config.prompts[0])?;
    std::thread::scope(|scope| {
        let (start, requests) = mpsc::sync_channel(0);
        let (results, replies) = mpsc::sync_channel(0);
        let worker = scope.spawn(move || -> Result<usize> {
            let mut remote = factory.build_worker()?;
            let prompt = remote.tokenize(&config.prompts[1])?;
            let mut warm = 0;
            for round in 0..=config.runs.get() {
                // Let the caller report the original failure on early shutdown.
                if requests.recv().is_err() {
                    return Ok(0);
                }
                let mut out = Vec::new();
                let timing = generate(&mut remote, &prompt, steps, &mut out)?;
                if round == 0 {
                    warm = pairs(&mut remote)?;
                }
                if results.send((out, timing)).is_err() {
                    return Ok(0);
                }
            }
            verify_forwards(&mut remote, cut, expected(prompt.len()))?;
            Ok(pairs(&mut remote)? - warm)
        });
        let mut warm = 0;
        let measured = (|| -> Result<(Choice, f64)> {
            let mut prefill = Vec::new();
            let mut samples = Vec::new();
            for round in 0..=config.runs.get() {
                let begin = Instant::now();
                start.send(())?;
                let mut out = Vec::new();
                let first = generate(&mut local, &prompt, steps, &mut out)?;
                let (other, second) = replies.recv()?;
                let predicted = [out, other];
                let wall = begin.elapsed().as_secs_f64();
                ensure!(
                    predicted == reference.tokens,
                    "concurrent cut {cut} diverged from the serial reference in round {round}; check the mapped checkpoint and plugin"
                );
                println!(
                    "{}",
                    json!({"round":round,"cut":cut,"replicas":true,"scope":pipeline_scope,"timings":[first,second],"overlap":true,"wall_ms":wall*1000.,"predicted":predicted})
                );
                if round > 0 {
                    prefill.push((first.prefill_ms + second.prefill_ms) / 2.);
                    samples.push(wall);
                } else {
                    warm = pairs(&mut local)?;
                }
            }
            verify_forwards(&mut local, cut, expected(prompt.len()))?;
            Ok((
                Choice {
                    cut,
                    overlap: true,
                    seconds: median(&mut samples),
                },
                median(&mut prefill),
            ))
        })();
        drop(start);
        drop(replies);
        let remote_pairs = worker
            .join()
            .map_err(|_| anyhow::anyhow!("replica panicked"))?
            .context("remote replica failed")?;
        let (choice, mean_prefill_ms) = measured?;
        Ok(Trial {
            choice,
            mean_prefill_ms,
            pairs: remote_pairs + (pairs(&mut local)? - warm),
        })
    })
}

pub fn run(path: &Path) -> Result<()> {
    let config: Config = serde_json::from_reader(std::fs::File::open(path)?)?;
    ensure!(
        !config.cuts.is_empty() && config.cuts.len() <= 16,
        "supply 1 to 16 candidate cuts"
    );
    ensure!(
        config
            .ane_tile_rows
            .is_none_or(|n| i32::try_from(n.get()).is_ok()),
        "ane_tile_rows must fit a positive signed 32-bit width. Choose a smaller tile"
    );
    let margin = config.min_gain_percent.unwrap_or(3.);
    ensure!(
        (0.0..100.).contains(&margin),
        "min_gain_percent must be in [0,100)"
    );
    #[cfg(feature = "ane")]
    if let Some(id) = &config.id {
        ensure!(
            !id.trim().is_empty() && config.compare_replicas,
            "export requires a nonempty catalog id and compare_replicas=true"
        );
    }
    #[cfg(feature = "ane")]
    ensure!(
        config.decode_pair_us.is_none() || config.id.is_some(),
        "decode_pair_us is a worker trial. Supply a catalog id and compare_replicas=true"
    );
    #[cfg(feature = "ane")]
    if let Some(max) = config.ane_tile_search_max {
        ensure!(
            config.id.is_some(),
            "ane_tile_search_max needs replica trials. Set id and compare_replicas=true"
        );
        nxrt_ep_ane::prefill::Profile::validate_prefill_tile_limit(max)?;
    }
    if let Some(cores) = config.cpu_cores {
        nxrt_engine::interop::set_cpu_decode_thread_budget(Some(cores.get()))
            .map_err(anyhow::Error::msg)?;
    }
    let reference = whole(&config)?;
    let serial = reference.serial;
    let direct = if config.compare_replicas {
        let parallel = replicas(&config, &reference, settings(&config), 0)?;
        println!(
            "{}",
            json!({"serial_whole_seconds":serial.seconds,"replica_seconds":parallel.choice.seconds,"mean_prefill_ms":parallel.mean_prefill_ms,"paired_dispatches":parallel.pairs})
        );
        choose(serial, parallel.choice, 0.)
    } else {
        serial
    };
    let mut winner = direct;
    #[cfg(feature = "ane")]
    let mut trials = Vec::new();
    for &candidate in &config.cuts {
        let cut = candidate.get();
        let (tx, rx) = mpsc::sync_channel(1);
        let (reply, out) = mpsc::sync_channel(2);
        let (ready, wait) = mpsc::channel();
        let result = std::thread::scope(|scope| {
            let worker = scope.spawn(|| suffix(&config, cut, rx, reply, ready));
            let result = prefix(&config, cut, &reference, tx, out, wait);
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("suffix panicked"))??;
            result
        })?;
        #[cfg(feature = "ane")]
        for mut plan in result.plans {
            let pairable = matches!(
                plan.models[0].route,
                nxrt_apple_placement::fleet::Route::Pipeline {
                    scope: PipelineScope::All,
                    ..
                }
            );
            let replay = |plan: &nxrt_apple_placement::fleet::FleetPlan| -> Result<_> {
                let mut target = settings(&config);
                plan.configure(&plan.models[0].id, &config.path, &mut target)?;
                let measured = replicas(&config, &reference, target, cut)?;
                println!(
                    "{}",
                    json!({"replica_cut":cut,"seconds":measured.choice.seconds,"mean_prefill_ms":measured.mean_prefill_ms,"paired_dispatches":measured.pairs,"candidate_plan":plan})
                );
                Ok(measured)
            };
            let mut measured = replay(&plan)?;
            if let Some(wait) = config.decode_pair_us.filter(|_| pairable) {
                plan.models[0].decode_pair_us = Some(wait);
                let paired = replay(&plan)?;
                if paired.pairs > 0
                    && choose(measured.choice, paired.choice, margin).seconds
                        < measured.choice.seconds
                {
                    measured = paired;
                } else {
                    plan.models[0].decode_pair_us = None;
                }
            }
            trials.push((measured, plan));
        }
        if let Some(choice) = result
            .choice
            .filter(|choice| choice.seconds < winner.seconds)
        {
            winner = choice;
        }
    }
    let selected = choose(direct, winner, margin);
    println!(
        "{}",
        json!({"selected":selected,"min_gain_percent":margin,"whole_seconds":direct.seconds})
    );
    #[cfg(feature = "ane")]
    if let Some(id) = &config.id {
        let (chosen, plan) = if let Some(index) = deployment_index(
            direct,
            margin,
            config.ane_tile_search_max.is_some(),
            trials.iter().map(|(t, plan)| {
                (
                    *t,
                    plan.models[0].ane_tile_rows == Some(config.profile(false).tile_rows),
                )
            }),
        ) {
            let (trial, plan) = trials.swap_remove(index);
            (trial.choice, plan)
        } else {
            (
                direct,
                assignment(&config, &reference, id, None, direct.overlap)?,
            )
        };
        plan.validate()?;
        println!("{}", json!({"deployment":chosen}));
        println!("{}", serde_json::to_string(&plan)?);
    }
    Ok(())
}

#[cfg(feature = "ane")]
struct Prefix {
    tile_rows: NonZeroUsize,
    cut: NonZeroUsize,
    offers: Vec<nxrt_ep_ane::prefill::RegionEstimate>,
    scope: PipelineScope,
}

#[cfg(feature = "ane")]
fn assignment(
    config: &Config,
    reference: &Reference,
    id: &str,
    prefix: Option<Prefix>,
    concurrent: bool,
) -> Result<nxrt_apple_placement::fleet::FleetPlan> {
    use nxrt_apple_placement::fleet::{Assignment, FleetPlan, Regions, Route};
    let mut bytes = 0u64;
    let tile = prefix.as_ref().map(|p| p.tile_rows);
    let route = if let Some(Prefix {
        cut, offers, scope, ..
    }) = prefix
    {
        let mut regions = Vec::new();
        for offer in offers {
            bytes = bytes
                .checked_add(offer.weight_bytes.get() as u64)
                .context("prefix budget overflow")?;
            regions.push((offer.node.0, offer.weight_bytes));
        }
        Route::Pipeline {
            scope,
            cut,
            regions: Regions(regions),
        }
    } else {
        Route::Drift
    };
    Ok(FleetPlan {
        cpu_cores: config.cpu_cores,
        ane_weight_bytes: bytes,
        ane_max_regions: None,
        load: Default::default(),
        models: vec![Assignment {
            id: id.into(),
            path: config.path.canonicalize()?,
            identity: reference
                .identity
                .context("export requires an imported checkpoint")?,
            context: config.context,
            prompt_rows: reference.rows,
            ane_blockwise: false,
            ane_linear: tile.is_some() && config.ane_linear,
            ane_direct_input: tile.is_some(),
            ane_tile_rows: tile,
            ane_prefill_widths: vec![],
            decode_pair_us: None,
            workers: NonZeroUsize::new(if concurrent { 2 } else { 1 }),
            route,
        }],
    })
}

// Apply the whole-model gate first. Compare against the fastest eligible
// trial in each dimension so a chain of small differences cannot drift
// outside the wall-time window.
#[cfg(feature = "ane")]
fn deployment_index(
    direct: Choice,
    margin: f64,
    search: bool,
    trials: impl Iterator<Item = (Trial, bool)> + Clone,
) -> Option<usize> {
    let eligible = trials
        .enumerate()
        .filter(|(_, (t, _))| choose(direct, t.choice, margin).cut != 0);
    let wall = |(_, (t, _)): &(usize, (Trial, bool))| t.choice.seconds;
    let fastest = eligible
        .clone()
        .min_by(|a, b| wall(a).total_cmp(&wall(b)))?;
    if !search {
        return Some(fastest.0);
    }
    let ratio = 1. - margin / 100.;
    let close = eligible.filter(|t| wall(t) * ratio <= wall(&fastest));
    let prefill = close
        .clone()
        .map(|(_, (t, _))| t.mean_prefill_ms)
        .fold(f64::INFINITY, f64::min);
    close
        .filter(|(_, (t, _))| t.mean_prefill_ms * ratio <= prefill)
        .min_by(|(_, (a, configured_a)), (_, (b, configured_b))| {
            configured_b
                .cmp(configured_a)
                .then_with(|| a.choice.seconds.total_cmp(&b.choice.seconds))
        })
        .map(|(index, _)| index)
}

#[cfg(feature = "ane")]
#[test]
fn tile_search_breaks_wall_time_ties_by_prefill_then_configured_width() {
    let choice = |cut, seconds| Choice {
        cut,
        seconds,
        overlap: true,
    };
    let trial = |seconds, mean_prefill_ms, configured| {
        (
            Trial {
                choice: choice(1, seconds),
                mean_prefill_ms,
                pairs: 0,
            },
            configured,
        )
    };
    let trials = [
        trial(249.08, 127.59, true),
        trial(249.8, 115.38, true),
        trial(248.28, 114.86, false),
        trial(260., 90., false),
    ];
    let pick = |seconds, margin, search| {
        deployment_index(choice(0, seconds), margin, search, trials.iter().copied())
    };
    assert_eq!(pick(302.9, 3., true), Some(1));
    assert_eq!(pick(302.9, 0., true), Some(2));
    assert_eq!(pick(302.9, 3., false), Some(2));
    assert_eq!(pick(256., 3., true), Some(2));
    assert_eq!(pick(255., 3., true), None);
}

fn choose(direct: Choice, candidate: Choice, margin: f64) -> Choice {
    if candidate.seconds < direct.seconds * (1. - margin / 100.) {
        candidate
    } else {
        direct
    }
}

#[test]
fn verify_each_workers_phase_counts_including_warmup() {
    assert_eq!(expected_forwards(6, 36, PipelineScope::All, 20), [0, 36, 0]);
    assert_eq!(
        expected_forwards(6, 36, PipelineScope::Prefill, 20),
        [30, 6, 0]
    );
    let exact = PipelineScope::Exact(NonZeroUsize::new(20).unwrap());
    assert_eq!(expected_forwards(6, 36, exact, 20), [30, 6, 0]);
    assert_eq!(expected_forwards(6, 36, exact, 3), [36, 0, 0]);
    // The peer of a long request can have a single-token prompt.
    assert_eq!(
        expected_forwards(6, 36, PipelineScope::Prefill, 1),
        [36, 0, 0]
    );
}

#[cfg(feature = "ane")]
#[test]
fn export_preserves_the_priced_phase_and_its_banks() -> Result<()> {
    use nxrt_apple_placement::fleet::Route;
    let config: Config = serde_json::from_value(json!({
        "path":std::env::current_exe()?, "library":"unused",
        "host_bytes":1048576, "context":512, "prompts":["first","second"],
        "decode_steps":5, "runs":3, "cuts":[2], "ane_linear":true,"ane_tile_rows":192
    }))?;
    let reference = Reference {
        serial: Choice {
            cut: 0,
            overlap: false,
            seconds: 1.,
        },
        tokens: Default::default(),
        identity: Some([1; 32]),
        rows: NonZeroUsize::new(192).unwrap(),
    };
    for (scope, node) in [
        (PipelineScope::All, 4),
        (PipelineScope::Prefill, 7),
        (PipelineScope::Exact(reference.rows), 7),
    ] {
        let profile = config.profile(scope.accepts(1));
        assert_eq!(profile.min_rows.get(), if scope.accepts(1) { 1 } else { 2 });
        let tile_rows = NonZeroUsize::new(160).unwrap();
        let prefix = Prefix {
            tile_rows,
            cut: NonZeroUsize::new(2).unwrap(),
            offers: vec![nxrt_ep_ane::prefill::RegionEstimate {
                node: nxrt_ir::NodeId(node),
                weight_bytes: NonZeroUsize::new(4096).unwrap(),
                prefill_saved_us: 8.,
                decode_saved_us: 0.,
            }],
            scope,
        };
        let plan = assignment(&config, &reference, "test", Some(prefix), true)?;
        plan.validate()?;
        let m = &plan.models[0];
        assert!(m.ane_linear);
        assert_eq!(m.ane_tile_rows, Some(tile_rows));
        assert!(m.decode_pair_us.is_none());
        let Route::Pipeline {
            scope: actual,
            regions,
            ..
        } = &m.route
        else {
            panic!("missing pipeline")
        };
        assert_eq!(*actual, scope);
        assert_eq!(regions.0[0].0, node);
    }
    let direct = assignment(&config, &reference, "test", None, true)?;
    direct.validate()?;
    assert!(!direct.models[0].ane_linear);
    assert_eq!(direct.models[0].ane_tile_rows, None);
    Ok(())
}

#[test]
fn compare_against_unsplit_with_a_noise_margin() {
    let direct = Choice {
        cut: 0,
        overlap: false,
        seconds: 1.,
    };
    let replicas = Choice {
        cut: 0,
        overlap: true,
        seconds: 0.90,
    };
    let faster = choose(direct, replicas, 0.);
    assert!(faster.overlap);
    assert!(
        !choose(
            direct,
            Choice {
                seconds: 1.,
                ..replicas
            },
            0.
        )
        .overlap
    );
    assert_eq!(
        choose(
            faster,
            Choice {
                cut: 2,
                overlap: true,
                seconds: 0.89
            },
            3.
        )
        .cut,
        0
    );
    let split = Choice {
        cut: 4,
        overlap: true,
        seconds: 0.99,
    };
    assert_eq!(choose(direct, split, 3.).cut, 0);
    assert_eq!(choose(direct, split, 0.).cut, 4);
    assert_eq!(
        choose(
            direct,
            Choice {
                seconds: 0.91,
                ..split
            },
            3.
        )
        .cut,
        4
    );
    assert_eq!(median(&mut [92., 90., 110., 94.]), 93.);
}

fn plugin(config: &Config) -> NativeDecodeDevice {
    NativeDecodeDevice::Plugin {
        library: config.library.clone(),
        registration_name: None,
        session_options: Default::default(),
        provider_name: "ml_drift:metal".into(),
        require_full_graph: true,
        dimension_overrides: vec![],
        plugin_host_resources: Some(NativePluginHostResources::MappedWeights),
    }
}
