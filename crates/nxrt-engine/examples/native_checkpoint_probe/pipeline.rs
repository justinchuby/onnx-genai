//! Compare serial and overlapping two-request schedules on one checkpoint.
use super::apple;
use anyhow::{Context, Result, ensure};
use nxrt_engine::engine::FixedResidual;
use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice, NativePluginHostResources,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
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
}

impl Config {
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

fn prefix(
    config: &Config,
    cut: usize,
    baseline: &[Vec<u32>; 2],
    tx: mpsc::SyncSender<Chunk>,
    rx: mpsc::Receiver<Reply>,
    ready: mpsc::Receiver<Slots>,
) -> Result<Option<Choice>> {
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
        let ep = apple::provider(cpu, apple::profile(true), None)?;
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
        json!({"ane":counters.snapshot(),"staged_bytes":counters.staged_bytes()})
    );
    let serial = median(&mut costs[0]);
    let parallel = median(&mut costs[1]);
    let matches = reference.as_ref() == Some(baseline);
    println!(
        "{}",
        json!({"cut":cut,"matches_whole":matches,"serial_ms":serial*1000.,"overlap_ms":parallel*1000.})
    );
    Ok(matches.then_some(Choice {
        cut,
        overlap: parallel < serial,
        seconds: serial.min(parallel),
    }))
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

fn decoder(config: &Config, host_bytes: u64) -> Result<Engine> {
    let mut settings = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(plugin(config)),
        context_limit: Some(config.context),
        ..Default::default()
    };
    settings.limits.host_ram_limit = nxrt_scheduler::ResourceLimit::Bytes(host_bytes);
    settings.gguf_import.fixed_attention = true;
    Engine::from_dir(&config.path, settings)
}

fn generate(engine: &mut Engine, prompt: &[u32], steps: usize, out: &mut Vec<u32>) -> Result<f64> {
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
    Ok(decode.elapsed().as_secs_f64())
}

fn whole(config: &Config) -> Result<(Choice, [Vec<u32>; 2])> {
    let mut engine = decoder(config, config.host_bytes)?;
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
            elapsed += generate(&mut engine, prompt, config.decode_steps.get(), out)?;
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
    Ok((
        Choice {
            cut: 0,
            overlap: false,
            seconds: median(&mut samples),
        },
        reference.unwrap(),
    ))
}

// Both workers keep their own KV and session. Only the start signal and
// predictions cross threads. Closing either channel releases a blocked peer.
fn replicas(config: &Config, baseline: &[Vec<u32>; 2]) -> Result<Choice> {
    let allowance = config.host_bytes / 2;
    let steps = config.decode_steps.get();
    let mut local = decoder(config, allowance)?;
    let prompt = local.tokenize(&config.prompts[0])?;
    std::thread::scope(|scope| {
        let (start, requests) = mpsc::sync_channel(0);
        let (results, replies) = mpsc::sync_channel(0);
        let worker = scope.spawn(move || -> Result<()> {
            let mut remote = decoder(config, allowance)?;
            let prompt = remote.tokenize(&config.prompts[1])?;
            for () in requests {
                let mut out = Vec::new();
                generate(&mut remote, &prompt, steps, &mut out)?;
                if results.send(out).is_err() {
                    break;
                }
            }
            Ok(())
        });
        let measured = (|| -> Result<Choice> {
            let mut samples = Vec::new();
            for round in 0..=config.runs.get() {
                let begin = Instant::now();
                start.send(())?;
                let mut out = Vec::new();
                generate(&mut local, &prompt, steps, &mut out)?;
                let predicted = [out, replies.recv()?];
                let wall = begin.elapsed().as_secs_f64();
                ensure!(
                    &predicted == baseline,
                    "concurrent whole Drift diverged from the serial reference in round {round}; check the mapped checkpoint and plugin"
                );
                println!(
                    "{}",
                    json!({"round":round,"cut":0,"overlap":true,"wall_ms":wall*1000.,"predicted":predicted})
                );
                if round > 0 {
                    samples.push(wall);
                }
            }
            Ok(Choice {
                cut: 0,
                overlap: true,
                seconds: median(&mut samples),
            })
        })();
        drop(start);
        drop(replies);
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("whole Drift replica panicked"))??;
        measured
    })
}

pub fn run(path: &Path) -> Result<()> {
    let config: Config = serde_json::from_reader(std::fs::File::open(path)?)?;
    ensure!(
        !config.cuts.is_empty() && config.cuts.len() <= 16,
        "supply 1 to 16 candidate cuts"
    );
    let margin = config.min_gain_percent.unwrap_or(3.);
    ensure!(
        (0.0..100.).contains(&margin),
        "min_gain_percent must be in [0,100)"
    );
    let (serial, baseline) = whole(&config)?;
    let direct = if config.compare_replicas {
        let parallel = replicas(&config, &baseline)?;
        println!(
            "{}",
            json!({"serial_whole_seconds":serial.seconds,"replica_seconds":parallel.seconds})
        );
        choose(serial, parallel, 0.)
    } else {
        serial
    };
    let mut winner = direct;
    for &candidate in &config.cuts {
        let cut = candidate.get();
        let (tx, rx) = mpsc::sync_channel(1);
        let (reply, out) = mpsc::sync_channel(2);
        let (ready, wait) = mpsc::channel();
        let choice = std::thread::scope(|scope| {
            let worker = scope.spawn(|| suffix(&config, cut, rx, reply, ready));
            let result = prefix(&config, cut, &baseline, tx, out, wait);
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("suffix panicked"))??;
            result
        })?;
        if let Some(choice) = choice
            && choice.seconds < winner.seconds
        {
            winner = choice;
        }
    }
    let selected = choose(direct, winner, margin);
    println!(
        "{}",
        json!({"selected":selected,"min_gain_percent":margin,"whole_seconds":direct.seconds})
    );
    Ok(())
}

// Apply the margin once against unsplit execution, never between adjacent cuts.
fn choose(direct: Choice, candidate: Choice, margin: f64) -> Choice {
    if candidate.seconds < direct.seconds * (1. - margin / 100.) {
        candidate
    } else {
        direct
    }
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
