//! Atomic signal, sampling and turn-control operations. Neural execution remains
//! in ordinary workflow invokes; all persistent state is an explicit tensor.
use super::*;
use onnx_genai_preprocess::audio::*;
use rand::{Rng, SeedableRng, seq::SliceRandom};
use std::{borrow::Cow, num::NonZeroUsize};

struct Arguments<'a> {
    component: &'a str,
    contract: &'a onnx_genai_metadata::ComponentContract,
    inputs: &'a BTreeMap<String, String>,
    values: &'a PipelineTensors,
    outputs: &'a BTreeMap<String, String>,
}
impl Arguments<'_> {
    fn value(&self, port: &str) -> anyhow::Result<&Value> {
        workflow_adapter_input(self.component, port, self.inputs, self.values)
    }
    fn integers(&self, port: &str) -> anyhow::Result<Vec<i64>> {
        Ok(self.value(port)?.to_vec_i64()?)
    }
    fn integer(&self, port: &str) -> anyhow::Result<i64> {
        let data = self.integers(port)?;
        anyhow::ensure!(
            data.len() == 1,
            "streaming component '{}' port '{port}' requires one integer; correct its workflow binding",
            self.component
        );
        Ok(data[0])
    }
    fn boolean(&self, port: &str) -> anyhow::Result<bool> {
        let value = self.value(port)?;
        anyhow::ensure!(
            value.dtype() == DataType::Bool && value.shape().iter().product::<i64>() == 1,
            "streaming component '{}' port '{port}' requires one bool; correct its workflow binding",
            self.component
        );
        Ok(value.as_raw_bytes()?[0] != 0)
    }
    fn floats(&self, port: &str) -> anyhow::Result<Vec<f32>> {
        Ok(self.value(port)?.to_vec_f32()?)
    }
    fn number(&self, name: &str) -> anyhow::Result<f64> {
        let value = match self.contract.parameters.get(name) {
            Some(ScalarValue::Float(v)) => *v,
            Some(ScalarValue::Integer(v)) => *v as f64,
            _ => anyhow::bail!(
                "streaming component '{}' requires finite numeric parameter '{name}'; supply the original source semantics",
                self.component
            ),
        };
        anyhow::ensure!(
            value.is_finite(),
            "streaming parameter '{name}' is nonfinite; supply finite source semantics"
        );
        Ok(value)
    }
    fn parameter(&self, name: &str) -> anyhow::Result<i64> {
        match self.contract.parameters.get(name) {
            Some(ScalarValue::Integer(value)) => Ok(*value),
            _ => anyhow::bail!(
                "streaming component '{}' requires integer parameter '{name}'; supply its explicit source contract",
                self.component
            ),
        }
    }
    fn size(&self, name: &str) -> anyhow::Result<usize> {
        usize::try_from(self.parameter(name)?)
            .with_context(|| format!("streaming parameter '{name}' must be a representable nonnegative size; correct the source contract"))
    }
    fn positive(&self, name: &str) -> anyhow::Result<NonZeroUsize> {
        NonZeroUsize::new(self.size(name)?).with_context(|| {
            format!("streaming parameter '{name}' must be positive; correct the source contract")
        })
    }
}
fn integer(value: i64) -> anyhow::Result<Value> {
    Ok(Value::from_vec_i64(vec![value], &[])?)
}
fn integers(data: Vec<i64>) -> anyhow::Result<Value> {
    let len = i64::try_from(data.len())?;
    Ok(Value::from_vec_i64(data, &[len])?)
}
fn floats(data: Vec<f32>) -> anyhow::Result<Value> {
    let len = i64::try_from(data.len())?;
    Ok(Value::from_vec_f32(data, &[len])?)
}
fn boolean(value: bool) -> anyhow::Result<Value> {
    Ok(Value::from_raw_bytes(
        vec![u8::from(value)],
        &[],
        DataType::Bool,
    )?)
}
fn window(args: &Arguments<'_>) -> anyhow::Result<AnalysisWindow> {
    let spelling = workflow_contract_parameter(args.contract, "window")?;
    anyhow::ensure!(
        spelling == "periodic_hann",
        "streaming window {spelling:?} is unsupported; declare periodic_hann or supply a registered synthesis implementation"
    );
    Ok(AnalysisWindow {
        function: WindowFunction::Hann,
        sampling: WindowSampling::Periodic,
    })
}
fn status(args: &Arguments<'_>, length: usize) -> anyhow::Result<Vec<i64>> {
    let status = args.integers("status")?;
    anyhow::ensure!(
        status.len() == length && status[..2].iter().all(|v| matches!(v, 0 | 1)),
        "streaming status must contain {length} integers with boolean started/finished flags; restore matching state or reset the stream"
    );
    Ok(status)
}

fn log_mel(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let config = LogMelConfig {
        n_mels: args.positive("mel_bins")?.get(),
        sample_rate: u32::try_from(args.positive("sample_rate")?.get())?,
        n_fft: args.positive("fft")?.get(),
        hop_length: args.positive("hop")?.get(),
        win_length: args.positive("window_length")?.get(),
        window: window(args)?,
        center_padding: CenterPadding::None,
        frame_count: AnalysisFrameCount::CompleteWindows,
        projection: SpectrumProjection::Power,
        logarithm: MelLogarithm::new(
            MelLogBase::Base10,
            MelFloorMode::Clamp,
            args.number("floor")? as f32,
        )?,
    };
    let bins = config.n_mels;
    let alignment = args.positive("alignment")?;
    let mut analysis = StreamingLogMel::new(
        config,
        alignment,
        args.positive("max_chunk_samples")?,
        args.number("normalization_offset")? as f32,
        args.number("normalization_divisor")? as f32,
    )?;
    let reset = args.boolean("reset")?;
    if !reset {
        let flags = status(args, 2)?;
        analysis.restore(StreamingLogMelState {
            pending: args.floats("pending")?,
            started: flags[0] != 0,
            finished: flags[1] != 0,
        })?;
    }
    let features = analysis.push(&args.floats("pcm")?, args.boolean("finalize")?)?;
    let frames = features.n_frames;
    let tokens = frames.div_ceil(alignment.get());
    let start = if reset { 0 } else { args.integer("position")? };
    let end = start.checked_add(i64::try_from(tokens)?).filter(|_|start>=0)
        .context("audio encoder position is negative or overflowed; reset the utterance or shorten its duration")?;
    let state = analysis.state();
    Ok(BTreeMap::from([
        (
            "features",
            Value::from_vec_f32(
                features.data,
                &[1, 1, i64::try_from(bins)?, i64::try_from(frames)?],
            )?,
        ),
        (
            "positions",
            Value::from_vec_i64((start..end).collect(), &[1, i64::try_from(tokens)?])?,
        ),
        ("next_position", integers(vec![end])?),
        ("pending", floats(state.pending)?),
        (
            "status",
            integers(vec![i64::from(state.started), i64::from(state.finished)])?,
        ),
        ("has_features", boolean(frames != 0)?),
        ("count", integer(i64::try_from(tokens)?)?),
    ]))
}

fn istft(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let config = StreamingIstftConfig {
        n_fft: args.positive("fft")?.get(),
        hop_length: args.positive("hop")?.get(),
        window: window(args)?,
        trim_start: args.size("trim_start")?,
        trim_end: args.size("trim_end")?,
        max_frames_per_call: args.positive("max_frames")?,
    };
    let mut synthesis = StreamingIstft::new(config)?;
    if !args.boolean("reset")? {
        let flags = status(args, 3)?;
        synthesis.restore(StreamingIstftState {
            overlap: args.floats("overlap")?,
            envelope: args.floats("envelope")?,
            started: flags[0] != 0,
            finished: flags[1] != 0,
            skip: usize::try_from(flags[2]).context(
                "synthesis trim state is negative; restore a matching state or reset the response",
            )?,
        })?;
    }
    let pcm = synthesis.push(&args.floats("polar")?, args.boolean("finalize")?)?;
    let state = synthesis.state();
    Ok(BTreeMap::from([
        ("pcm", floats(pcm)?),
        ("overlap", floats(state.overlap)?),
        ("envelope", floats(state.envelope)?),
        (
            "status",
            integers(vec![
                i64::from(state.started),
                i64::from(state.finished),
                i64::try_from(state.skip)?,
            ])?,
        ),
    ]))
}

fn rng(args: &Arguments<'_>) -> anyhow::Result<rand::rngs::StdRng> {
    let seed = args.integer("rng")?;
    Ok(rand::rngs::StdRng::seed_from_u64(u64::from_ne_bytes(
        seed.to_ne_bytes(),
    )))
}
fn rng_value(rng: &mut rand::rngs::StdRng) -> anyhow::Result<Value> {
    integers(vec![i64::from_ne_bytes(rng.random::<u64>().to_ne_bytes())])
}
fn mask_init(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let count = args.positive("codebooks")?.get();
    let mut rng = rng(args)?;
    let mut order = (0..i64::try_from(count)?).collect::<Vec<_>>();
    order.shuffle(&mut rng);
    Ok(BTreeMap::from([
        (
            "codes",
            Value::from_vec_i64(vec![-1; count], &[1, i64::try_from(count)?])?,
        ),
        ("order", integers(order)?),
        ("rng", rng_value(&mut rng)?),
    ]))
}

fn sample_row(
    logits: &[f32],
    temperature: f32,
    rng: &mut rand::rngs::StdRng,
) -> anyhow::Result<i64> {
    anyhow::ensure!(
        !logits.is_empty()
            && logits.iter().all(|v| !v.is_nan() && *v != f32::INFINITY)
            && logits.iter().any(|v| v.is_finite()),
        "sampling row is empty, nonfinite or entirely masked; correct logits and the allowed-token mask before continuing"
    );
    let token = if temperature == 0. {
        crate::sampling::sample_greedy(logits)
    } else {
        crate::sampling::sample_categorical(logits, rng.random::<f32>())
    };
    Ok(i64::from(token))
}

fn sampling_logits(value: &Value) -> anyhow::Result<Cow<'_, [f32]>> {
    // The copy accessor also supports unaligned host buffers and remains the
    // source of the existing dtype/device errors when borrowing is unavailable.
    match value.as_slice_f32() {
        Ok(logits) => Ok(Cow::Borrowed(logits)),
        Err(_) => Ok(Cow::Owned(value.to_vec_f32()?)),
    }
}

fn mask_sample(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let books = args.positive("codebooks")?.get();
    let vocabulary = args.positive("vocabulary")?.get();
    let mut codes = args.integers("codes")?;
    let order = args.integers("order")?;
    let schedule = args.integers("schedule")?;
    let round = usize::try_from(args.integer("round")?)
        .context("MaskGIT round is negative; bind the zero-based reveal iteration")?;
    let logits = sampling_logits(args.value("logits")?)?;
    let history = args.integers("history")?;
    let history_limit = args.size("history_limit")?;
    let mut sorted = order.clone();
    sorted.sort_unstable();
    let total = schedule.iter().try_fold(0usize, |n, &v| {
        n.checked_add(usize::try_from(v).ok().filter(|v| *v > 0)?)
    });
    anyhow::ensure!(
        books.checked_mul(vocabulary) == Some(logits.len())
            && codes.len() == books
            && sorted == (0..i64::try_from(books)?).collect::<Vec<_>>()
            && total == Some(books)
            && round < schedule.len()
            && history.len().is_multiple_of(books)
            && history.len() / books <= history_limit
            && codes
                .iter()
                .all(|v| *v == -1 || (0..vocabulary as i64).contains(v))
            && history.iter().all(|v| (0..vocabulary as i64).contains(v)),
        "MaskGIT requires one valid code per book (or -1 mask), a codebook permutation, a positive schedule summing to {books}, logits [{books},{vocabulary}], and bounded valid per-book history; correct the component inputs"
    );
    let temperature = args.number("temperature")? as f32;
    let penalty = args.number("repetition_penalty")? as f32;
    let top_k = args.size("top_k")?;
    anyhow::ensure!(
        top_k <= vocabulary,
        "speech top_k={top_k} exceeds vocabulary={vocabulary}; use zero to disable it or a supported candidate count"
    );
    anyhow::ensure!(
        temperature.is_finite() && temperature >= 0. && penalty.is_finite() && penalty > 0.,
        "speech temperature must be finite/nonnegative and repetition_penalty finite/positive; correct the authored sampling parameters"
    );
    let begin = schedule[..round].iter().map(|v| *v as usize).sum::<usize>();
    let end = begin + schedule[round] as usize;
    let mut rng = rng(args)?;
    for (rank, &book) in order.iter().enumerate() {
        let book = book as usize;
        anyhow::ensure!(
            (rank < begin) == (codes[book] >= 0),
            "MaskGIT codebook {book} is inconsistent with round {round}; preserve prior reveals and mask all unrevealed books"
        );
    }
    let mut row = Vec::with_capacity(vocabulary);
    let mut repeated = vec![false; vocabulary];
    let filter_top_k = top_k > 0 && top_k < vocabulary;
    let mut ranked = Vec::with_capacity(if filter_top_k { vocabulary } else { 0 });
    let frames = history.chunks_exact(books);
    for &book in &order[begin..end] {
        let book = book as usize;
        for frame in frames.clone() {
            repeated[frame[book] as usize] = true;
        }
        let source = &logits[book * vocabulary..(book + 1) * vocabulary];
        row.clear();
        row.extend(source.iter().zip(&repeated).map(|(&score, &repeat)| {
            let mut score = score;
            if repeat {
                score = if score >= 0. {
                    score / penalty
                } else {
                    score * penalty
                };
            }
            if temperature > 0. {
                score /= temperature;
            }
            score
        }));
        if filter_top_k {
            ranked.clear();
            ranked.extend_from_slice(&row);
            let (_, threshold, _) = ranked.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a));
            for value in &mut row {
                if *value < *threshold {
                    *value = f32::NEG_INFINITY;
                }
            }
        }
        codes[book] = sample_row(&row, temperature, &mut rng)?;
        for frame in frames.clone() {
            repeated[frame[book] as usize] = false;
        }
    }
    Ok(BTreeMap::from([
        (
            "codes",
            Value::from_vec_i64(codes, &[1, i64::try_from(books)?])?,
        ),
        ("rng", rng_value(&mut rng)?),
    ]))
}

fn text_sample(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let value = args.value("logits")?;
    let shape = value.shape();
    anyhow::ensure!(
        shape.len() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0,
        "text sampling requires logits [1,positions,vocabulary] with nonempty positions; prefill the actual prompt first"
    );
    let vocabulary = usize::try_from(shape[2])?;
    let logits = sampling_logits(value)?;
    let mut row = logits[logits.len() - vocabulary..].to_vec();
    let mask = args.value("mask")?;
    anyhow::ensure!(
        mask.dtype() == DataType::Bool
            && (mask.shape() == [0] || mask.shape() == [i64::try_from(vocabulary)?]),
        "text token mask must be bool[0] or bool[{vocabulary}]; bind the complete admitted vocabulary mask"
    );
    for (score, &allowed) in row.iter_mut().zip(mask.as_raw_bytes()?) {
        if allowed == 0 {
            *score = f32::NEG_INFINITY;
        }
    }
    for token in args.integers("suppressed_tokens")? {
        let index = usize::try_from(token).ok().filter(|i| *i < vocabulary)
            .with_context(|| format!("suppressed text token {token} is outside vocabulary 0..{vocabulary}; correct the source-authored sampling policy"))?;
        row[index] = f32::NEG_INFINITY;
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    let token = sample_row(&row, 0., &mut rng)?;
    Ok(BTreeMap::from([
        ("tokens", integers(vec![token])?),
        ("token_ids", Value::from_vec_i64(vec![token], &[1, 1])?),
    ]))
}

fn layout(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let source = args.value("sequence")?;
    let shape = source.shape();
    anyhow::ensure!(
        shape.len() == 3 && shape[0] == 1,
        "sequence layout requires [1,positions,width]; bind the declared neural sequence output"
    );
    let length = shape[1]
        .checked_mul(i64::try_from(args.positive("positions_per_item")?.get())?)
        .context(
            "sequence position expansion overflowed; reduce the declared positions_per_item",
        )?;
    let start = args.integer("position")?;
    let end = start
        .checked_add(length)
        .filter(|_| start >= 0 && length >= 0)
        .context(
            "sequence positions are negative or overflowed; reset the session or reduce context",
        )?;
    if let Some(ScalarValue::Integer(limit)) = args.contract.parameters.get("context_limit") {
        anyhow::ensure!(
            end <= *limit,
            "sequence would reach position {end}, beyond context_limit={limit}; start a new session or select a larger supported context"
        );
    }
    let mut produced = BTreeMap::from([
        (
            "positions",
            Value::from_vec_i64((start..end).collect(), &[1, length])?,
        ),
        ("next_position", integers(vec![end])?),
        ("nonempty", boolean(length != 0)?),
    ]);
    if args.outputs.contains_key("last") {
        let last = if shape[1] == 0 {
            Vec::new()
        } else {
            let width = usize::try_from(shape[2])?;
            let data = source.to_vec_f32()?;
            data[data.len() - width..].to_vec()
        };
        produced.insert(
            "last",
            Value::from_vec_f32(last, &[1, i64::from(shape[1] != 0), shape[2]])?,
        );
    }
    Ok(produced)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Text = 0,
    Audio = 1,
    MixedText = 2,
    MixedAudio = 3,
    Tail = 4,
    Done = 5,
}
impl TryFrom<i64> for Phase {
    type Error = anyhow::Error;
    fn try_from(v: i64) -> anyhow::Result<Self> {
        match v {
            0 => Ok(Self::Text),
            1 => Ok(Self::Audio),
            2 => Ok(Self::MixedText),
            3 => Ok(Self::MixedAudio),
            4 => Ok(Self::Tail),
            5 => Ok(Self::Done),
            _ => anyhow::bail!(
                "interleave phase {v} is invalid; restore the declared turn state or begin a new response"
            ),
        }
    }
}
fn interleave(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let state = args.integers("state")?;
    anyhow::ensure!(
        state.len() == 3 && state[1] >= 0 && matches!(state[2], 0 | 1),
        "interleave state requires [phase,remaining,text_done]; restore the matching turn state or begin a new response"
    );
    let mut phase = Phase::try_from(state[0])?;
    let mut remaining = state[1];
    let mut text_done = state[2] != 0;
    let text_quota = i64::try_from(args.positive("text_quota")?.get())?;
    let audio_quota = i64::try_from(args.positive("audio_quota")?.get())?;
    let action = workflow_contract_parameter(args.contract, "action")?;
    let audio_start = args.parameter("audio_start")?;
    let mixed_start = args.parameter("mixed_start")?;
    let text_end = args.parameter("text_end")?;
    let eos = args.integers("ending_tokens")?;
    let mut public = Vec::new();
    let mut codes = Vec::new();
    let mut history = args.integers("history")?;
    let books = args.positive("codebooks")?.get();
    let vocabulary = i64::try_from(args.positive("vocabulary")?.get())?;
    let history_limit = args.size("history_limit")?;
    let audio_eos = args.parameter("audio_eos")?;
    anyhow::ensure!(
        (0..vocabulary).contains(&audio_eos)
            && !eos.is_empty()
            && history.len().is_multiple_of(books)
            && history.len() / books <= history_limit
            && history
                .iter()
                .all(|v| (0..vocabulary).contains(v) && *v != audio_eos),
        "interleave requires a valid audio EOS, text endings and bounded per-book history; correct source semantics or restore matching state"
    );
    let mut speech = false;
    let mut speech_ended = false;
    let mut text_eos = false;
    match action {
        "begin" => {
            let prefix = args.integers("tokens")?;
            phase = match prefix.last() {
                Some(v) if *v == audio_start => Phase::Audio,
                Some(v) if *v == mixed_start => Phase::MixedText,
                _ => Phase::Text,
            };
            remaining = if phase == Phase::MixedText {
                text_quota
            } else {
                0
            };
            text_done = false;
            history.clear();
        }
        "cancel" => {
            phase = Phase::Done;
            remaining = 0;
            text_done = false;
            history.clear();
        }
        "text" => {
            anyhow::ensure!(
                matches!(phase, Phase::Text | Phase::MixedText),
                "interleave text slot requested in phase {phase:?}; branch on the declared next slot before sampling"
            );
            let token = args.integer("tokens")?;
            if eos.contains(&token) {
                phase = Phase::Done;
                text_eos = true;
                public.push(token);
            } else if token == text_end {
                if phase == Phase::MixedText {
                    text_done = true;
                    phase = Phase::Tail;
                    remaining = 0;
                } else {
                    phase = Phase::Done;
                }
            } else if phase == Phase::Text && token == audio_start {
                phase = Phase::Audio;
            } else if phase == Phase::Text && token == mixed_start {
                phase = Phase::MixedText;
                remaining = text_quota;
            } else {
                public.push(token);
                if phase == Phase::MixedText {
                    anyhow::ensure!(
                        remaining > 0 && remaining <= text_quota,
                        "mixed text quota {remaining} is invalid; restore the matching response state"
                    );
                    remaining -= 1;
                    if remaining == 0 {
                        phase = Phase::MixedAudio;
                        remaining = audio_quota;
                    }
                }
            }
        }
        "audio" => {
            anyhow::ensure!(
                matches!(phase, Phase::Audio | Phase::MixedAudio | Phase::Tail),
                "interleave audio slot requested in phase {phase:?}; branch on the declared next slot before sampling"
            );
            codes = args.integers("codes")?;
            anyhow::ensure!(
                codes.len() == books && codes.iter().all(|v| (0..vocabulary).contains(v)),
                "audio frame requires {books} code IDs in 0..{vocabulary}; never pass masked or out-of-range IDs to feedback or codec"
            );
            if codes.contains(&audio_eos) {
                codes.fill(audio_eos);
                phase = Phase::Text;
                remaining = 0;
                speech_ended = true;
            } else {
                speech = true;
                history.extend_from_slice(&codes);
                let keep = history_limit
                    .checked_mul(books)
                    .context("speech history geometry overflow; reduce history_limit")?;
                if history.len() > keep {
                    history.drain(..history.len() - keep);
                }
                if phase == Phase::MixedAudio {
                    anyhow::ensure!(
                        remaining > 0 && remaining <= audio_quota,
                        "mixed audio quota {remaining} is invalid; restore the matching response state"
                    );
                    remaining -= 1;
                    if remaining == 0 {
                        phase = Phase::MixedText;
                        remaining = text_quota;
                    }
                }
            }
        }
        _ => {
            anyhow::bail!("unknown interleave action {action:?}; use begin, cancel, text or audio")
        }
    }
    Ok(BTreeMap::from([
        (
            "state",
            integers(vec![phase as i64, remaining, i64::from(text_done)])?,
        ),
        (
            "slot",
            integer(match phase {
                Phase::Text | Phase::MixedText => 0,
                Phase::Done => 2,
                _ => 1,
            })?,
        ),
        ("done", boolean(phase == Phase::Done)?),
        ("speech", boolean(speech)?),
        ("speech_ended", boolean(speech_ended)?),
        ("text_eos", boolean(text_eos)?),
        ("tokens", integers(public)?),
        (
            "codes",
            Value::from_vec_i64(
                codes.clone(),
                &[
                    1,
                    i64::try_from(codes.len() / books)?,
                    i64::try_from(books)?,
                ],
            )?,
        ),
        (
            "feedback_codes",
            Value::from_vec_i64(codes.clone(), &[1, i64::try_from(codes.len())?])?,
        ),
        (
            "history",
            Value::from_vec_i64(
                history.clone(),
                &[i64::try_from(history.len() / books)?, i64::try_from(books)?],
            )?,
        ),
    ]))
}

fn quantum(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let op = args.integer("operation")?;
    let budget = args.integer("budget")?;
    let active = args.boolean("active")?;
    let receiving = args.boolean("receiving")?;
    let tokens = args.integers("tokens")?;
    anyhow::ensure!(
        matches!(op, 0 | 3..=8) && budget >= -1,
        "turn-based realtime requires operation 0 or 3..8 and budget -1 or nonnegative; this workflow does not support ASR or duplex operation"
    );
    anyhow::ensure!(
        !(receiving && matches!(op, 5 | 6)),
        "text/response start arrived during an uncommitted audio turn; commit or cancel input audio first"
    );
    anyhow::ensure!(
        !(active && matches!(op, 3 | 5 | 6)),
        "new input/response arrived while a response is active; cancel or finish the previous response before starting another turn"
    );
    let starting = op == 6;
    anyhow::ensure!(
        !starting || !tokens.is_empty() || args.integer("position")? > 0,
        "response start has no prompt or cached context; prefill session/text/audio input before generating"
    );
    let generating = starting || (op == 7 && active);
    let next_active = if op == 8 {
        false
    } else if starting {
        true
    } else {
        active
    };
    let tokens_len = i64::try_from(tokens.len())?;
    Ok(BTreeMap::from([
        ("operation", integer(op)?),
        ("token_ids", Value::from_vec_i64(tokens, &[1, tokens_len])?),
        ("has_tokens", boolean(tokens_len != 0)?),
        ("token_count", integer(tokens_len)?),
        ("open_audio", boolean(op == 3 && !receiving)?),
        ("close_audio", boolean(op == 4 && receiving)?),
        ("generate", boolean(generating && budget != 0)?),
        ("active", boolean(next_active)?),
        (
            "receiving",
            boolean(if op == 8 || op == 4 {
                false
            } else if op == 3 {
                true
            } else {
                receiving
            })?,
        ),
    ]))
}

fn finish(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let state = args.integers("state")?;
    anyhow::ensure!(
        state.len() == 3,
        "response result requires the three-field interleave state; bind the actual next turn state"
    );
    let phase = Phase::try_from(state[0])?;
    let generated = args.boolean("generated")?;
    let op = args.integer("operation")?;
    let budget = args.integer("budget")?;
    let exhausted = matches!(op, 6 | 7) && budget >= 0 && i64::from(generated) >= budget;
    let done = op == 8 || phase == Phase::Done || exhausted;
    let active = args.boolean("active")? && !done;
    Ok(BTreeMap::from([
        ("active", boolean(active)?),
        ("done", boolean(done)?),
        (
            "output_limit_reached",
            boolean(exhausted && phase != Phase::Done && op != 8)?,
        ),
        ("needs_input", boolean(!active)?),
        ("output_tokens", integer(i64::from(generated))?),
        (
            "flush",
            boolean(done && op != 8 && args.boolean("speech_open")?)?,
        ),
    ]))
}

fn scalar_add(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let value = args
        .integer("left")?
        .checked_add(args.integer("right")?)
        .context("workflow token count overflowed int64; shorten the session")?;
    Ok(BTreeMap::from([("value", integer(value)?)]))
}
fn append(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    let previous = args.value("previous")?;
    let next = args.value("next")?;
    let limit = usize::try_from(args.integer("limit")?)
        .context("streaming append limit must be a nonnegative representable extent")?;
    anyhow::ensure!(
        previous.shape().len() == 1 && next.shape().len() == 1,
        "streaming append requires vector buffers; bind rank-one values"
    );
    let total = previous.shape()[0]
        .checked_add(next.shape()[0])
        .and_then(|v| usize::try_from(v).ok())
        .context("streaming append extent overflowed; reduce the quantum")?;
    anyhow::ensure!(
        total <= limit,
        "streaming append has {total} items, exceeding the declared quantum limit {limit}; reduce the quantum or declare the actual maximum"
    );
    Ok(BTreeMap::from([(
        "value",
        append_workflow_value(previous, next, 0)?,
    )]))
}
fn invert(args: &Arguments<'_>) -> anyhow::Result<BTreeMap<&'static str, Value>> {
    Ok(BTreeMap::from([(
        "value",
        boolean(!args.boolean("input")?)?,
    )]))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute(
    _runtime: &WorkflowRuntime,
    component: &str,
    inputs: &BTreeMap<String, String>,
    outputs: &BTreeMap<String, String>,
    declaration: &onnx_genai_metadata::WorkflowComponent,
    values: &mut PipelineTensors,
    _symbols: &HashMap<String, i64>,
    component_symbols: &mut HashMap<String, i64>,
) -> anyhow::Result<()> {
    let contract=declaration.contract.as_ref().with_context(||format!(
        "streaming component '{component}' has no explicit parameter contract; declare its signal/sampling/control semantics"))?;
    let args = Arguments {
        component,
        contract,
        inputs,
        values,
        outputs,
    };
    let action = workflow_contract_parameter(contract, "action")?;
    let produced=match action {
        "log_mel"=>log_mel(&args), "istft"=>istft(&args), "mask_init"=>mask_init(&args),
        "mask_sample"=>mask_sample(&args), "text_sample"=>text_sample(&args), "layout"=>layout(&args),
        "begin"|"cancel"|"text"|"audio"=>interleave(&args),
        "quantum"=>quantum(&args),"finish"=>finish(&args),"scalar_add"=>scalar_add(&args),
        "append"=>append(&args),
        "not"=>invert(&args),
        _=>anyhow::bail!("streaming component '{component}' action {action:?} is unsupported; select a registered atomic streaming operation"),
    }.with_context(||format!("streaming component '{component}' ({action})"))?;
    for port in outputs.keys() {
        anyhow::ensure!(
            produced.contains_key(port.as_str()),
            "streaming component '{component}' action {action:?} has no output port '{port}'; bind an output declared by that operation"
        );
    }
    for (port, value) in produced {
        if outputs.contains_key(port) {
            insert_workflow_adapter_output(
                component,
                port,
                value,
                outputs,
                declaration,
                values,
                component_symbols,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_logits_borrows_host_storage_and_preserves_dtype_errors() {
        let value = Value::from_vec_f32(vec![1., -0., f32::NEG_INFINITY], &[1, 1, 3]).unwrap();
        let logits = sampling_logits(&value).unwrap();
        assert!(matches!(logits, Cow::Borrowed(_)));
        assert_eq!(logits.as_ptr(), value.as_slice_f32().unwrap().as_ptr());
        assert_eq!(logits[1].to_bits(), (-0.0f32).to_bits());
        let wrong_dtype = integers(vec![1, 2, 3]).unwrap();
        assert_eq!(
            sampling_logits(&wrong_dtype).unwrap_err().to_string(),
            wrong_dtype.to_vec_f32().unwrap_err().to_string()
        );
    }

    fn run(
        action: &str,
        parameters: &[(&str, ScalarValue)],
        inputs: BTreeMap<&str, Value>,
    ) -> anyhow::Result<BTreeMap<&'static str, Value>> {
        let mut parameters = parameters
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect::<BTreeMap<_, _>>();
        parameters.insert("action".into(), ScalarValue::String(action.into()));
        let contract = onnx_genai_metadata::ComponentContract {
            id: "onnx-genai.streaming-audio".into(),
            version: "1".into(),
            equivalence: Default::default(),
            bindings: Default::default(),
            parameters,
        };
        let bindings = inputs
            .keys()
            .map(|k| (k.to_string(), k.to_string()))
            .collect();
        let values = inputs
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let outputs = BTreeMap::new();
        let args = Arguments {
            component: "test",
            contract: &contract,
            inputs: &bindings,
            values: &values,
            outputs: &outputs,
        };
        match action {
            "mask_sample" => mask_sample(&args),
            "text_sample" => text_sample(&args),
            "append" => append(&args),
            "finish" => finish(&args),
            "begin" | "cancel" | "audio" | "text" => interleave(&args),
            _ => anyhow::bail!("test action {action} has no test executor"),
        }
    }
    #[test]
    fn quantum_pcm_collection_preserves_tail_and_refuses_oversized_append() {
        let inputs = |limit| {
            BTreeMap::from([
                ("previous", floats(vec![0.25, -0.5]).unwrap()),
                ("next", floats(vec![0.75]).unwrap()),
                ("limit", integer(limit).unwrap()),
            ])
        };
        let output = run("append", &[], inputs(3)).unwrap();
        assert_eq!(output["value"].to_vec_f32().unwrap(), [0.25, -0.5, 0.75]);
        let error = run("append", &[], inputs(2))
            .err()
            .expect("bound must reject");
        assert!(
            error
                .to_string()
                .contains("exceeding the declared quantum limit 2"),
            "{error}"
        );
    }
    fn speech_parameters() -> Vec<(&'static str, ScalarValue)> {
        vec![
            ("codebooks", ScalarValue::Integer(3)),
            ("vocabulary", ScalarValue::Integer(4)),
            ("history_limit", ScalarValue::Integer(2)),
            ("temperature", ScalarValue::Float(0.)),
            ("repetition_penalty", ScalarValue::Float(2.)),
            ("top_k", ScalarValue::Integer(0)),
            ("text_quota", ScalarValue::Integer(2)),
            ("audio_quota", ScalarValue::Integer(2)),
            ("audio_start", ScalarValue::Integer(10)),
            ("mixed_start", ScalarValue::Integer(11)),
            ("text_end", ScalarValue::Integer(12)),
            ("audio_eos", ScalarValue::Integer(3)),
        ]
    }
    #[test]
    fn scheduled_reveal_preserves_masked_books_and_applies_book_specific_history() {
        let params = speech_parameters();
        let inputs = |codes: Vec<i64>, round: i64| {
            BTreeMap::from([
                ("codes", integers(codes).unwrap()),
                ("order", integers(vec![2, 0, 1]).unwrap()),
                ("schedule", integers(vec![1, 2]).unwrap()),
                ("round", integer(round).unwrap()),
                (
                    "history",
                    Value::from_vec_i64(vec![0, 1, 2], &[1, 3]).unwrap(),
                ),
                (
                    "logits",
                    Value::from_vec_f32(
                        vec![4., 3., 1., 0., 3., 4., 1., 0., 2., 3., 4., 0.],
                        &[1, 3, 4],
                    )
                    .unwrap(),
                ),
                ("rng", integers(vec![42]).unwrap()),
            ])
        };
        let first = run("mask_sample", &params, inputs(vec![-1; 3], 0)).unwrap();
        assert_eq!(first["codes"].to_vec_i64().unwrap(), [-1, -1, 1]);
        let second = run(
            "mask_sample",
            &params,
            inputs(first["codes"].to_vec_i64().unwrap(), 1),
        )
        .unwrap();
        assert_eq!(second["codes"].to_vec_i64().unwrap(), [1, 0, 1]);
        assert!(
            run("mask_sample", &params, inputs(vec![0, -1, -1], 0))
                .err()
                .expect("invalid reveal")
                .to_string()
                .contains("inconsistent")
        );
        let mut invalid = inputs(vec![-1; 3], 0);
        invalid.insert("order", integers(vec![0, 0, 1]).unwrap());
        assert!(
            run("mask_sample", &params, invalid)
                .err()
                .expect("invalid permutation")
                .to_string()
                .contains("permutation")
        );
    }

    fn reference_speech_row(
        source: &[f32],
        history: &[i64],
        temperature: f32,
        penalty: f32,
        top_k: usize,
        rng: &mut rand::rngs::StdRng,
    ) -> i64 {
        let mut logits = source.to_vec();
        for (token, score) in logits.iter_mut().enumerate() {
            if history.contains(&(token as i64)) {
                if *score >= 0. {
                    *score /= penalty;
                } else {
                    *score *= penalty;
                }
            }
            if temperature > 0. {
                *score /= temperature;
            }
        }
        if (1..logits.len()).contains(&top_k) {
            let mut sorted = logits.clone();
            sorted.sort_by(|left, right| right.total_cmp(left));
            for score in &mut logits {
                if *score < sorted[top_k - 1] {
                    *score = f32::NEG_INFINITY;
                }
            }
        }
        i64::from(if temperature == 0. {
            crate::sampling::sample_greedy(&logits)
        } else {
            crate::sampling::sample_categorical(&logits, rng.random::<f32>())
        })
    }

    #[test]
    fn maskgit_matches_seeded_reference_through_three_reveal_rounds() {
        let order = [7, 0, 9, 3, 11, 1, 8, 4, 2, 10, 5, 6];
        let pattern = [4., 2., 2., -1., -2., -0., 0., f32::NEG_INFINITY];
        let logits = (0..12)
            .flat_map(|book| (0..8).map(move |token| pattern[(token + 8 - book % 8) % 8]))
            .collect::<Vec<_>>();
        let history = [0, 0, 3]
            .into_iter()
            .flat_map(|offset| (0..12).map(move |book| (book + offset) % 8))
            .collect::<Vec<i64>>();

        for (temperature, penalty, top_k) in
            [(0., 2., 1), (0.75, 2., 1), (1.25, 0.5, 0), (0.75, 2., 8)]
        {
            let params = [
                ("codebooks", ScalarValue::Integer(12)),
                ("vocabulary", ScalarValue::Integer(8)),
                ("history_limit", ScalarValue::Integer(3)),
                ("temperature", ScalarValue::Float(temperature)),
                ("repetition_penalty", ScalarValue::Float(penalty)),
                ("top_k", ScalarValue::Integer(top_k)),
            ];
            for seed in [0, 1, 42, -1] {
                let mut codes = vec![-1; 12];
                let mut expected = codes.clone();
                let mut next_seed: i64 = seed;
                for (round, books) in order.chunks_exact(4).enumerate() {
                    let mut reference_rng = rand::rngs::StdRng::seed_from_u64(next_seed as u64);
                    for &book in books {
                        let book_history = [history[book], history[12 + book], history[24 + book]];
                        expected[book] = reference_speech_row(
                            &logits[8 * book..8 * (book + 1)],
                            &book_history,
                            temperature as f32,
                            penalty as f32,
                            top_k as usize,
                            &mut reference_rng,
                        );
                    }
                    let output = run(
                        "mask_sample",
                        &params,
                        BTreeMap::from([
                            ("codes", integers(codes).unwrap()),
                            (
                                "order",
                                integers(order.iter().map(|&book| book as i64).collect()).unwrap(),
                            ),
                            ("schedule", integers(vec![4, 4, 4]).unwrap()),
                            ("round", integer(round as i64).unwrap()),
                            ("history", integers(history.clone()).unwrap()),
                            (
                                "logits",
                                Value::from_vec_f32(logits.clone(), &[1, 12, 8]).unwrap(),
                            ),
                            ("rng", integer(next_seed).unwrap()),
                        ]),
                    )
                    .unwrap();
                    codes = output["codes"].to_vec_i64().unwrap();
                    next_seed = output["rng"].to_vec_i64().unwrap()[0];
                    assert_eq!(output["codes"].shape(), [1, 12]);
                    assert_eq!(codes, expected, "seed={seed}, round={round}, top_k={top_k}");
                    assert_eq!(next_seed, reference_rng.random::<u64>() as i64);
                }
            }
        }
    }

    #[test]
    fn maskgit_invalid_later_row_leaves_bound_inputs_unchanged() {
        let mut params = speech_parameters();
        params
            .iter_mut()
            .find(|(name, _)| *name == "temperature")
            .unwrap()
            .1 = ScalarValue::Float(0.75);
        for scores in [
            [f32::NEG_INFINITY; 4],
            [1., f32::NAN, 2., 3.],
            [1., f32::INFINITY, 2., 3.],
        ] {
            let codes = std::sync::Arc::new(integers(vec![-1; 3]).unwrap());
            let seed = std::sync::Arc::new(integer(42).unwrap());
            let mut source = vec![4., 3., 2., 1.];
            source.extend(scores);
            source.extend([1., 2., 3., 4.]);
            let logits = std::sync::Arc::new(Value::from_slice_f32(&source, &[1, 3, 4]).unwrap());
            let error = run(
                "mask_sample",
                &params,
                BTreeMap::from([
                    (
                        "codes",
                        Value::alias_with_shape(codes.clone(), &[3]).unwrap(),
                    ),
                    ("order", integers(vec![0, 1, 2]).unwrap()),
                    ("schedule", integers(vec![2, 1]).unwrap()),
                    ("round", integer(0).unwrap()),
                    ("history", integers(vec![0, 1, 2]).unwrap()),
                    (
                        "logits",
                        Value::alias_with_shape(logits.clone(), &[1, 3, 4]).unwrap(),
                    ),
                    ("rng", Value::alias_with_shape(seed.clone(), &[]).unwrap()),
                ]),
            )
            .err()
            .expect("second revealed row must reject invalid sampling logits");
            assert!(error.to_string().contains("nonfinite or entirely masked"));
            assert_eq!(codes.to_vec_i64().unwrap(), [-1; 3]);
            assert_eq!(seed.to_vec_i64().unwrap(), [42]);
            assert!(
                logits
                    .to_vec_f32()
                    .unwrap()
                    .iter()
                    .zip(source)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    fn transition(
        action: &str,
        state: Vec<i64>,
        history: Vec<i64>,
        tokens: Vec<i64>,
        codes: Vec<i64>,
    ) -> BTreeMap<&'static str, Value> {
        run(
            action,
            &speech_parameters(),
            BTreeMap::from([
                ("state", integers(state).unwrap()),
                ("history", integers(history).unwrap()),
                ("tokens", integers(tokens).unwrap()),
                ("codes", integers(codes).unwrap()),
                ("ending_tokens", integers(vec![99]).unwrap()),
            ]),
        )
        .unwrap()
    }
    #[test]
    fn interleaving_counts_slots_and_normalizes_partial_audio_eos_without_publishing_it() {
        let begin = transition("begin", vec![0, 0, 0], vec![], vec![11], vec![]);
        let first = transition(
            "text",
            begin["state"].to_vec_i64().unwrap(),
            vec![],
            vec![10],
            vec![],
        );
        assert_eq!(first["tokens"].to_vec_i64().unwrap(), [10]); // Marker inside an interleaved block is ordinary text.
        let second = transition(
            "text",
            first["state"].to_vec_i64().unwrap(),
            vec![],
            vec![7],
            vec![],
        );
        assert_eq!(second["slot"].to_vec_i64().unwrap(), [1]);
        let audio = transition(
            "audio",
            second["state"].to_vec_i64().unwrap(),
            vec![],
            vec![],
            vec![0, 1, 2],
        );
        assert_eq!(audio["history"].to_vec_i64().unwrap(), [0, 1, 2]);
        let eos = transition(
            "audio",
            audio["state"].to_vec_i64().unwrap(),
            vec![0, 1, 2],
            vec![],
            vec![0, 3, 2],
        );
        assert_eq!(eos["feedback_codes"].to_vec_i64().unwrap(), [3, 3, 3]);
        assert_eq!(eos["slot"].to_vec_i64().unwrap(), [0]);
        assert_eq!(eos["speech"].as_raw_bytes().unwrap(), [0]);
        assert_eq!(eos["done"].as_raw_bytes().unwrap(), [0]);
        assert_eq!(eos["history"].to_vec_i64().unwrap(), [0, 1, 2]);
        let done = transition(
            "text",
            eos["state"].to_vec_i64().unwrap(),
            vec![0, 1, 2],
            vec![99],
            vec![],
        );
        assert_eq!(done["done"].as_raw_bytes().unwrap(), [1]);

        let tail = transition("text", vec![2, 1, 0], vec![], vec![12], vec![]);
        assert_eq!(tail["state"].to_vec_i64().unwrap(), [4, 0, 1]);
    }
    #[test]
    fn invalid_audio_ids_and_an_exhausted_text_mask_fail_before_selection() {
        let invalid = run(
            "audio",
            &speech_parameters(),
            BTreeMap::from([
                ("state", integers(vec![1, 0, 0]).unwrap()),
                ("history", integers(vec![]).unwrap()),
                ("codes", integers(vec![0, 4, 0]).unwrap()),
                ("ending_tokens", integers(vec![99]).unwrap()),
            ]),
        )
        .err()
        .expect("invalid code");
        assert!(
            invalid
                .to_string()
                .contains("never pass masked or out-of-range")
        );
        let error = run(
            "text_sample",
            &[],
            BTreeMap::from([
                (
                    "logits",
                    Value::from_vec_f32(vec![1., 2., 3.], &[1, 1, 3]).unwrap(),
                ),
                (
                    "mask",
                    Value::from_raw_bytes(vec![0; 3], &[3], DataType::Bool).unwrap(),
                ),
                ("suppressed_tokens", integers(vec![]).unwrap()),
            ]),
        )
        .err()
        .expect("exhausted mask");
        assert!(error.to_string().contains("entirely masked"));
    }
    #[test]
    fn continuing_audio_and_completed_text_tail_flush_then_consume_textual_turn_end() {
        for state in [vec![1, 0, 0], vec![4, 0, 1]] {
            let eos = transition("audio", state, vec![], vec![], vec![0, 3, 2]);
            assert_eq!(eos["state"].to_vec_i64().unwrap()[0], Phase::Text as i64);
            assert!(eos["tokens"].to_vec_i64().unwrap().is_empty());
            assert_eq!(eos["speech_ended"].as_raw_bytes().unwrap(), [1]);
            assert_eq!(eos["speech"].as_raw_bytes().unwrap(), [0]);
            let ending = transition(
                "text",
                eos["state"].to_vec_i64().unwrap(),
                vec![],
                vec![99],
                vec![],
            );
            assert_eq!(ending["done"].as_raw_bytes().unwrap(), [1]);
            assert_eq!(ending["text_eos"].as_raw_bytes().unwrap(), [1]);
            assert_eq!(ending["slot"].to_vec_i64().unwrap(), [2]);
        }
        let cancelled = transition("cancel", vec![4, 0, 1], vec![], vec![], vec![]);
        assert_eq!(cancelled["state"].to_vec_i64().unwrap(), [5, 0, 0]);
    }
    #[test]
    fn terminal_quantum_distinguishes_eos_at_exact_budget_from_forced_limit() {
        for (phase, op, budget, generated, limited, done) in [
            (5, 7, 1, true, false, true),
            (2, 7, 1, true, true, true),
            (2, 7, 2, true, false, false),
            (5, 8, 0, false, false, true),
        ] {
            let output = run(
                "finish",
                &[],
                BTreeMap::from([
                    ("state", integers(vec![phase, 0, 0]).unwrap()),
                    ("operation", integer(op).unwrap()),
                    ("budget", integer(budget).unwrap()),
                    ("generated", boolean(generated).unwrap()),
                    ("active", boolean(true).unwrap()),
                    ("speech_open", boolean(true).unwrap()),
                ]),
            )
            .unwrap();
            assert_eq!(
                output["output_limit_reached"].to_vec_bool().unwrap(),
                [limited]
            );
            assert_eq!(output["done"].to_vec_bool().unwrap(), [done]);
            assert_eq!(output["flush"].to_vec_bool().unwrap(), [done && op != 8]);
        }
    }
    #[test]
    fn text_sampling_suppresses_source_control_ids_without_overriding_request_mask() {
        let selected = run(
            "text_sample",
            &[],
            BTreeMap::from([
                (
                    "logits",
                    Value::from_vec_f32(
                        vec![f32::INFINITY, 100., 200., 300., 1., 8., 7., 9.],
                        &[1, 2, 4],
                    )
                    .unwrap(),
                ),
                (
                    "mask",
                    Value::from_raw_bytes(vec![1, 0, 1, 1], &[4], DataType::Bool).unwrap(),
                ),
                ("suppressed_tokens", integers(vec![3]).unwrap()),
            ]),
        )
        .unwrap();
        assert_eq!(selected["tokens"].to_vec_i64().unwrap(), [2]);
    }
}
