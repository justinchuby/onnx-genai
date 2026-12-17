use super::{
    AnalysisWindow, AudioPreprocessError, CenterPadding, Complex32, Fft, FftPlanner, LogMelConfig,
    LogMelExtractor, LogMelFeatures,
};
use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

fn invalid(message: impl Into<String>) -> AudioPreprocessError {
    AudioPreprocessError::InvalidConfig(message.into())
}

/// Uncentered log-mel analysis. Only unfinished windows and stride groups survive
/// a call; the caller resamples transport audio to the declared rate first.
pub struct StreamingLogMel {
    extractor: Arc<LogMelExtractor>,
    pending: Vec<f32>,
    alignment: usize,
    limit: usize,
    offset: f32,
    divisor: f32,
    started: bool,
    finished: bool,
}

const MAX_CACHED_MEL_FFT_LEN: usize = 8192;
const MAX_CACHED_MEL_BINS: usize = 512;

struct LogMelSetupCache(Mutex<Option<(LogMelConfig, Arc<LogMelExtractor>)>>);

static LOG_MEL_SETUP: LogMelSetupCache = LogMelSetupCache(Mutex::new(None));

impl LogMelSetupCache {
    fn get_or_build(
        &self,
        config: LogMelConfig,
    ) -> Result<Arc<LogMelExtractor>, AudioPreprocessError> {
        if config.n_fft > MAX_CACHED_MEL_FFT_LEN || config.n_mels > MAX_CACHED_MEL_BINS {
            return Ok(Arc::new(LogMelExtractor::from_config(config)?));
        }
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_cfg, cached)) = guard.as_ref()
            && *cached_cfg == config
        {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(LogMelExtractor::from_config(config)?);
        *guard = Some((config, Arc::clone(&built)));
        Ok(built)
    }
}

/// Portable utterance state; analysis configuration is owned by the workflow.
#[derive(Clone, Debug, Default)]
pub struct StreamingLogMelState {
    pub pending: Vec<f32>,
    pub started: bool,
    pub finished: bool,
}

impl StreamingLogMel {
    pub fn state(&self) -> StreamingLogMelState {
        StreamingLogMelState {
            pending: self.pending.clone(),
            started: self.started,
            finished: self.finished,
        }
    }

    pub fn restore(&mut self, state: StreamingLogMelState) -> Result<(), AudioPreprocessError> {
        let bound =
            self.extractor.analysis.n_fft + self.alignment * self.extractor.analysis.hop_length;
        if state.pending.len() >= bound
            || state.pending.iter().any(|v| !v.is_finite())
            || (state.finished && !state.pending.is_empty())
        {
            return Err(invalid(format!(
                "streaming mel state requires fewer than {bound} finite pending samples and no samples after finalization; restore the matching workflow state or reset the utterance"
            )));
        }
        self.pending = state.pending;
        self.started = state.started;
        self.finished = state.finished;
        Ok(())
    }

    pub fn new(
        config: LogMelConfig,
        frame_alignment: NonZeroUsize,
        max_chunk_samples: NonZeroUsize,
        normalization_offset: f32,
        normalization_divisor: f32,
    ) -> Result<Self, AudioPreprocessError> {
        if config.center_padding != CenterPadding::None
            || config.hop_length > config.n_fft
            || !normalization_offset.is_finite()
            || !normalization_divisor.is_finite()
            || normalization_divisor <= 0.
        {
            return Err(invalid(
                "streaming log-mel requires uncentered complete windows, hop <= FFT, finite offset and positive divisor; correct the declared feature configuration",
            ));
        }
        frame_alignment.get().checked_mul(config.hop_length).and_then(|n| n.checked_add(config.n_fft))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("streaming mel alignment times hop exceeds host capacity; reduce alignment or hop"))?;
        Ok(Self {
            extractor: LOG_MEL_SETUP.get_or_build(config)?,
            pending: Vec::new(),
            alignment: frame_alignment.get(),
            limit: max_chunk_samples.get(),
            offset: normalization_offset,
            divisor: normalization_divisor,
            started: false,
            finished: false,
        })
    }

    /// `finalize` right-pads the final partial window but does not fabricate a
    /// new window when all input samples were already covered.
    pub fn push(
        &mut self,
        pcm: &[f32],
        finalize: bool,
    ) -> Result<LogMelFeatures, AudioPreprocessError> {
        if self.finished {
            return Err(invalid(
                "streaming mel analysis is finalized or failed; reset it before starting another utterance",
            ));
        }
        if pcm.len() > self.limit || pcm.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!(
                "streaming mel chunk has {} samples (limit {}) or nonfinite PCM; split the chunk and supply finite samples at {} Hz",
                pcm.len(),
                self.limit,
                self.extractor.sample_rate
            )));
        }
        self.pending.try_reserve(pcm.len()).map_err(|e| {
            invalid(format!(
                "reserve {} streaming PCM samples: {e}; shorten the chunk or free host memory",
                pcm.len()
            ))
        })?;
        self.pending.extend_from_slice(pcm);
        let analysis = &self.extractor.analysis;
        let fft = analysis.n_fft;
        let hop = analysis.hop_length;
        let frames = if finalize {
            if self.started {
                self.pending.len().saturating_sub(fft - hop).div_ceil(hop)
            } else if self.pending.is_empty() {
                0
            } else {
                1 + self.pending.len().saturating_sub(fft).div_ceil(hop)
            }
        } else {
            let complete = analysis.frames(&self.pending);
            complete / self.alignment * self.alignment
        };
        if frames == 0 {
            self.finished = finalize;
            if finalize {
                self.pending.clear();
            }
            return Ok(LogMelFeatures {
                data: Vec::new(),
                n_mels: self.extractor.n_mels,
                n_frames: 0,
            });
        }
        let samples = (frames-1).checked_mul(hop).and_then(|n|n.checked_add(fft))
            .ok_or_else(|| invalid("streaming mel window exceeds host indexing; reduce the chunk or analysis geometry"))?;
        if samples > self.pending.len() {
            self.pending.try_reserve(samples-self.pending.len()).map_err(|e| invalid(format!(
                "reserve final mel analysis window: {e}; reduce FFT size or free host memory"
            )))?;
            self.pending.resize(samples, 0.);
        }
        let result = self
            .extractor
            .extract_log_resampled(&self.pending[..samples]);
        let mut features = match result {
            Ok(v) => v,
            Err(e) => {
                self.finished = true;
                return Err(e);
            }
        };
        for value in &mut features.data {
            *value = (*value + self.offset) / self.divisor;
        }
        if features.data.iter().any(|v| !v.is_finite()) {
            self.finished = true;
            return Err(invalid(
                "streaming mel normalization produced nonfinite features; reduce offset or increase divisor and reset the utterance",
            ));
        }
        self.started = true;
        self.finished = finalize;
        if finalize {
            self.pending.clear();
        } else {
            self.pending.drain(..frames * hop);
        }
        Ok(features)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.started = false;
        self.finished = false;
    }
}

/// Explicit overlap-add geometry and boundary trimming, independent of any model.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct StreamingIstftConfig {
    pub n_fft: usize,
    pub hop_length: usize,
    pub window: AnalysisWindow,
    pub trim_start: usize,
    pub trim_end: usize,
    pub max_frames_per_call: NonZeroUsize,
}

struct IstftSetup {
    config: StreamingIstftConfig,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
}

// Retain one small immutable plan process-wide, independent of worker count.
// Active streams own their setup; larger geometries remain supported uncached.
const MAX_CACHED_ISTFT_FFT_LEN: usize = 4096;

struct IstftSetupCache(Mutex<Option<Arc<IstftSetup>>>);

static ISTFT_SETUP: IstftSetupCache = IstftSetupCache(Mutex::new(None));

impl IstftSetup {
    fn new(config: StreamingIstftConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            fft: FftPlanner::<f32>::new().plan_fft_inverse(config.n_fft),
            window: (0..config.n_fft)
                .map(|i| config.window.coefficient(i, config.n_fft))
                .collect(),
        })
    }
}

impl IstftSetupCache {
    fn get(&self, config: StreamingIstftConfig) -> Result<Arc<IstftSetup>, AudioPreprocessError> {
        if config.n_fft > MAX_CACHED_ISTFT_FFT_LEN {
            return Ok(IstftSetup::new(config));
        }
        let mut slot = self.0.lock().map_err(|_| invalid(
            "inverse STFT setup cache was poisoned by a failed setup; restart the runtime before retrying synthesis"
        ))?;
        if let Some(setup) = slot.as_ref().filter(|setup| setup.config == config) {
            return Ok(Arc::clone(setup));
        }
        let setup = IstftSetup::new(config);
        *slot = Some(Arc::clone(&setup));
        Ok(setup)
    }
}

/// Polar `[frames, 2*bins]` spectra to normalized mono PCM. The first half of
/// each frame is log magnitude, the second is angle in radians.
/// Streams keep their own overlap state and FFT work buffers, even when they
/// reuse immutable setup across threads.
pub struct StreamingIstft {
    setup: Arc<IstftSetup>,
    overlap: Vec<f32>,
    envelope: Vec<f32>,
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
    ready: VecDeque<(f32, f32)>,
    skip: usize,
    started: bool,
    finished: bool,
}

/// Unnormalized overlap and squared-window envelope must be restored together.
#[derive(Clone, Debug)]
pub struct StreamingIstftState {
    pub overlap: Vec<f32>,
    pub envelope: Vec<f32>,
    pub skip: usize,
    pub started: bool,
    pub finished: bool,
}

impl StreamingIstft {
    pub fn state(&self) -> StreamingIstftState {
        debug_assert!(self.ready.is_empty());
        StreamingIstftState {
            overlap: self.overlap.clone(),
            envelope: self.envelope.clone(),
            skip: self.skip,
            started: self.started,
            finished: self.finished,
        }
    }

    pub fn restore(&mut self, state: StreamingIstftState) -> Result<(), AudioPreprocessError> {
        let config = &self.setup.config;
        if state.overlap.len() != config.n_fft
            || state.envelope.len() != config.n_fft
            || state.overlap.iter().any(|v| !v.is_finite())
            || state.envelope.iter().any(|v| !v.is_finite() || *v < 0.)
            || state.skip > config.trim_start
            || (!state.started && state.skip != config.trim_start)
        {
            return Err(invalid(format!(
                "inverse STFT state requires {} finite overlap/envelope samples, nonnegative envelope and valid initial trim; restore the matching synthesis state or reset the response",
                config.n_fft
            )));
        }
        self.overlap = state.overlap;
        self.envelope = state.envelope;
        self.skip = state.skip;
        self.started = state.started;
        self.finished = state.finished;
        self.ready.clear();
        Ok(())
    }

    pub fn new(config: StreamingIstftConfig) -> Result<Self, AudioPreprocessError> {
        if config.n_fft < 2
            || config.hop_length == 0
            || config.hop_length > config.n_fft
            || config.trim_start > config.n_fft - config.hop_length
            || config.trim_end > config.n_fft - config.hop_length
            || config.n_fft > isize::MAX as usize / std::mem::size_of::<Complex32>()
        {
            return Err(invalid(
                "streaming inverse STFT requires FFT >= 2, 1 <= hop <= FFT and boundary trims <= FFT-hop; correct the declared synthesis geometry",
            ));
        }
        Ok(Self {
            setup: ISTFT_SETUP.get(config)?,
            overlap: vec![0.; config.n_fft],
            envelope: vec![0.; config.n_fft],
            spectrum: Vec::new(),
            scratch: Vec::new(),
            ready: VecDeque::new(),
            skip: config.trim_start,
            started: false,
            finished: false,
        })
    }

    pub fn reset(&mut self) {
        self.overlap.fill(0.);
        self.envelope.fill(0.);
        self.ready.clear();
        self.skip = self.setup.config.trim_start;
        self.started = false;
        self.finished = false;
    }

    fn emit(&mut self, count: usize) {
        for i in 0..count {
            if self.skip > 0 {
                self.skip -= 1;
                continue;
            }
            // End-trimmed samples may have zero envelope. Keep numerator and
            // denominator until the final trim is known rather than normalizing
            // an unobservable sample.
            self.ready.push_back((self.overlap[i], self.envelope[i]));
        }
    }

    fn drain_ready(
        &mut self,
        output: &mut Vec<f32>,
        trim_end: usize,
    ) -> Result<(), AudioPreprocessError> {
        let available = self.ready.len().saturating_sub(trim_end);
        for (audio, envelope) in self.ready.drain(..available) {
            if envelope <= 0. || !envelope.is_finite() || !(audio / envelope).is_finite() {
                self.finished = true;
                return Err(invalid(
                    "inverse STFT has zero/nonfinite synthesis envelope or PCM; use an overlapping window with valid boundary trims, reduce spectral magnitudes and reset synthesis",
                ));
            }
            output.push(audio / envelope);
        }
        Ok(())
    }

    pub fn push(
        &mut self,
        polar: &[f32],
        finalize: bool,
    ) -> Result<Vec<f32>, AudioPreprocessError> {
        if self.finished {
            return Err(invalid(
                "inverse STFT stream is finalized or failed; reset synthesis before another response",
            ));
        }
        let config = self.setup.config;
        let n = config.n_fft;
        let bins = n / 2 + 1;
        let width = 2 * bins;
        if !polar.len().is_multiple_of(width)
            || polar.len() / width > config.max_frames_per_call.get()
        {
            return Err(invalid(format!(
                "inverse STFT received {} values; require complete {width}-value polar frames and at most {} frames per call; split or correct the spectrum",
                polar.len(),
                config.max_frames_per_call
            )));
        }
        for frame in polar.chunks_exact(width) {
            if frame.iter().any(|v| !v.is_finite())
                || frame[..bins].iter().any(|v| !v.exp().is_finite())
            {
                return Err(invalid(
                    "inverse STFT polar spectrum contains nonfinite angles or overflowing log magnitudes; supply finite representable spectra",
                ));
            }
        }
        if !polar.is_empty() && self.spectrum.is_empty() {
            self.spectrum.resize(n, Complex32::default());
            self.scratch.resize(
                self.setup.fft.get_inplace_scratch_len(),
                Complex32::default(),
            );
        }
        let hop = config.hop_length;
        let mut output = Vec::new();
        for frame in polar.chunks_exact(width) {
            // The input bins and their mirrored partners overwrite every slot.
            for i in 0..bins {
                self.spectrum[i] = Complex32::from_polar(frame[i].exp(), frame[bins + i]);
            }
            self.spectrum[0].im = 0.;
            if n.is_multiple_of(2) {
                self.spectrum[n / 2].im = 0.;
            }
            for i in 1..n.div_ceil(2) {
                self.spectrum[n - i] = self.spectrum[i].conj();
            }
            self.setup
                .fft
                .process_with_scratch(&mut self.spectrum, &mut self.scratch);
            for i in 0..n {
                let window = self.setup.window[i];
                self.overlap[i] += self.spectrum[i].re / n as f32 * window;
                self.envelope[i] += window * window;
            }

            self.emit(hop);
            self.overlap.copy_within(hop.., 0);
            self.envelope.copy_within(hop.., 0);
            self.overlap[n - hop..].fill(0.);
            self.envelope[n - hop..].fill(0.);
            self.started = true;
            self.drain_ready(&mut output, 0)?;
        }
        if finalize {
            if self.started {
                self.emit(n - hop);
            }
            self.drain_ready(&mut output, config.trim_end)?;
            self.ready.clear();
            self.finished = true;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{
        AnalysisFrameCount, MelFloorMode, MelLogBase, MelLogarithm, SpectrumProjection,
        WindowFunction, WindowSampling,
    };

    fn hann() -> AnalysisWindow {
        AnalysisWindow {
            function: WindowFunction::Hann,
            sampling: WindowSampling::Periodic,
        }
    }

    fn mel_config() -> LogMelConfig {
        LogMelConfig {
            n_mels: 8,
            sample_rate: 16000,
            n_fft: 400,
            hop_length: 160,
            win_length: 400,
            window: hann(),
            center_padding: CenterPadding::None,
            frame_count: AnalysisFrameCount::CompleteWindows,
            logarithm: MelLogarithm::new(MelLogBase::Base10, MelFloorMode::Clamp, 1e-12).unwrap(),
            projection: SpectrumProjection::Power,
        }
    }

    #[test]
    fn streaming_mel_matches_uncentered_final_padded_analysis_across_arbitrary_pcm_splits() {
        let config = mel_config();
        let extractor = LogMelExtractor::from_config(config).unwrap();
        let samples: Vec<_> = (0..5811).map(|i| (i as f32 * 0.17).sin() * 0.4).collect();
        let mut padded = samples.clone();
        padded.resize(5840, 0.);
        let mut expected = extractor.extract_log(&padded, 16000).unwrap();
        for x in &mut expected.data {
            *x = (*x + 4.) / 4.;
        }
        let mut stream = StreamingLogMel::new(
            config,
            NonZeroUsize::new(8).unwrap(),
            NonZeroUsize::new(4096).unwrap(),
            4.,
            4.,
        )
        .unwrap();
        let mut actual = vec![Vec::new(); config.n_mels];
        let mut start = 0;
        for size in [0, 1, 79, 840, 100, 1500, 3291, 0] {
            let final_call = start == samples.len();
            let result = stream
                .push(&samples[start..start + size], final_call)
                .unwrap();
            if !final_call {
                assert_eq!(result.n_frames % 8, 0);
            }
            for (mel, row) in actual.iter_mut().enumerate() {
                row.extend_from_slice(&result.data[mel * result.n_frames..][..result.n_frames]);
            }
            assert!(stream.pending.len() < 400 + 8 * 160);
            let state = stream.state();
            stream = StreamingLogMel::new(
                config,
                NonZeroUsize::new(8).unwrap(),
                NonZeroUsize::new(4096).unwrap(),
                4.,
                4.,
            )
            .unwrap();
            stream.restore(state).unwrap();
            start += size;
        }
        assert_eq!(actual[0].len(), 35);
        assert_eq!(
            actual.into_iter().flatten().collect::<Vec<_>>(),
            expected.data
        );
        assert!(
            stream
                .push(&[], false)
                .unwrap_err()
                .to_string()
                .contains("reset")
        );
        stream.reset();
        assert_eq!(stream.push(&[], true).unwrap().n_frames, 0);
    }

    #[test]
    fn final_mel_does_not_duplicate_a_fully_covered_last_window() {
        let config = mel_config();
        let mut stream = StreamingLogMel::new(
            config,
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(1024).unwrap(),
            4.,
            4.,
        )
        .unwrap();
        assert_eq!(stream.push(&[0.; 400], false).unwrap().n_frames, 1);
        assert_eq!(stream.push(&[], true).unwrap().n_frames, 0);
        stream.reset();
        let short = stream.push(&[0.; 1], true).unwrap();
        assert_eq!(short.n_frames, 1);
        assert!(short.data.iter().all(|v| *v == -2.));
        stream.reset();
        assert!(stream.push(&[f32::NAN], false).is_err());
        assert!(stream.push(&[0.; 1025], false).is_err());
        assert_eq!(stream.push(&[0.; 400], true).unwrap().n_frames, 1);
    }

    fn polar(frames: usize, n: usize) -> Vec<f32> {
        let bins = n / 2 + 1;
        (0..frames)
            .flat_map(|frame| {
                (0..2 * bins).map(move |i| {
                    let x = (frame * 17 + i) as f32;
                    if i < bins {
                        -1.5 + 0.2 * (x * 0.39).sin()
                    } else {
                        (x * 0.11).sin()
                    }
                })
            })
            .collect()
    }

    fn direct_inverse(polar: &[f32], n: usize, hop: usize, trim: usize) -> Vec<f32> {
        let bins = n / 2 + 1;
        let count = polar.len() / (2 * bins);
        let length = (count - 1) * hop + n;
        let mut audio = vec![0f64; length];
        let mut envelope = vec![0f64; length];
        for (frame, polar) in polar.chunks_exact(2 * bins).enumerate() {
            for t in 0..n {
                let mut sample = 0.;
                for k in 0..n {
                    let index = if k < bins { k } else { n - k };
                    let sign = if k < bins { 1. } else { -1. };
                    let phase = 2. * std::f64::consts::PI * k as f64 * t as f64 / n as f64;
                    let magnitude = (polar[index] as f64).exp();
                    let re = magnitude * (polar[bins + index] as f64).cos();
                    let im = if k == 0 || (n.is_multiple_of(2) && k == n / 2) {
                        0.
                    } else {
                        sign * magnitude * (polar[bins + index] as f64).sin()
                    };
                    sample += re * phase.cos() - im * phase.sin();
                }
                let window = 0.5 - 0.5 * (2. * std::f64::consts::PI * t as f64 / n as f64).cos();
                audio[frame * hop + t] += sample / n as f64 * window;
                envelope[frame * hop + t] += window * window;
            }
        }
        audio[trim..length - trim]
            .iter()
            .zip(&envelope[trim..length - trim])
            .map(|(a, e)| (a / e) as f32)
            .collect()
    }

    fn synthesis_config(n: usize, hop: usize) -> StreamingIstftConfig {
        StreamingIstftConfig {
            n_fft: n,
            hop_length: hop,
            window: hann(),
            trim_start: (n - hop) / 2,
            trim_end: (n - hop) / 2,
            max_frames_per_call: NonZeroUsize::new(64).unwrap(),
        }
    }

    fn synthesizer(n: usize, hop: usize) -> StreamingIstft {
        StreamingIstft::new(synthesis_config(n, hop)).unwrap()
    }

    #[test]
    fn polar_istft_matches_independent_inverse_dft_and_empty_final_flush() {
        for (n, hop) in [(16, 4), (10, 3), (11, 3)] {
            let input = polar(9, n);
            let expected = direct_inverse(&input, n, hop, (n - hop) / 2);
            let mut synth = synthesizer(n, hop);
            assert_eq!(synth.spectrum.capacity(), 0);
            assert_eq!(synth.scratch.capacity(), 0);
            let whole = synth.push(&input, true).unwrap();
            assert_eq!(whole.len(), expected.len());
            assert!(
                whole
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 2e-6)
            );
            synth.reset();
            let mut streamed = Vec::new();
            let mut offset = 0;
            for frames in [1, 2, 6] {
                let values = frames * 2 * (n / 2 + 1);
                streamed.extend(synth.push(&input[offset..offset + values], false).unwrap());
                let state = synth.state();
                synth = synthesizer(n, hop);
                synth.restore(state).unwrap();
                offset += values;
            }
            streamed.extend(synth.push(&[], true).unwrap());
            assert_eq!(streamed.len(), whole.len());
            assert!(
                streamed
                    .iter()
                    .zip(&whole)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(
                synth
                    .push(&[], true)
                    .unwrap_err()
                    .to_string()
                    .contains("reset")
            );
            synth.reset();
            assert!(synth.push(&[], true).unwrap().is_empty());
            synth.reset();
            assert_eq!(whole, synth.push(&input, true).unwrap());
        }
    }

    #[test]
    fn istft_shared_setup_keeps_interleaved_stream_state_independent() {
        let n = 16;
        let input_a = polar(5, n);
        let mut input_b = polar(3, n);
        input_b[0] += 1.;
        let width = n + 2;
        let mut a = synthesizer(n, 4);
        let mut pcm_a = a.push(&input_a[..width], false).unwrap();

        let mut b = synthesizer(n, 4);
        let mut pcm_b = b.push(&input_b[..2 * width], false).unwrap();

        let state_a = a.state();
        a.reset();
        assert!(a.push(&[], true).unwrap().is_empty());
        a.restore(state_a).unwrap();
        pcm_a.extend(a.push(&input_a[width..], true).unwrap());
        pcm_b.extend(b.push(&input_b[2 * width..], true).unwrap());

        assert_eq!(pcm_a.len(), 20);
        assert_eq!(pcm_b.len(), 12);
        assert_eq!(pcm_a, synthesizer(n, 4).push(&input_a, true).unwrap());
        assert_eq!(pcm_b, synthesizer(n, 4).push(&input_b, true).unwrap());
    }

    #[test]
    fn istft_setup_cache_requires_the_complete_contract_and_retains_one_small_plan() {
        let cache = IstftSetupCache(Mutex::new(None));
        let base = synthesis_config(16, 4);
        let variants = [
            StreamingIstftConfig { n_fft: 18, ..base },
            StreamingIstftConfig {
                hop_length: 5,
                ..base
            },
            StreamingIstftConfig {
                trim_start: 5,
                ..base
            },
            StreamingIstftConfig {
                trim_end: 5,
                ..base
            },
            StreamingIstftConfig {
                max_frames_per_call: NonZeroUsize::new(1).unwrap(),
                ..base
            },
            StreamingIstftConfig {
                window: AnalysisWindow {
                    function: WindowFunction::Hamming,
                    ..base.window
                },
                ..base
            },
            StreamingIstftConfig {
                window: AnalysisWindow {
                    sampling: WindowSampling::Symmetric,
                    ..base.window
                },
                ..base
            },
        ];
        for variant in variants {
            let original = cache.get(base).unwrap();
            let changed = cache.get(variant).unwrap();
            assert!(!Arc::ptr_eq(&original, &changed));
            let matching = cache.get(variant).unwrap();
            assert!(Arc::ptr_eq(&changed, &matching));
            let returned = cache.get(base).unwrap();
            assert!(!Arc::ptr_eq(&original, &returned));
        }

        let small = cache.get(base).unwrap();
        let large_config = StreamingIstftConfig {
            n_fft: 2 * MAX_CACHED_ISTFT_FFT_LEN,
            ..base
        };
        let large = cache.get(large_config).unwrap();
        let other_large = cache.get(large_config).unwrap();
        assert!(!Arc::ptr_eq(&large, &other_large));
        let matching_small = cache.get(base).unwrap();
        assert!(Arc::ptr_eq(&small, &matching_small));
    }

    #[test]
    fn istft_setup_cache_shares_one_retained_plan_across_threads() {
        let cache = IstftSetupCache(Mutex::new(None));
        let config = synthesis_config(16, 4);
        let original = cache.get(config).unwrap();
        std::thread::scope(|scope| {
            let workers = (0..4)
                .map(|_| scope.spawn(|| cache.get(config).unwrap()))
                .collect::<Vec<_>>();
            for worker in workers {
                assert!(Arc::ptr_eq(&original, &worker.join().unwrap()));
            }
        });
        let old = Arc::downgrade(&original);
        drop(original);
        cache.get(synthesis_config(18, 4)).unwrap();
        assert!(
            old.upgrade().is_none(),
            "replacement must release the sole retained cache entry"
        );
    }

    #[test]
    fn codec_geometry_yields_exact_frame_samples_and_rejects_invalid_spectra() {
        let mut synth = synthesizer(1280, 320);
        let output = synth.push(&polar(12, 1280), true).unwrap();
        assert_eq!(output.len(), 2 * 1920);
        synth.reset();
        assert!(synth.push(&[0.; 3], false).is_err());
        let mut invalid = polar(6, 1280);
        invalid[0] = 1000.;
        assert!(
            synth
                .push(&invalid, false)
                .unwrap_err()
                .to_string()
                .contains("overflowing")
        );
        assert_eq!(synth.push(&polar(6, 1280), true).unwrap().len(), 1920);
    }

    #[test]
    fn invalid_snapshots_are_rejected_without_changing_live_state() {
        let mut synth = synthesizer(16, 4);
        synth.push(&polar(2, 16), false).unwrap();
        let state = synth.state();
        let mut invalid = state.clone();
        invalid.envelope[0] = -1.;
        assert!(
            synth
                .restore(invalid)
                .unwrap_err()
                .to_string()
                .contains("restore")
        );
        let expected = synth.push(&polar(1, 16), true).unwrap();
        let mut restored = synthesizer(16, 4);
        restored.restore(state).unwrap();
        assert_eq!(expected, restored.push(&polar(1, 16), true).unwrap());

        let mut mel = StreamingLogMel::new(
            mel_config(),
            NonZeroUsize::new(8).unwrap(),
            NonZeroUsize::new(1024).unwrap(),
            4.,
            4.,
        )
        .unwrap();
        let invalid = StreamingLogMelState {
            pending: vec![f32::NAN],
            started: false,
            finished: false,
        };
        assert!(
            mel.restore(invalid)
                .unwrap_err()
                .to_string()
                .contains("reset")
        );
        assert_eq!(mel.push(&[0.; 400], true).unwrap().n_frames, 1);
    }
}
