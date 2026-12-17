//! Pure-Rust Native CPU opset-29 runner and `.wav` renderer for real
//! `ACE-Music/ACE-Music-V1-Flash` models converted via `onnxruntime/mobius`.
//!
//! Subcommands:
//!   verify-decoder <model_dir> <latent_f32.bin> <frames> <out_pcm_f32.bin>
//!   verify-prompt  <model_dir> <ids_csv> <out_f32.bin>
//!   verify-dit     <model_dir> <spec.json> <out_vel_f32.bin>
//!   verify-lm      <model_dir> <ids_csv> <out_logits_f32.bin>
//!   render         <model_dir> <job.json> <out.wav>

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use onnx_runtime_ir::DataType;
use onnx_runtime_session::{InferenceSession, Tensor};

const CONV_DIM: usize = 6144;
const CONV_K_MINUS_1: usize = 3;
const SSM_HEADS: usize = 16;
const SSM_DIM: usize = 128;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const LINEAR_LAYERS: [usize; 6] = [0, 1, 2, 4, 5, 6];
const FULL_LAYERS: [usize; 2] = [3, 7];

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).expect("read f32 bin");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn write_f32_bin(path: &Path, data: &[f32]) {
    let mut w = BufWriter::new(File::create(path).expect("create f32 bin"));
    for &v in data {
        w.write_all(&v.to_le_bytes()).expect("write f32");
    }
    w.flush().expect("flush f32");
}

fn write_wav_stereo_48k_pcm16(path: &Path, pcm_lr: &[f32], num_samples: usize) {
    assert_eq!(pcm_lr.len(), 2 * num_samples);
    let sample_rate: u32 = 48_000;
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8);
    let block_align: u16 = channels * (bits_per_sample / 8);
    let data_bytes: u32 = (num_samples * usize::from(block_align))
        .try_into()
        .expect("wav size fits u32");
    let riff_size: u32 = 36 + data_bytes;

    let mut w = BufWriter::new(File::create(path).expect("create wav"));
    w.write_all(b"RIFF").unwrap();
    w.write_all(&riff_size.to_le_bytes()).unwrap();
    w.write_all(b"WAVE").unwrap();
    w.write_all(b"fmt ").unwrap();
    w.write_all(&16u32.to_le_bytes()).unwrap();
    w.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
    w.write_all(&channels.to_le_bytes()).unwrap();
    w.write_all(&sample_rate.to_le_bytes()).unwrap();
    w.write_all(&byte_rate.to_le_bytes()).unwrap();
    w.write_all(&block_align.to_le_bytes()).unwrap();
    w.write_all(&bits_per_sample.to_le_bytes()).unwrap();
    w.write_all(b"data").unwrap();
    w.write_all(&data_bytes.to_le_bytes()).unwrap();

    for i in 0..num_samples {
        let l = (pcm_lr[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (pcm_lr[num_samples + i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        w.write_all(&l.to_le_bytes()).unwrap();
        w.write_all(&r.to_le_bytes()).unwrap();
    }
    w.flush().unwrap();
}

struct StageState {
    conv: [Tensor; 6],
    ssm: [Tensor; 6],
    pk: [Tensor; 2],
    pv: [Tensor; 2],
}

impl StageState {
    fn new_empty() -> Self {
        Self {
            conv: std::array::from_fn(|_| {
                Tensor::zeros(DataType::Float32, vec![1, CONV_DIM, CONV_K_MINUS_1]).unwrap()
            }),
            ssm: std::array::from_fn(|_| {
                Tensor::zeros(DataType::Float32, vec![1, SSM_HEADS, SSM_DIM, SSM_DIM]).unwrap()
            }),
            pk: std::array::from_fn(|_| {
                Tensor::zeros(DataType::Float32, vec![1, KV_HEADS, 0, HEAD_DIM]).unwrap()
            }),
            pv: std::array::from_fn(|_| {
                Tensor::zeros(DataType::Float32, vec![1, KV_HEADS, 0, HEAD_DIM]).unwrap()
            }),
        }
    }

    fn update_from_outputs(
        &mut self,
        mut outputs: Vec<Tensor>,
        skip_primary: usize,
    ) -> Vec<Tensor> {
        let state_outs = outputs.split_off(skip_primary);
        assert_eq!(
            state_outs.len(),
            16,
            "expected 16 state outputs (6x2 GDN + 2x2 KV)"
        );
        let mut iter = state_outs.into_iter();
        let mut lin_idx = 0usize;
        let mut full_idx = 0usize;
        for local_i in 0..8 {
            if LINEAR_LAYERS.contains(&local_i) {
                self.conv[lin_idx] = iter.next().unwrap();
                self.ssm[lin_idx] = iter.next().unwrap();
                lin_idx += 1;
            } else {
                self.pk[full_idx] = iter.next().unwrap();
                self.pv[full_idx] = iter.next().unwrap();
                full_idx += 1;
            }
        }
        outputs
    }
}

fn state_input_names() -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
    let conv = LINEAR_LAYERS
        .iter()
        .map(|i| format!("conv_in.{i}"))
        .collect();
    let ssm = LINEAR_LAYERS
        .iter()
        .map(|i| format!("ssm_in.{i}"))
        .collect();
    let pk = FULL_LAYERS
        .iter()
        .map(|i| format!("past_key.{i}"))
        .collect();
    let pv = FULL_LAYERS
        .iter()
        .map(|i| format!("past_value.{i}"))
        .collect();
    (conv, ssm, pk, pv)
}

fn build_feeds<'a>(
    mut feeds: Vec<(&'a str, &'a Tensor)>,
    st: &'a StageState,
    conv_n: &'a [String],
    ssm_n: &'a [String],
    pk_n: &'a [String],
    pv_n: &'a [String],
) -> Vec<(&'a str, &'a Tensor)> {
    for i in 0..6 {
        feeds.push((conv_n[i].as_str(), &st.conv[i]));
        feeds.push((ssm_n[i].as_str(), &st.ssm[i]));
    }
    for i in 0..2 {
        feeds.push((pk_n[i].as_str(), &st.pk[i]));
        feeds.push((pv_n[i].as_str(), &st.pv[i]));
    }
    feeds
}

#[allow(clippy::too_many_arguments)]
fn run_lm_step(
    prelude: &mut InferenceSession,
    recurrent: &mut InferenceSession,
    coda: &mut InferenceSession,
    st_pre: &mut StageState,
    st_p0: &mut StageState,
    st_p1: &mut StageState,
    st_coda: &mut StageState,
    input_ids: &Tensor,
) -> Vec<f32> {
    let (conv_n, ssm_n, pk_n, pv_n) = state_input_names();

    // 1. Prelude (layers 0..8) -> prelude_write, init_state
    let pre_outs = {
        let feeds = build_feeds(
            vec![("input_ids", input_ids)],
            st_pre,
            &conv_n,
            &ssm_n,
            &pk_n,
            &pv_n,
        );
        prelude.run(&feeds).expect("lm_prelude run")
    };
    let mut pre_prim = st_pre.update_from_outputs(pre_outs, 2);
    let init_state = pre_prim.pop().unwrap();
    let prelude_write = pre_prim.pop().unwrap();

    // 2. Recurrent pass 0 (orthoinj + shared layers 8..16, state group p0)
    let p0_outs = {
        let feeds = build_feeds(
            vec![("state_in", &init_state), ("prelude_write", &prelude_write)],
            st_p0,
            &conv_n,
            &ssm_n,
            &pk_n,
            &pv_n,
        );
        recurrent.run(&feeds).expect("lm_recurrent pass 0")
    };
    let recur0_h = st_p0.update_from_outputs(p0_outs, 1).pop().unwrap();

    // 3. Recurrent pass 1 (orthoinj + SAME shared layers 8..16, independent state group p1)
    let p1_outs = {
        let feeds = build_feeds(
            vec![("state_in", &recur0_h), ("prelude_write", &prelude_write)],
            st_p1,
            &conv_n,
            &ssm_n,
            &pk_n,
            &pv_n,
        );
        recurrent.run(&feeds).expect("lm_recurrent pass 1")
    };
    let recur1_h = st_p1.update_from_outputs(p1_outs, 1).pop().unwrap();

    // 4. Coda (layers 16..24 + OffsetRMSNorm + tied lm_head)
    let coda_outs = {
        let feeds = build_feeds(
            vec![("hidden", &recur1_h)],
            st_coda,
            &conv_n,
            &ssm_n,
            &pk_n,
            &pv_n,
        );
        coda.run(&feeds).expect("lm_coda run")
    };
    let logits = st_coda.update_from_outputs(coda_outs, 1).pop().unwrap();
    logits.to_vec_f32()
}

struct XorShift64(u64);
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_music_token(
    logits: &[f32],
    history: &[i64],
    first_music: usize,
    last_music: usize,
    eos_ids: &[usize],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    window: usize,
    allow_eos: bool,
    rng: &mut XorShift64,
) -> i64 {
    // Gather allowed candidate (id, adjusted_logit).
    let start_hist = history.len().saturating_sub(window);
    let recent = &history[start_hist..];

    let mut cands: Vec<(usize, f32)> =
        Vec::with_capacity(last_music - first_music + 1 + eos_ids.len());
    for (id, &val) in logits
        .iter()
        .enumerate()
        .take(last_music + 1)
        .skip(first_music)
    {
        cands.push((id, val));
    }
    if allow_eos {
        for &eid in eos_ids {
            if eid < logits.len() {
                cands.push((eid, logits[eid]));
            }
        }
    }

    // Apply upstream window repetition penalty (once per occurrence in last `window`).
    if penalty > 1.0 && !recent.is_empty() {
        let mut counts = std::collections::HashMap::<usize, u32>::new();
        for &tok in recent {
            *counts.entry(tok as usize).or_insert(0) += 1;
        }
        for (id, logit) in &mut cands {
            if let Some(&cnt) = counts.get(id) {
                for _ in 0..cnt {
                    if *logit > 0.0 {
                        *logit /= penalty;
                    } else {
                        *logit *= penalty;
                    }
                }
            }
        }
    }

    // Sort descending by logit, breaking ties by id.
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if top_k > 0 && cands.len() > top_k {
        cands.truncate(top_k);
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let max_l = cands[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f32;
    for &(id, l) in &cands {
        let p = ((l - max_l) * inv_t).exp();
        sum += p;
        probs.push((id, p));
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // Top-p nucleus truncation (always keep at least 1 token).
    let mut cum = 0.0f32;
    let mut keep = probs.len();
    for (i, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            keep = i + 1;
            break;
        }
    }
    probs.truncate(keep);
    let norm: f32 = probs.iter().map(|&(_, p)| p).sum();
    let u = rng.next_f32() * norm;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= u {
            return id as i64;
        }
    }
    probs.last().unwrap().0 as i64
}

fn euler_times(steps: usize, shift: f32) -> Vec<f32> {
    (0..=steps)
        .map(|i| {
            let u = 1.0 - (i as f32) / (steps as f32);
            shift * u / (1.0 + (shift - 1.0) * u)
        })
        .collect()
}

fn adams_bashforth_weights(nodes: &[f32], start: f32, end: f32) -> Vec<f32> {
    let middle = (start + end) * 0.5;
    let half = (start - end) * 0.5;
    let s = 3.0f32.sqrt();
    let pts = [middle - half / s, middle + half / s];
    (0..nodes.len())
        .map(|index| {
            let mut total = 0.0f32;
            for &x in &pts {
                let mut val = 1.0f32;
                for (other, &node) in nodes.iter().enumerate() {
                    if other != index {
                        val *= (x - node) / (nodes[index] - node);
                    }
                }
                total += val;
            }
            total * 0.5
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    match cmd {
        "verify-decoder" => {
            let model_dir = PathBuf::from(&args[2]);
            let latent_bin = PathBuf::from(&args[3]);
            let frames: usize = args[4].parse().unwrap();
            let out_bin = PathBuf::from(&args[5]);
            let latent_data = read_f32_bin(&latent_bin);
            let latent = Tensor::from_f32(&[1, frames, 128], &latent_data).unwrap();
            let t0 = Instant::now();
            let mut sess = InferenceSession::load(model_dir.join("audio_decoder.onnx")).unwrap();
            let t_load = t0.elapsed();
            let t1 = Instant::now();
            let outs = sess.run(&[("latent", &latent)]).unwrap();
            let t_run = t1.elapsed();
            let pcm = outs[0].to_vec_f32();
            eprintln!(
                "verify-decoder: load={:.2}s run={:.2}s out_len={}",
                t_load.as_secs_f64(),
                t_run.as_secs_f64(),
                pcm.len()
            );
            write_f32_bin(&out_bin, &pcm);
        }
        "verify-prompt" => {
            let model_dir = PathBuf::from(&args[2]);
            let ids: Vec<i64> = args[3].split(',').map(|s| s.parse().unwrap()).collect();
            let out_bin = PathBuf::from(&args[4]);
            let inp = Tensor::from_i64(&[1, ids.len()], &ids).unwrap();
            let mut sess = InferenceSession::load(model_dir.join("prompt_encoder.onnx")).unwrap();
            let t1 = Instant::now();
            let outs = sess.run(&[("input_ids", &inp)]).unwrap();
            let data = outs[0].to_vec_f32();
            eprintln!(
                "verify-prompt: run={:.2}s out_len={}",
                t1.elapsed().as_secs_f64(),
                data.len()
            );
            write_f32_bin(&out_bin, &data);
        }
        "verify-dit" => {
            let model_dir = PathBuf::from(&args[2]);
            let spec: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&args[3]).unwrap()).unwrap();
            let out_bin = PathBuf::from(&args[4]);
            let p_ids: Vec<i64> = spec["prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let l_ids: Vec<i64> = spec["lyric_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let m_toks: Vec<i64> = spec["music_tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let val_data = read_f32_bin(Path::new(spec["value_bin"].as_str().unwrap()));
            let time_val = spec["time"].as_f64().unwrap() as f32;
            let frames = m_toks.len();

            let mut p_enc = InferenceSession::load(model_dir.join("prompt_encoder.onnx")).unwrap();
            let p_h = p_enc
                .run(&[(
                    "input_ids",
                    &Tensor::from_i64(&[1, p_ids.len()], &p_ids).unwrap(),
                )])
                .unwrap()
                .pop()
                .unwrap();
            drop(p_enc);

            let mut l_enc = InferenceSession::load(model_dir.join("lyrics_encoder.onnx")).unwrap();
            let l_h = l_enc
                .run(&[(
                    "input_ids",
                    &Tensor::from_i64(&[1, l_ids.len()], &l_ids).unwrap(),
                )])
                .unwrap()
                .pop()
                .unwrap();
            drop(l_enc);

            let mut prep = InferenceSession::load(model_dir.join("dit_prepare.onnx")).unwrap();
            let m_t = Tensor::from_i64(&[frames], &m_toks).unwrap();
            let mut prep_outs = prep
                .run(&[
                    ("prompt_h", &p_h),
                    ("lyric_h", &l_h),
                    ("music_tokens", &m_t),
                ])
                .unwrap();
            let music_h = prep_outs.pop().unwrap();
            let static_tail = prep_outs.pop().unwrap();
            let prefix_h = prep_outs.pop().unwrap();
            drop(prep);

            let mut dit = InferenceSession::load(model_dir.join("dit_step.onnx")).unwrap();
            let val_t = Tensor::from_f32(&[frames, 128], &val_data).unwrap();
            let time_t = Tensor::from_f32(&[1], &[time_val]).unwrap();
            let t1 = Instant::now();
            let vel = dit
                .run(&[
                    ("value", &val_t),
                    ("time", &time_t),
                    ("prefix_h", &prefix_h),
                    ("static_tail", &static_tail),
                    ("music_h", &music_h),
                ])
                .unwrap()
                .pop()
                .unwrap()
                .to_vec_f32();
            eprintln!(
                "verify-dit: step_run={:.2}s out_len={}",
                t1.elapsed().as_secs_f64(),
                vel.len()
            );
            write_f32_bin(&out_bin, &vel);
        }
        "verify-lm" => {
            let model_dir = PathBuf::from(&args[2]);
            let ids: Vec<i64> = args[3].split(',').map(|s| s.parse().unwrap()).collect();
            let out_bin = PathBuf::from(&args[4]);
            let mut prelude = InferenceSession::load(model_dir.join("lm_prelude.onnx")).unwrap();
            let mut recurrent =
                InferenceSession::load(model_dir.join("lm_recurrent_block.onnx")).unwrap();
            let mut coda = InferenceSession::load(model_dir.join("lm_coda.onnx")).unwrap();
            let mut st_pre = StageState::new_empty();
            let mut st_p0 = StageState::new_empty();
            let mut st_p1 = StageState::new_empty();
            let mut st_coda = StageState::new_empty();

            // Run prefill on ids[..n-1] and then 1 decode step on ids[n-1] to verify BOTH prefill & KV/SSM/conv decode!
            let t0 = Instant::now();
            let pre_ids = Tensor::from_i64(&[1, ids.len() - 1], &ids[..ids.len() - 1]).unwrap();
            let _ = run_lm_step(
                &mut prelude,
                &mut recurrent,
                &mut coda,
                &mut st_pre,
                &mut st_p0,
                &mut st_p1,
                &mut st_coda,
                &pre_ids,
            );
            let t_prefill = t0.elapsed();
            let t1 = Instant::now();
            let dec_id = Tensor::from_i64(&[1, 1], &[ids[ids.len() - 1]]).unwrap();
            let logits = run_lm_step(
                &mut prelude,
                &mut recurrent,
                &mut coda,
                &mut st_pre,
                &mut st_p0,
                &mut st_p1,
                &mut st_coda,
                &dec_id,
            );
            let t_dec = t1.elapsed();
            eprintln!(
                "verify-lm: prefill({})={:.2}s decode(1)={:.2}s logits={}",
                ids.len() - 1,
                t_prefill.as_secs_f64(),
                t_dec.as_secs_f64(),
                logits.len()
            );
            write_f32_bin(&out_bin, &logits);
        }
        "render" => {
            let model_dir = PathBuf::from(&args[2]);
            let job: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&args[3]).unwrap()).unwrap();
            let out_wav = PathBuf::from(&args[4]);

            // Validate inference_metadata.yaml if present
            let meta_path = model_dir.join("inference_metadata.yaml");
            if meta_path.exists() {
                eprintln!("Found inference_metadata.yaml at {}", meta_path.display());
            }

            let lm_prompt_ids: Vec<i64> = job["lm_prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let dit_prompt_ids: Vec<i64> = job["dit_prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let dit_lyric_ids: Vec<i64> = job["dit_lyric_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let num_frames: usize = job["num_frames"].as_u64().unwrap() as usize;
            let first_music: usize = job["first_music_id"].as_u64().unwrap() as usize;
            let last_music: usize = job["last_music_id"].as_u64().unwrap() as usize;
            let eos_ids: Vec<usize> = job["eos_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let dit_steps: usize = job["dit_steps"].as_u64().unwrap_or(16) as usize;
            let dit_sampler = job["dit_sampler"].as_str().unwrap_or("ab3");
            let seed: u64 = job["seed"].as_u64().unwrap_or(42);
            let min_frames: usize =
                job["min_frames"].as_u64().unwrap_or(num_frames as u64) as usize;
            let codes_cache = job["codes_cache"].as_str().map(PathBuf::from);
            let latents_cache = job["latents_cache"].as_str().map(PathBuf::from);
            let noise = read_f32_bin(Path::new(job["noise_bin"].as_str().unwrap()));
            assert!(
                noise.len() >= num_frames * 128,
                "noise_bin must contain at least {num_frames}x128 floats"
            );

            let total_start = Instant::now();

            // ---- Stage 1: Real Looped Qwen3.5-2B LM (opset 29) ----
            let (music_codes, lm_secs) = if let Some(cache) =
                codes_cache.as_ref().filter(|p| p.exists())
            {
                let cached: Vec<i64> =
                    serde_json::from_str(&fs::read_to_string(cache).unwrap()).unwrap();
                eprintln!(
                    "[Stage 1/4] Loaded {} cached music codes ({:.2}s audio) from {}",
                    cached.len(),
                    cached.len() as f64 / 25.0,
                    cache.display()
                );
                (cached, 0.0f64)
            } else {
                eprintln!("[Stage 1/4] Loading Looped Qwen3.5-2B LM (opset 29)...");
                let t_s1 = Instant::now();
                let mut prelude =
                    InferenceSession::load(model_dir.join("lm_prelude.onnx")).unwrap();
                let mut recurrent =
                    InferenceSession::load(model_dir.join("lm_recurrent_block.onnx")).unwrap();
                let mut coda = InferenceSession::load(model_dir.join("lm_coda.onnx")).unwrap();
                let mut st_pre = StageState::new_empty();
                let mut st_p0 = StageState::new_empty();
                let mut st_p1 = StageState::new_empty();
                let mut st_coda = StageState::new_empty();
                eprintln!(
                    "  LM loaded in {:.2}s; prefilling {} tokens...",
                    t_s1.elapsed().as_secs_f64(),
                    lm_prompt_ids.len()
                );

                let t_pre = Instant::now();
                let pre_t = Tensor::from_i64(&[1, lm_prompt_ids.len()], &lm_prompt_ids).unwrap();
                let mut logits = run_lm_step(
                    &mut prelude,
                    &mut recurrent,
                    &mut coda,
                    &mut st_pre,
                    &mut st_p0,
                    &mut st_p1,
                    &mut st_coda,
                    &pre_t,
                );
                eprintln!(
                    "  LM prefill done in {:.2}s; generating {min_frames}..{num_frames} music tokens (25 Hz = {:.2}..{:.2}s audio)...",
                    t_pre.elapsed().as_secs_f64(),
                    min_frames as f64 / 25.0,
                    num_frames as f64 / 25.0
                );

                let mut rng = XorShift64::new(seed);
                let mut raw_ids: Vec<i64> = Vec::with_capacity(num_frames);
                let mut codes: Vec<i64> = Vec::with_capacity(num_frames);
                let t_dec = Instant::now();
                for step in 0..num_frames {
                    let allow_eos = step >= min_frames;
                    let tok = sample_music_token(
                        &logits,
                        &raw_ids,
                        first_music,
                        last_music,
                        &eos_ids,
                        1.0,
                        100,
                        0.95,
                        1.2,
                        50,
                        allow_eos,
                        &mut rng,
                    );
                    if allow_eos && eos_ids.contains(&(tok as usize)) {
                        eprintln!(
                            "  LM emitted natural EOS at step {} ({:.2}s audio)",
                            step,
                            step as f64 / 25.0
                        );
                        break;
                    }
                    raw_ids.push(tok);
                    codes.push(tok - first_music as i64);
                    if (step + 1) % 50 == 0 || step + 1 == num_frames {
                        let dt = t_dec.elapsed().as_secs_f64();
                        eprintln!(
                            "  LM token {}/{} ({:.2} tok/s, {:.1}s audio) latest_code={}",
                            step + 1,
                            num_frames,
                            (step + 1) as f64 / dt,
                            (step + 1) as f64 / 25.0,
                            codes.last().unwrap()
                        );
                    }
                    if step + 1 < num_frames {
                        let step_t = Tensor::from_i64(&[1, 1], &[tok]).unwrap();
                        logits = run_lm_step(
                            &mut prelude,
                            &mut recurrent,
                            &mut coda,
                            &mut st_pre,
                            &mut st_p0,
                            &mut st_p1,
                            &mut st_coda,
                            &step_t,
                        );
                    }
                }
                let elapsed = t_dec.elapsed().as_secs_f64();
                if let Some(cache) = codes_cache.as_ref() {
                    fs::write(cache, serde_json::to_string(&codes).unwrap()).unwrap();
                    eprintln!("  Saved {} music codes to {}", codes.len(), cache.display());
                }
                (codes, elapsed)
            };

            let total_frames = music_codes.len();

            // ---- Stage 2 & Stage 3: Text Encoders + Overlapping Streaming DiT (opset 29) ----
            let (full_latents, text_secs, dit_secs) = if let Some(cache) =
                latents_cache.as_ref().filter(|p| p.exists())
            {
                let cached = read_f32_bin(cache);
                assert_eq!(cached.len(), total_frames * 128);
                eprintln!(
                    "[Stage 2-3/4] Loaded cached latents ({total_frames}x128) from {}",
                    cache.display()
                );
                (cached, 0.0f64, 0.0f64)
            } else {
                eprintln!(
                    "[Stage 2/4] Encoding caption ({} tok) & lyrics ({} tok)...",
                    dit_prompt_ids.len(),
                    dit_lyric_ids.len()
                );
                let t_s2 = Instant::now();
                let mut p_enc =
                    InferenceSession::load(model_dir.join("prompt_encoder.onnx")).unwrap();
                let p_h = p_enc
                    .run(&[(
                        "input_ids",
                        &Tensor::from_i64(&[1, dit_prompt_ids.len()], &dit_prompt_ids).unwrap(),
                    )])
                    .unwrap()
                    .pop()
                    .unwrap();
                drop(p_enc);
                let mut l_enc =
                    InferenceSession::load(model_dir.join("lyrics_encoder.onnx")).unwrap();
                let l_h = l_enc
                    .run(&[(
                        "input_ids",
                        &Tensor::from_i64(&[1, dit_lyric_ids.len()], &dit_lyric_ids).unwrap(),
                    )])
                    .unwrap()
                    .pop()
                    .unwrap();
                drop(l_enc);
                let t_text = t_s2.elapsed().as_secs_f64();
                eprintln!("  Text towers encoded in {t_text:.2}s");

                // Upstream ACE-Music-V1-Flash overlapping streaming windows:
                // CONTEXT = 256, HOP = 512, WINDOW_FRAMES = 768, redo = 16 -> locked = overlap - redo.
                const CONTEXT: usize = 256;
                const HOP: usize = 512;
                const WINDOW_FRAMES: usize = CONTEXT + HOP; // 768
                const REDO: usize = 16;

                let mut windows: Vec<(usize, usize, usize, usize)> = Vec::new(); // (start, end, overlap, locked)
                let mut written = 0usize;
                while written < total_frames {
                    let overlap = written.min(CONTEXT);
                    let w_start = written - overlap;
                    let w_end = (w_start + WINDOW_FRAMES).min(total_frames);
                    let redo = overlap.min(REDO);
                    let locked = overlap - redo;
                    windows.push((w_start, w_end, overlap, locked));
                    written = w_end;
                }

                eprintln!(
                    "[Stage 3/4] Running Flow-Matching DiT ({dit_steps} NFE, sampler={dit_sampler}, {total_frames} frames across {} overlapping windows)...",
                    windows.len()
                );
                let t_s3 = Instant::now();
                let mut prep = InferenceSession::load(model_dir.join("dit_prepare.onnx")).unwrap();
                let mut dit = InferenceSession::load(model_dir.join("dit_step.onnx")).unwrap();
                let mut song_latents = vec![0.0f32; total_frames * 128];

                for (win_i, &(w_start, w_end, overlap, locked)) in windows.iter().enumerate() {
                    let w_len = w_end - w_start;
                    let t_win = Instant::now();
                    eprintln!(
                        "  Window {}/{}: frames [{w_start}..{w_end}) (len={w_len}, overlap={overlap}, locked={locked})",
                        win_i + 1,
                        windows.len()
                    );
                    let m_t = Tensor::from_i64(&[w_len], &music_codes[w_start..w_end]).unwrap();
                    let mut prep_outs = prep
                        .run(&[
                            ("prompt_h", &p_h),
                            ("lyric_h", &l_h),
                            ("music_tokens", &m_t),
                        ])
                        .unwrap();
                    let music_h = prep_outs.pop().unwrap();
                    let static_tail = prep_outs.pop().unwrap();
                    let prefix_h = prep_outs.pop().unwrap();

                    let win_noise = &noise[w_start * 128..w_end * 128];
                    let reference: Vec<f32> = if locked > 0 {
                        song_latents[w_start * 128..(w_start + locked) * 128].to_vec()
                    } else {
                        Vec::new()
                    };

                    let mut predict = |x0: &[f32], eps: &[f32], raw_t: f32| -> Vec<f32> {
                        let mut state: Vec<f32> = x0
                            .iter()
                            .zip(eps)
                            .map(|(&a, &b)| (1.0 - raw_t) * a + raw_t * b)
                            .collect();
                        if locked > 0 {
                            let locked_elems = locked * 128;
                            for i in 0..locked_elems {
                                state[i] = (1.0 - raw_t) * reference[i] + raw_t * win_noise[i];
                            }
                        }
                        let val_t = Tensor::from_f32(&[w_len, 128], &state).unwrap();
                        let time_t = Tensor::from_f32(&[1], &[raw_t]).unwrap();
                        dit.run(&[
                            ("value", &val_t),
                            ("time", &time_t),
                            ("prefix_h", &prefix_h),
                            ("static_tail", &static_tail),
                            ("music_h", &music_h),
                        ])
                        .unwrap()
                        .pop()
                        .unwrap()
                        .to_vec_f32()
                    };

                    let n = w_len * 128;
                    let mut x0 = vec![0.0f32; n];
                    let mut eps = win_noise.to_vec();
                    if dit_sampler == "ab3" {
                        let times = euler_times(dit_steps - 1, 1.0);
                        let mut history: Vec<(f32, Vec<f32>)> = Vec::new();
                        for idx in 0..(times.len() - 1) {
                            let t_step = Instant::now();
                            let time = times[idx];
                            let step_dt = time - times[idx + 1];
                            let state: Vec<f32> = x0
                                .iter()
                                .zip(&eps)
                                .map(|(&a, &b)| (1.0 - time) * a + time * b)
                                .collect();
                            let vel = predict(&x0, &eps, time);
                            history.insert(0, (time, vel));
                            if history.len() > 3 {
                                history.truncate(3);
                            }
                            let increment = if idx == 0 {
                                let v0 = &history[0].1;
                                let half_x0: Vec<f32> =
                                    state.iter().zip(v0).map(|(&s, &v)| s - time * v).collect();
                                let half_eps: Vec<f32> = state
                                    .iter()
                                    .zip(v0)
                                    .map(|(&s, &v)| s + (1.0 - time) * v)
                                    .collect();
                                predict(&half_x0, &half_eps, time - step_dt * 0.5)
                            } else {
                                let nodes: Vec<f32> = history.iter().map(|&(t, _)| t).collect();
                                let weights = adams_bashforth_weights(&nodes, time, time - step_dt);
                                let mut acc = vec![0.0f32; n];
                                for (&w, (_, v)) in weights.iter().zip(&history) {
                                    for i in 0..n {
                                        acc[i] += w * v[i];
                                    }
                                }
                                acc
                            };
                            for i in 0..n {
                                x0[i] = state[i] - time * increment[i];
                                eps[i] = state[i] + (1.0 - time) * increment[i];
                            }
                            eprintln!(
                                "    W{} AB3 interval {}/{} ({:.2}s)",
                                win_i + 1,
                                idx + 1,
                                times.len() - 1,
                                t_step.elapsed().as_secs_f64()
                            );
                        }
                    } else {
                        let times = euler_times(dit_steps, 1.0);
                        for (idx, &time) in times.iter().enumerate().take(times.len() - 1) {
                            let t_step = Instant::now();
                            let vel = predict(&x0, &eps, time);
                            for i in 0..n {
                                let state = (1.0 - time) * x0[i] + time * eps[i];
                                x0[i] = state - time * vel[i];
                                eps[i] = state + (1.0 - time) * vel[i];
                            }
                            eprintln!(
                                "    W{} Euler step {}/{} ({:.2}s)",
                                win_i + 1,
                                idx + 1,
                                dit_steps,
                                t_step.elapsed().as_secs_f64()
                            );
                        }
                    }
                    // Preserve locked overlap from prior window; copy fresh editable tail + new hop.
                    let write_from = locked;
                    song_latents[(w_start + write_from) * 128..w_end * 128]
                        .copy_from_slice(&x0[write_from * 128..]);
                    eprintln!(
                        "  Window {} finished in {:.2}s",
                        win_i + 1,
                        t_win.elapsed().as_secs_f64()
                    );
                }
                let t_dit = t_s3.elapsed().as_secs_f64();
                if let Some(cache) = latents_cache.as_ref() {
                    write_f32_bin(cache, &song_latents);
                    eprintln!("  Saved full latents to {}", cache.display());
                }
                (song_latents, t_text, t_dit)
            };

            // ---- Stage 4: Chunked EAR-VAE2 Spectral Audio Decoder + 4096-pt iSTFT (opset 29) ----
            // Matches upstream `audio_decoder.py::iter_pcm` (chunk=128, overlap=32, spl=1920).
            const DEC_CHUNK: usize = 128;
            const DEC_OVERLAP: usize = 32;
            const SPL: usize = 1920;
            let last_start = total_frames.saturating_sub(DEC_CHUNK);
            let mut starts: Vec<usize> = (0..last_start).step_by(DEC_CHUNK - DEC_OVERLAP).collect();
            starts.push(last_start);

            eprintln!(
                "[Stage 4/4] Decoding {total_frames} latent frames in {} chunks (chunk={DEC_CHUNK}, overlap={DEC_OVERLAP})...",
                starts.len()
            );
            let t_s4 = Instant::now();
            let mut dec = InferenceSession::load(model_dir.join("audio_decoder.onnx")).unwrap();
            let total_samples = total_frames * SPL;
            let mut full_l = Vec::with_capacity(total_samples);
            let mut full_r = Vec::with_capacity(total_samples);
            let mut position = 0usize;

            for (ci, &start) in starts.iter().enumerate() {
                let end = (start + DEC_CHUNK).min(total_frames);
                let stable_end = if start == last_start {
                    end
                } else {
                    end - DEC_OVERLAP / 2
                };
                if stable_end * SPL <= position {
                    continue;
                }
                let c_len = end - start;
                let t_c = Instant::now();
                let lat_t =
                    Tensor::from_f32(&[1, c_len, 128], &full_latents[start * 128..end * 128])
                        .unwrap();
                let chunk_pcm = dec
                    .run(&[("latent", &lat_t)])
                    .unwrap()
                    .pop()
                    .unwrap()
                    .to_vec_f32();
                let c_samples = c_len * SPL;
                let rel_start = position - start * SPL;
                let rel_end = (stable_end - start) * SPL;
                full_l.extend_from_slice(&chunk_pcm[rel_start..rel_end]);
                full_r.extend_from_slice(&chunk_pcm[c_samples + rel_start..c_samples + rel_end]);
                position = stable_end * SPL;
                eprintln!(
                    "  Decoder chunk {}/{}: frames [{start}..{end}) -> published {:.2}s ({:.2}s)",
                    ci + 1,
                    starts.len(),
                    position as f64 / 48_000.0,
                    t_c.elapsed().as_secs_f64()
                );
            }
            let dec_secs = t_s4.elapsed().as_secs_f64();
            let num_samples = full_l.len();
            let mut pcm = Vec::with_capacity(num_samples * 2);
            pcm.extend_from_slice(&full_l);
            pcm.extend_from_slice(&full_r);
            write_wav_stereo_48k_pcm16(&out_wav, &pcm, num_samples);

            let peak = pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            let rms = (pcm.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
                / pcm.len() as f64)
                .sqrt();
            let rms_db = 20.0 * rms.max(1e-12).log10();
            eprintln!(
                "DONE! Wrote {} ({:.2}s @ 48 kHz stereo, {} samples, peak={:.4}, rms={:.1} dBFS)",
                out_wav.display(),
                num_samples as f64 / 48_000.0,
                num_samples,
                peak,
                rms_db
            );
            eprintln!(
                "Timings: LM={:.2}s ({:.2} tok/s) | Text={:.2}s | DiT={:.2}s | Decoder={:.2}s | Total={:.2}s",
                lm_secs,
                if lm_secs > 0.0 {
                    total_frames as f64 / lm_secs
                } else {
                    0.0
                },
                text_secs,
                dit_secs,
                dec_secs,
                total_start.elapsed().as_secs_f64()
            );
            eprintln!(
                "Music codes (first 16): {:?}",
                &music_codes[..music_codes.len().min(16)]
            );
        }
        _ => {
            eprintln!(
                "Usage: ace_music_v1_flash_render <verify-decoder|verify-prompt|verify-dit|verify-lm|render> ..."
            );
            std::process::exit(2);
        }
    }
}
