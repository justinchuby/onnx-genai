//! End-to-end real Snapdragon X Elite (`QnnHtp.dll`) + 12-core Oryon CPU benchmark for
//! `Qwen2.5-0.5B-Instruct` (`qwen2.5-0.5b-instruct-q4_0.gguf` + calibrated `uint16` scales).
//!
//! Uses 100% pure standard ONNX opset 21–23 (ZERO `com.microsoft::MatMulNBits` and ZERO
//! `com.microsoft::GroupQueryAttention`), compiles ALL 24 transformer layers into ONE
//! single `QnnGraph` per sequence length (`AR-64` prefill + `AR-1` decode) sharing ONE
//! `QnnSharedContext` `.bin` file, uses zero-tile 4D broadcast GQA + read-only FP16 KV
//! cache with tiny 12 KB new-KV outputs, and executes `embeddings` + `lm_head` on CPU.
//!
//! Run on `surface-arm-npu` via `tq.exe`:
//! `cargo test --release -p onnx-runtime-ep-qnn --test qwen25_05b_hardware -- --ignored --nocapture`

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use onnx_runtime_ep_qnn::{
    HtpPerformanceMode, HtpPrecision, QnnConfig, QnnRuntime, QnnSharedContext, compile_partition,
    partition_graph,
};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

// Qwen2.5-0.5B-Instruct architectural constants read directly from the GGUF.
const N_LAYERS: usize = 24;
const HIDDEN: usize = 896;
const INTER: usize = 4864;
const Q_HEADS: usize = 14;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const GQA_GROUP: usize = Q_HEADS / KV_HEADS; // 7
const VOCAB_SIZE: usize = 151_936;
const RMS_EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 1_000_000.0;

// ── Minimal pure-Rust GGUF v3 reader (Q4_0 / Q8_0 / F32 + vocab tokens) ───────

#[derive(Clone, Debug)]
struct GgufTensorMeta {
    dims: Vec<u64>,
    ggml_type: u32,
    offset: u64,
}

struct GgufModel {
    data: Vec<u8>,
    data_offset: usize,
    tensors: HashMap<String, GgufTensorMeta>,
    vocab: Vec<String>,
}

impl GgufModel {
    fn load(path: &Path) -> Self {
        let mut f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let mut data = Vec::new();
        f.read_to_end(&mut data).expect("read GGUF file");
        assert_eq!(&data[0..4], b"GGUF", "not a GGUF file");
        let mut cur = 4usize;

        let read_u32 = |c: &mut usize| -> u32 {
            let v = u32::from_le_bytes(data[*c..*c + 4].try_into().unwrap());
            *c += 4;
            v
        };
        let read_u64 = |c: &mut usize| -> u64 {
            let v = u64::from_le_bytes(data[*c..*c + 8].try_into().unwrap());
            *c += 8;
            v
        };
        let read_str = |c: &mut usize| -> String {
            let len = read_u64(c) as usize;
            let s = String::from_utf8_lossy(&data[*c..*c + len]).into_owned();
            *c += len;
            s
        };
        fn skip_val(data: &[u8], c: &mut usize, vtype: u32) {
            match vtype {
                0 | 1 | 7 => *c += 1,
                2 | 3 => *c += 2,
                4..=6 => *c += 4,
                10..=12 => *c += 8,
                8 => {
                    let len = u64::from_le_bytes(data[*c..*c + 8].try_into().unwrap()) as usize;
                    *c += 8 + len;
                }
                9 => {
                    let et = u32::from_le_bytes(data[*c..*c + 4].try_into().unwrap());
                    let cnt =
                        u64::from_le_bytes(data[*c + 4..*c + 12].try_into().unwrap()) as usize;
                    *c += 12;
                    let elem_sz = match et {
                        0 | 1 | 7 => Some(1usize),
                        2 | 3 => Some(2),
                        4..=6 => Some(4),
                        10..=12 => Some(8),
                        _ => None,
                    };
                    if let Some(sz) = elem_sz {
                        *c += sz * cnt;
                    } else {
                        for _ in 0..cnt {
                            skip_val(data, c, et);
                        }
                    }
                }
                other => panic!("unsupported GGUF value type {other}"),
            }
        }

        let _ver = read_u32(&mut cur);
        let n_tensors = read_u64(&mut cur) as usize;
        let n_kv = read_u64(&mut cur) as usize;

        let mut vocab = Vec::new();
        for _ in 0..n_kv {
            let key = read_str(&mut cur);
            let vt = read_u32(&mut cur);
            if key == "tokenizer.ggml.tokens" && vt == 9 {
                let et = read_u32(&mut cur);
                let cnt = read_u64(&mut cur) as usize;
                assert_eq!(et, 8);
                vocab.reserve(cnt);
                for _ in 0..cnt {
                    vocab.push(read_str(&mut cur));
                }
            } else {
                skip_val(&data, &mut cur, vt);
            }
        }

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_str(&mut cur);
            let ndims = read_u32(&mut cur) as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(read_u64(&mut cur));
            }
            let ggml_type = read_u32(&mut cur);
            let offset = read_u64(&mut cur);
            tensors.insert(
                name,
                GgufTensorMeta {
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        // GGUF default alignment is 32 bytes.
        let data_offset = cur.div_ceil(32) * 32;
        Self {
            data,
            data_offset,
            tensors,
            vocab,
        }
    }

    fn tensor_bytes(&self, name: &str) -> (&GgufTensorMeta, &[u8]) {
        let meta = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing GGUF tensor '{name}'"));
        let start = self.data_offset + meta.offset as usize;
        let elems: usize = meta.dims.iter().map(|&d| d as usize).product();
        let byte_len = match meta.ggml_type {
            0 => elems * 4,         // F32
            1 => elems * 2,         // F16
            2 => (elems / 32) * 18, // Q4_0
            8 => (elems / 32) * 34, // Q8_0
            other => panic!("unsupported ggml_type {other} for '{name}'"),
        };
        (meta, &self.data[start..start + byte_len])
    }

    fn read_f32(&self, name: &str) -> Vec<f32> {
        let (meta, raw) = self.tensor_bytes(name);
        match meta.ggml_type {
            0 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            1 => raw
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => panic!("expected F32/F16 for '{name}', got ggml_type={other}"),
        }
    }

    /// Extract one or more horizontally concatenated GGML `Q4_0` `[K, N_i]` weights into
    /// symmetric per-channel `INT4` (`[K, sum(N_i)]` packed + per-channel scales).
    fn extract_fused_per_channel_i4_kn(
        &self,
        names: &[&str],
        k: usize,
        ns: &[usize],
        extra_scales: &[f32],
    ) -> (Vec<u8>, Vec<f32>) {
        let total_n: usize = ns.iter().sum();
        let mut packed = vec![0u8; (k * total_n).div_ceil(2)];
        let mut ch_scales = vec![0.0f32; total_n];
        let mut col_off = 0usize;
        for ((&name, &n), &extra) in names.iter().zip(ns.iter()).zip(extra_scales.iter()) {
            let (meta, raw) = self.tensor_bytes(name);
            assert_eq!(meta.ggml_type, 2, "{name} must be GGML Q4_0");
            let blocks_per_row = k / 32;
            let row_bytes = blocks_per_row * 18;
            let mut row_f32 = vec![0.0f32; k];
            for row in 0..n {
                let r_slice = &raw[row * row_bytes..(row + 1) * row_bytes];
                let mut amax = 0.0f32;
                for b in 0..blocks_per_row {
                    let blk = &r_slice[b * 18..(b + 1) * 18];
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for j in 0..16 {
                        let byte = blk[2 + j];
                        let v0 = (((byte & 0x0F) as i8) - 8) as f32 * d;
                        let v1 = (((byte >> 4) as i8) - 8) as f32 * d;
                        row_f32[b * 32 + j] = v0;
                        row_f32[b * 32 + 16 + j] = v1;
                        amax = amax.max(v0.abs()).max(v1.abs());
                    }
                }
                let s = (amax / 7.0).max(1e-7);
                let col = col_off + row;
                ch_scales[col] = s * extra;
                let inv_s = 1.0 / s;
                for (kk, &val) in row_f32.iter().enumerate() {
                    let q = (val * inv_s).round().clamp(-7.0, 7.0) as i8;
                    let nib = (q as u8) & 0x0F;
                    let idx = kk * total_n + col;
                    if idx.is_multiple_of(2) {
                        packed[idx / 2] |= nib;
                    } else {
                        packed[idx / 2] |= nib << 4;
                    }
                }
            }
            col_off += n;
        }
        (packed, ch_scales)
    }

    /// Dequantize a single token row from `token_embd.weight` (`Q4_0`, `[896, 151936]`).
    fn embed_token_f32(&self, token_id: usize, out: &mut [f32]) {
        let (_, raw) = self.tensor_bytes("token_embd.weight");
        let blocks_per_row = HIDDEN / 32;
        let row_bytes = blocks_per_row * 18;
        let row = &raw[token_id * row_bytes..(token_id + 1) * row_bytes];
        for b in 0..blocks_per_row {
            let blk = &row[b * 18..(b + 1) * 18];
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for j in 0..16 {
                let byte = blk[2 + j];
                out[b * 32 + j] = (((byte & 0x0F) as i8) - 8) as f32 * d;
                out[b * 32 + 16 + j] = (((byte >> 4) as i8) - 8) as f32 * d;
            }
        }
    }

    fn decode_tokens(&self, ids: &[usize]) -> String {
        let mut raw_bytes = Vec::new();
        for &id in ids {
            if let Some(tok) = self.vocab.get(id) {
                // Qwen2 GPT-2 byte-level BPE unicode -> UTF-8 decoder.
                for ch in tok.chars() {
                    if let Some(b) = gpt2_unicode_to_byte(ch) {
                        raw_bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}

fn gpt2_unicode_to_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    if (33..=126).contains(&cp) || (161..=172).contains(&cp) || (174..=255).contains(&cp) {
        return Some(cp as u8);
    }
    if (256..=323).contains(&cp) {
        // Inverse of GPT-2 bytes_to_unicode() for the 68 non-printable/whitespace bytes.
        let mut n = 0u32;
        for b in 0u32..=255 {
            if !((33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)) {
                if 256 + n == cp {
                    return Some(b as u8);
                }
                n += 1;
            }
        }
    }
    None
}

// ── Minimal JSON parser for calibrated activation scales (`scale`, `zp`) ──────

#[derive(Clone, Copy, Debug)]
struct ActScale {
    scale: f32,
    zp: u16,
}

fn load_act_scales(path: &Path) -> HashMap<String, ActScale> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut map = HashMap::new();
    let mut cur_key: Option<String> = None;
    let mut cur_scale: Option<f32> = None;
    let mut cur_zp: Option<u16> = None;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('"') && t.ends_with('{') {
            let end = t[1..].find('"').unwrap();
            cur_key = Some(t[1..1 + end].to_string());
            cur_scale = None;
            cur_zp = None;
        } else if let Some(rest) = t.strip_prefix("\"scale\":") {
            let num = rest.trim().trim_end_matches(',');
            cur_scale = num.parse::<f32>().ok();
        } else if let Some(rest) = t.strip_prefix("\"zp\":") {
            let num = rest.trim().trim_end_matches(',');
            cur_zp = num.parse::<u16>().ok();
        } else if t.starts_with('}')
            && let (Some(k), Some(s), Some(z)) = (cur_key.take(), cur_scale.take(), cur_zp.take())
        {
            map.insert(k, ActScale { scale: s, zp: z });
        }
    }
    map
}

// ── Fast 12-core Oryon CPU packed Q8_0 / Q4_0 lm_head (`151936 x 896`) ────────

/// Persistent 12-core spin-synchronized worker pool with 4-row-interleaved Q4_0 tiles,
/// `f16` block scales (saving 8.5 MiB/tok LPDDR5x bandwidth), and ARMv8.2 NEON `SDOT`.
struct FastLmHead {
    n_threads: usize,
    state: Arc<LmHeadShared>,
    epoch: Arc<AtomicU64>,
    done_count: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

struct LmHeadShared {
    use_q8: bool,
    /// For Q4_0: 4-row-interleaved tiles `[row_group][block 0..28][4 * 16B]`.
    /// For Q8_0: row-major `[row][block 0..28][32B]`.
    weights: Vec<u8>,
    /// For Q4_0: 4-row-interleaved `f16` scales `[row_group][block 0..28][4 * u16]`.
    /// For Q8_0: row-major `f32` scales `[row][28]`.
    scales_f16: Vec<u16>,
    scales_f32: Vec<f32>,
    x_scales: std::cell::UnsafeCell<[f32; HIDDEN / 32]>,
    x_q8: std::cell::UnsafeCell<[i8; HIDDEN]>,
    out_ids: Vec<AtomicUsize>,
    out_bits: Vec<std::sync::atomic::AtomicU32>,
}

// SAFETY: `x_scales`/`x_q8` are written exclusively by main thread before bumping `epoch`
// (`Release`) and read-only by workers after observing `epoch` (`Acquire`) until `done_count` completes.
unsafe impl Sync for LmHeadShared {}
unsafe impl Send for LmHeadShared {}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q4_0_4tile_sdot(
    tile_w: *const u8,
    tile_s: *const u16,
    x_scales: &[f32; 28],
    x_q8: &[i8; 896],
) -> [f32; 4] {
    use std::arch::aarch64::*;
    unsafe {
        let mask_0f = vdupq_n_u8(0x0F);
        let sub_8 = vdupq_n_s8(8);
        let zero = vdupq_n_s32(0);
        let sign_mask = vdupq_n_u32(0x8000);
        let mag_mask = vdupq_n_u32(0x7FFF);
        let exp_bias = vdupq_n_u32(0x1C000);
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..28 {
            let xp = x_q8.as_ptr().add(b * 32);
            let x_lo = vld1q_s8(xp);
            let x_hi = vld1q_s8(xp.add(16));
            let wp = tile_w.add(b * 64);

            let raw0 = vld1q_u8(wp);
            let d0 = vdotq_s32(
                vdotq_s32(
                    zero,
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f)), sub_8),
                    x_lo,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0)), sub_8),
                x_hi,
            );
            let raw1 = vld1q_u8(wp.add(16));
            let d1 = vdotq_s32(
                vdotq_s32(
                    zero,
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f)), sub_8),
                    x_lo,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1)), sub_8),
                x_hi,
            );
            let raw2 = vld1q_u8(wp.add(32));
            let d2 = vdotq_s32(
                vdotq_s32(
                    zero,
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw2, mask_0f)), sub_8),
                    x_lo,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw2)), sub_8),
                x_hi,
            );
            let raw3 = vld1q_u8(wp.add(48));
            let d3 = vdotq_s32(
                vdotq_s32(
                    zero,
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw3, mask_0f)), sub_8),
                    x_lo,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw3)), sub_8),
                x_hi,
            );

            // Pairwise horizontal sum of 4 rows into one `int32x4_t` -> `float32x4_t`!
            let p01 = vpaddq_s32(d0, d1);
            let p23 = vpaddq_s32(d2, d3);
            let sums_f = vcvtq_f32_s32(vpaddq_s32(p01, p23));

            // Branchless NEON SIMD f16 -> f32 for 4 normal/zero Q4_0 scales (zero `asm!` barrier!).
            let h16 = vld1_u16(tile_s.add(b * 4));
            let h32 = vmovl_u16(h16);
            let mag = vandq_u32(h32, mag_mask);
            let nz = vtstq_u32(mag, mag);
            let sgn = vshlq_n_u32::<16>(vandq_u32(h32, sign_mask));
            let f_bits = vandq_u32(
                nz,
                vorrq_u32(sgn, vshlq_n_u32::<13>(vaddq_u32(mag, exp_bias))),
            );
            let s_vec = vmulq_n_f32(vreinterpretq_f32_u32(f_bits), *x_scales.get_unchecked(b));
            acc = vfmaq_f32(acc, sums_f, s_vec);
        }
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), acc);
        out
    }
}

fn scan_shard(
    st: &LmHeadShared,
    r_start: usize,
    r_end: usize,
    xs: &[f32; 28],
    xq: &[i8; 896],
) -> (usize, f32) {
    let mut best_id = r_start;
    let mut best_val = f32::NEG_INFINITY;
    if !st.use_q8 {
        let g_start = r_start / 4;
        let g_end = r_end / 4;
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod")
            && std::arch::is_aarch64_feature_detected!("fp16")
        {
            for g in g_start..g_end {
                let vals = unsafe {
                    dot_q4_0_4tile_sdot(
                        st.weights.as_ptr().add(g * 28 * 64),
                        st.scales_f16.as_ptr().add(g * 28 * 4),
                        xs,
                        xq,
                    )
                };
                let base = g * 4;
                for (k, &v) in vals.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_id = base + k;
                    }
                }
            }
            return (best_id, best_val);
        }
        // Scalar fallback on tiled layout.
        for g in g_start..g_end {
            let base = g * 4;
            for k in 0..4 {
                let mut acc = 0.0f32;
                for b in 0..28 {
                    let blk = &st.weights[g * 28 * 64 + b * 64 + k * 16..][..16];
                    let xq_b = &xq[b * 32..(b + 1) * 32];
                    let mut sumi = 0i32;
                    for j in 0..16 {
                        let byte = blk[j];
                        sumi += (((byte & 0x0F) as i32) - 8) * (xq_b[j] as i32)
                            + (((byte >> 4) as i32) - 8) * (xq_b[16 + j] as i32);
                    }
                    let sw = half::f16::from_bits(st.scales_f16[g * 28 * 4 + b * 4 + k]).to_f32();
                    acc += (sumi as f32) * (sw * xs[b]);
                }
                if acc > best_val {
                    best_val = acc;
                    best_id = base + k;
                }
            }
        }
        return (best_id, best_val);
    }

    let row_w = 28 * 32;
    for row in r_start..r_end {
        let w_row = &st.weights[row * row_w..(row + 1) * row_w];
        let s_row = &st.scales_f32[row * 28..(row + 1) * 28];
        let v = dot_q8_0_row(w_row, s_row, xs, xq);
        if v > best_val {
            best_val = v;
            best_id = row;
        }
    }
    (best_id, best_val)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q8_0_row_sdot(
    w_row: &[u8],
    s_row: &[f32],
    x_scales: &[f32; 28],
    x_q8: &[i8; 896],
) -> f32 {
    use std::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_s32(0);
        let mut acc = 0.0f32;
        for b in 0..28 {
            let wp = w_row.as_ptr().add(b * 32) as *const i8;
            let xp = x_q8.as_ptr().add(b * 32);
            let d0 = vdotq_s32(zero, vld1q_s8(wp), vld1q_s8(xp));
            let d1 = vdotq_s32(d0, vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)));
            let sumi = vaddvq_s32(d1);
            acc += (sumi as f32) * (*s_row.get_unchecked(b) * *x_scales.get_unchecked(b));
        }
        acc
    }
}

#[inline(always)]
fn dot_q8_0_row(w_row: &[u8], s_row: &[f32], x_scales: &[f32; 28], x_q8: &[i8; 896]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_q8_0_row_sdot(w_row, s_row, x_scales, x_q8) };
        }
        use std::arch::aarch64::*;
        unsafe {
            let mut acc = 0.0f32;
            for b in 0..28 {
                let wp = w_row.as_ptr().add(b * 32) as *const i8;
                let xp = x_q8.as_ptr().add(b * 32);
                let w_lo = vld1q_s8(wp);
                let w_hi = vld1q_s8(wp.add(16));
                let x_lo = vld1q_s8(xp);
                let x_hi = vld1q_s8(xp.add(16));
                let p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
                let p1 = vmlal_s8(p0, vget_high_s8(w_lo), vget_high_s8(x_lo));
                let p2 = vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi));
                let p3 = vmlal_s8(p2, vget_high_s8(w_hi), vget_high_s8(x_hi));
                let s32 = vaddq_s32(vpaddlq_s16(p1), vpaddlq_s16(p3));
                let sumi = vaddvq_s32(s32);
                acc += (sumi as f32) * (*s_row.get_unchecked(b) * *x_scales.get_unchecked(b));
            }
            acc
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut acc = 0.0f32;
        for b in 0..28 {
            let blk = &w_row[b * 32..(b + 1) * 32];
            let xq = &x_q8[b * 32..(b + 1) * 32];
            let mut sumi = 0i32;
            for j in 0..32 {
                sumi += (blk[j] as i8 as i32) * (xq[j] as i32);
            }
            acc += (sumi as f32) * (s_row[b] * x_scales[b]);
        }
        acc
    }
}

impl FastLmHead {
    fn new(raw_gguf_weights: &[u8], use_q8: bool, n_threads: usize) -> Self {
        let nb = HIDDEN / 32; // 28
        let (weights, scales_f16, scales_f32) = if !use_q8 {
            assert_eq!(VOCAB_SIZE % 4, 0);
            let n_groups = VOCAB_SIZE / 4;
            let mut w = vec![0u8; n_groups * nb * 64];
            let mut sf16 = vec![0u16; n_groups * nb * 4];
            for g in 0..n_groups {
                for k in 0..4 {
                    let row = g * 4 + k;
                    let r_src = &raw_gguf_weights[row * nb * 18..(row + 1) * nb * 18];
                    for b in 0..nb {
                        let blk = &r_src[b * 18..(b + 1) * 18];
                        sf16[g * nb * 4 + b * 4 + k] = u16::from_le_bytes([blk[0], blk[1]]);
                        w[g * nb * 64 + b * 64 + k * 16..][..16].copy_from_slice(&blk[2..]);
                    }
                }
            }
            (w, sf16, Vec::new())
        } else {
            let mut w = vec![0u8; VOCAB_SIZE * nb * 32];
            let mut sf32 = vec![0.0f32; VOCAB_SIZE * nb];
            for row in 0..VOCAB_SIZE {
                let r_src = &raw_gguf_weights[row * nb * 34..(row + 1) * nb * 34];
                for b in 0..nb {
                    let blk = &r_src[b * 34..(b + 1) * 34];
                    sf32[row * nb + b] = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    w[row * nb * 32 + b * 32..][..32].copy_from_slice(&blk[2..]);
                }
            }
            (w, Vec::new(), sf32)
        };
        let n_threads = n_threads.max(1);
        let state = Arc::new(LmHeadShared {
            use_q8,
            weights,
            scales_f16,
            scales_f32,
            x_scales: std::cell::UnsafeCell::new([0.0f32; HIDDEN / 32]),
            x_q8: std::cell::UnsafeCell::new([0i8; HIDDEN]),
            out_ids: (0..n_threads).map(|_| AtomicUsize::new(0)).collect(),
            out_bits: (0..n_threads)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
        });
        let epoch = Arc::new(AtomicU64::new(0));
        let done_count = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let chunk = VOCAB_SIZE.div_ceil(n_threads).div_ceil(4) * 4;

        let mut workers = Vec::with_capacity(n_threads - 1);
        for tid in 1..n_threads {
            let st = Arc::clone(&state);
            let ep = Arc::clone(&epoch);
            let dc = Arc::clone(&done_count);
            let sp = Arc::clone(&stop);
            let r_start = (tid * chunk).min(VOCAB_SIZE);
            let r_end = (r_start + chunk).min(VOCAB_SIZE);
            workers.push(std::thread::spawn(move || {
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let cur = ep.load(Ordering::Acquire);
                        if cur != seen {
                            seen = cur;
                            break;
                        }
                        if sp.load(Ordering::Acquire) {
                            return;
                        }
                        spins += 1;
                        if spins < 20_000 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                    if sp.load(Ordering::Acquire) {
                        return;
                    }
                    let xs = unsafe { &*st.x_scales.get() };
                    let xq = unsafe { &*st.x_q8.get() };
                    let (best_id, best_val) = scan_shard(&st, r_start, r_end, xs, xq);
                    st.out_ids[tid].store(best_id, Ordering::Relaxed);
                    st.out_bits[tid].store(best_val.to_bits(), Ordering::Relaxed);
                    dc.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            n_threads,
            state,
            epoch,
            done_count,
            stop,
            workers,
        }
    }

    fn argmax(&self, hidden_f32: &[f32]) -> (usize, f32) {
        unsafe {
            let xs = &mut *self.state.x_scales.get();
            let xq = &mut *self.state.x_q8.get();
            for b in 0..28 {
                let sl = &hidden_f32[b * 32..(b + 1) * 32];
                let mut amax = 0.0f32;
                for &v in sl {
                    amax = amax.max(v.abs());
                }
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                xs[b] = d;
                for j in 0..32 {
                    xq[b * 32 + j] = (sl[j] * id).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let n_workers = self.n_threads - 1;
        self.done_count.store(0, Ordering::Relaxed);
        self.epoch.fetch_add(1, Ordering::Release);

        let chunk = VOCAB_SIZE.div_ceil(self.n_threads).div_ceil(4) * 4;
        let r_end = chunk.min(VOCAB_SIZE);
        let xs = unsafe { &*self.state.x_scales.get() };
        let xq = unsafe { &*self.state.x_q8.get() };
        let (mut best_id, mut best_val) = scan_shard(&self.state, 0, r_end, xs, xq);

        while self.done_count.load(Ordering::Acquire) < n_workers {
            std::hint::spin_loop();
        }
        for tid in 1..self.n_threads {
            let val = f32::from_bits(self.state.out_bits[tid].load(Ordering::Relaxed));
            if val > best_val {
                best_val = val;
                best_id = self.state.out_ids[tid].load(Ordering::Relaxed);
            }
        }
        (best_id, best_val)
    }

    fn weight_bytes(&self) -> usize {
        self.state.weights.len() + self.state.scales_f16.len() * 2 + self.state.scales_f32.len() * 4
    }
}

impl Drop for FastLmHead {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::Release);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// ── Standard ONNX opset 23 24-layer Qwen2.5-0.5B body graph builder ──────────

fn add_val(g: &mut Graph, name: &str, dt: DataType, dims: &[usize]) -> ValueId {
    g.create_named_value(name, dt, static_shape(dims.iter().copied()))
}

fn add_init(g: &mut Graph, name: &str, dt: DataType, dims: Vec<usize>, bytes: Vec<u8>) -> ValueId {
    let vid = add_val(g, name, dt, &dims);
    g.set_initializer(
        vid,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes))),
    );
    vid
}

fn f32_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect()
}

fn add_qdq_u16(
    g: &mut Graph,
    prefix: &str,
    input: ValueId,
    dims: &[usize],
    act_scale: ActScale,
) -> ValueId {
    let s = add_init(
        g,
        &format!("{prefix}_s"),
        DataType::Float32,
        vec![],
        act_scale.scale.to_le_bytes().to_vec(),
    );
    let zp = add_init(
        g,
        &format!("{prefix}_zp"),
        DataType::Uint16,
        vec![],
        act_scale.zp.to_le_bytes().to_vec(),
    );
    let q = add_val(g, &format!("{prefix}_q"), DataType::Uint16, dims);
    let dq = add_val(g, &format!("{prefix}_dq"), DataType::Float16, dims);
    g.insert_node(Node::new(
        NodeId(0),
        "QuantizeLinear",
        vec![Some(input), Some(s), Some(zp)],
        vec![q],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(q), Some(s), Some(zp)],
        vec![dq],
    ));
    dq
}

fn fill_rope_mat_f16(pos_start: usize, seq: usize, out_buf: &mut [u8]) {
    out_buf.fill(0);
    let half_d = HEAD_DIM / 2;
    for t in 0..seq {
        let pos = (pos_start + t) as f64;
        let base = t * HEAD_DIM * HEAD_DIM;
        for i in 0..half_d {
            let freq = 1.0 / ROPE_THETA.powf((2 * i) as f64 / HEAD_DIM as f64);
            let angle = pos * freq;
            let c = half::f16::from_f32(angle.cos() as f32).to_le_bytes();
            let s = half::f16::from_f32(angle.sin() as f32).to_le_bytes();
            let ns = half::f16::from_f32(-(angle.sin() as f32)).to_le_bytes();
            // Row-vector `x @ R`:
            //   out[i]      = x[i]*cos - x[i+32]*sin  => R[i, i] = cos, R[i+32, i] = -sin
            //   out[i+32]   = x[i]*sin + x[i+32]*cos  => R[i, i+32] = +sin, R[i+32, i+32] = cos
            let p00 = (base + i * HEAD_DIM + i) * 2;
            let p10 = (base + (i + half_d) * HEAD_DIM + i) * 2;
            let p01 = (base + i * HEAD_DIM + (i + half_d)) * 2;
            let p11 = (base + (i + half_d) * HEAD_DIM + (i + half_d)) * 2;
            out_buf[p00..p00 + 2].copy_from_slice(&c);
            out_buf[p10..p10 + 2].copy_from_slice(&ns);
            out_buf[p01..p01 + 2].copy_from_slice(&s);
            out_buf[p11..p11 + 2].copy_from_slice(&c);
        }
    }
}

/// High-throughput pure standard ONNX opset-23 24-layer Qwen2.5-0.5B graph with:
/// 1. Horizontal `QKV` (`[896, 1152]`) & `GateUp` (`[896, 9728]`) weight fusion (`168 -> 96` MatMuls!)
/// 2. Folded `1/sqrt(64)` inside `Q` columns of `QKV` (zero `Mul(attn_scale)` ops)
/// 3. Matrix `RoPE` (`[16, 64] @ R[64, 64]`) rotating all 14 Q + 2 K heads in ONE MatMul (`384 -> 24` ops)
/// 4. Zero-tile 4D broadcast GQA + pure `UFIXED_POINT_16` SwiGLU & residual stream!
fn add_qdq_u8(g: &mut Graph, tag: &str, src: ValueId, shape: &[usize], sc: ActScale) -> ValueId {
    let s8 = (sc.scale * 257.0).max(1e-6);
    let zp8 = ((sc.zp as u32 + 128) >> 8).min(255) as u8;
    let s_vid = add_init(
        g,
        &format!("{tag}_s8"),
        DataType::Float32,
        vec![],
        s8.to_le_bytes().to_vec(),
    );
    let z_vid = add_init(g, &format!("{tag}_z8"), DataType::Uint8, vec![], vec![zp8]);
    let q_vid = add_val(g, &format!("{tag}_q8"), DataType::Uint8, shape);
    g.insert_node(Node::new(
        NodeId(0),
        "QuantizeLinear",
        vec![Some(src), Some(s_vid), Some(z_vid)],
        vec![q_vid],
    ));
    let dq_vid = add_val(g, &format!("{tag}_dq8"), DataType::Float16, shape);
    g.insert_node(Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(q_vid), Some(s_vid), Some(z_vid)],
        vec![dq_vid],
    ));
    dq_vid
}

fn build_qwen25_fused_body_graph(
    gguf: &GgufModel,
    scales_map: &HashMap<String, ActScale>,
    seq: usize,
    kv_cap: usize,
    weight_only_fp16: bool,
    gqa_2matmul: bool,
    a8_mode: u8, // 0 = A16W4, 1 = A8W4 on FFN (GateUp+Down), 2 = A8W4 on all 4 linears
) -> Graph {
    let mut g = Graph::new();
    g.ensure_opset_import("", 23);

    let hidden_in = add_val(&mut g, "hidden_in", DataType::Float16, &[1, seq, HIDDEN]);
    let rope_shape: Vec<usize> = if seq == 1 {
        vec![1, HEAD_DIM, HEAD_DIM]
    } else {
        vec![1, seq, HEAD_DIM, HEAD_DIM]
    };
    let rope_mat = add_val(&mut g, "rope_mat", DataType::Float16, &rope_shape);
    let attn_mask = add_val(
        &mut g,
        "attn_mask",
        DataType::Float16,
        &[1, 1, seq, kv_cap + seq],
    );
    let past_k_all = add_val(
        &mut g,
        "past_k_all",
        DataType::Float16,
        &[N_LAYERS, KV_HEADS, HEAD_DIM, kv_cap],
    );
    let past_v_all = add_val(
        &mut g,
        "past_v_all",
        DataType::Float16,
        &[N_LAYERS, KV_HEADS, kv_cap, HEAD_DIM],
    );

    let mut past_ks = Vec::with_capacity(N_LAYERS);
    let mut past_vs = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        past_ks.push(add_val(
            &mut g,
            &format!("past_k_{l}"),
            DataType::Float16,
            &[1, KV_HEADS, HEAD_DIM, kv_cap],
        ));
        past_vs.push(add_val(
            &mut g,
            &format!("past_v_{l}"),
            DataType::Float16,
            &[1, KV_HEADS, kv_cap, HEAD_DIM],
        ));
    }
    let mut sp_pk = Node::new(NodeId(0), "Split", vec![Some(past_k_all)], past_ks.clone());
    sp_pk.attributes.insert("axis".into(), Attribute::Int(0));
    g.insert_node(sp_pk);
    let mut sp_pv = Node::new(NodeId(0), "Split", vec![Some(past_v_all)], past_vs.clone());
    sp_pv.attributes.insert("axis".into(), Attribute::Int(0));
    g.insert_node(sp_pv);

    let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();

    let mut h = if weight_only_fp16 {
        hidden_in
    } else {
        add_qdq_u16(
            &mut g,
            "emb_in_qdq",
            hidden_in,
            &[1, seq, HIDDEN],
            scales_map["emb_out"],
        )
    };
    let mut new_ks = Vec::with_capacity(N_LAYERS);
    let mut new_vs = Vec::with_capacity(N_LAYERS);

    let add_fused_linear = |g: &mut Graph,
                            names: &[&str],
                            ns: &[usize],
                            extra_scales: &[f32],
                            bias_names: Option<&[&str]>,
                            tag: &str,
                            act_in: ValueId,
                            k: usize,
                            out_sc: ActScale,
                            out_u8: bool|
     -> ValueId {
        let total_n: usize = ns.iter().sum();
        let (w_bytes, ch_s) = gguf.extract_fused_per_channel_i4_kn(names, k, ns, extra_scales);
        let w_vid = add_init(
            g,
            &format!("{tag}_wq"),
            DataType::Int4,
            vec![k, total_n],
            w_bytes,
        );
        let s_vid = add_init(
            g,
            &format!("{tag}_ws"),
            DataType::Float32,
            vec![total_n],
            ch_s.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        let w_dq = add_val(g, &format!("{tag}_wdq"), DataType::Float16, &[k, total_n]);
        let mut dq = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(w_vid), Some(s_vid)],
            vec![w_dq],
        );
        dq.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(dq);

        let mm_out = add_val(
            g,
            &format!("{tag}_mm"),
            DataType::Float16,
            &[1, seq, total_n],
        );
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(act_in), Some(w_dq)],
            vec![mm_out],
        ));

        let mm_res = if weight_only_fp16 {
            mm_out
        } else if out_u8 {
            add_qdq_u8(g, &format!("{tag}_oq"), mm_out, &[1, seq, total_n], out_sc)
        } else {
            add_qdq_u16(g, &format!("{tag}_oq"), mm_out, &[1, seq, total_n], out_sc)
        };
        if let Some(bnames) = bias_names {
            let mut b_all = Vec::with_capacity(total_n);
            for (&bn, &extra) in bnames.iter().zip(extra_scales.iter()) {
                for v in gguf.read_f32(bn) {
                    b_all.push(v * extra);
                }
            }
            let b_vid = add_init(
                g,
                &format!("{tag}_bias"),
                DataType::Float16,
                vec![total_n],
                f32_to_f16_bytes(&b_all),
            );
            let biased = add_val(
                g,
                &format!("{tag}_biased"),
                DataType::Float16,
                &[1, seq, total_n],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(mm_res), Some(b_vid)],
                vec![biased],
            ));
            biased
        } else {
            mm_res
        }
    };

    for l in 0..N_LAYERS {
        let lp = format!("l{l}");

        // 1. Attention RMSNorm (FP16 for exact 1e-6 precision).
        let rn1_w = add_init(
            &mut g,
            &format!("{lp}_rn1_w"),
            DataType::Float16,
            vec![HIDDEN],
            f32_to_f16_bytes(&gguf.read_f32(&format!("blk.{l}.attn_norm.weight"))),
        );
        let rn1_out = add_val(
            &mut g,
            &format!("{lp}_rn1"),
            DataType::Float16,
            &[1, seq, HIDDEN],
        );
        let mut rn1 = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(h), Some(rn1_w)],
            vec![rn1_out],
        );
        rn1.attributes.insert("axis".into(), Attribute::Int(-1));
        rn1.attributes
            .insert("epsilon".into(), Attribute::Float(RMS_EPS));
        g.insert_node(rn1);
        let rn1_dq = if weight_only_fp16 {
            rn1_out
        } else if a8_mode == 2 || a8_mode == 3 {
            add_qdq_u8(
                &mut g,
                &format!("{lp}_rn1_qdq"),
                rn1_out,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_rn1")],
            )
        } else {
            add_qdq_u16(
                &mut g,
                &format!("{lp}_rn1_qdq"),
                rn1_out,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_rn1")],
            )
        };

        // 2. ONE fused QKV projection `[1, seq, 896] @ [896, 1152]` + ONE BiasAdd!
        //    `Q` columns (0..896) fold `1/sqrt(64)` so ZERO `Mul(attn_scale)` ops exist.
        let q_max = scales_map[&format!("{lp}_q")].scale * 65535.0 * attn_scale;
        let k_max = scales_map[&format!("{lp}_k")].scale * 65535.0;
        let v_max = scales_map[&format!("{lp}_v")].scale * 65535.0;
        let qkv_sc = ActScale {
            scale: (q_max.max(k_max).max(v_max) / 65535.0).max(1e-5),
            zp: 32768,
        };
        let qn = format!("blk.{l}.attn_q.weight");
        let kn = format!("blk.{l}.attn_k.weight");
        let vn = format!("blk.{l}.attn_v.weight");
        let qb = format!("blk.{l}.attn_q.bias");
        let kb = format!("blk.{l}.attn_k.bias");
        let vb = format!("blk.{l}.attn_v.bias");
        let qkv_out = add_fused_linear(
            &mut g,
            &[&qn, &kn, &vn],
            &[Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM],
            &[attn_scale, 1.0, 1.0],
            Some(&[&qb, &kb, &vb]),
            &format!("{lp}_qkv"),
            rn1_dq,
            HIDDEN,
            qkv_sc,
            a8_mode == 2 || a8_mode == 3,
        );

        // Split `[QK(1024), V(128)]` along axis 2.
        let qk_flat = add_val(
            &mut g,
            &format!("{lp}_qk"),
            DataType::Float16,
            &[1, seq, (Q_HEADS + KV_HEADS) * HEAD_DIM],
        );
        let v_flat = add_val(
            &mut g,
            &format!("{lp}_vf"),
            DataType::Float16,
            &[1, seq, KV_HEADS * HEAD_DIM],
        );
        let mut sp_qkv = Node::new(
            NodeId(0),
            "Split",
            vec![Some(qkv_out)],
            vec![qk_flat, v_flat],
        );
        sp_qkv.attributes.insert("axis".into(), Attribute::Int(2));
        g.insert_node(sp_qkv);

        // 3. ONE Matrix RoPE MatMul rotating all 16 heads (`14 Q + 2 K`) simultaneously!
        let (q_gqa, k_rot, nk_t, vt) = if seq == 1 {
            let qk_3d = add_val(
                &mut g,
                &format!("{lp}_qk3"),
                DataType::Float16,
                &[1, Q_HEADS + KV_HEADS, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(qk_flat)],
                vec![qk_3d],
            ));
            let qk_rot = add_val(
                &mut g,
                &format!("{lp}_qkr"),
                DataType::Float16,
                &[1, Q_HEADS + KV_HEADS, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(qk_3d), Some(rope_mat)],
                vec![qk_rot],
            ));

            let q_rot = add_val(
                &mut g,
                &format!("{lp}_qr"),
                DataType::Float16,
                &[1, Q_HEADS, HEAD_DIM],
            );
            let k_rot3 = add_val(
                &mut g,
                &format!("{lp}_kr"),
                DataType::Float16,
                &[1, KV_HEADS, HEAD_DIM],
            );
            let mut sp_rk = Node::new(NodeId(0), "Split", vec![Some(qk_rot)], vec![q_rot, k_rot3]);
            sp_rk.attributes.insert("axis".into(), Attribute::Int(1));
            g.insert_node(sp_rk);

            let q_gqa = add_val(
                &mut g,
                &format!("{lp}_qgqa"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(q_rot)],
                vec![q_gqa],
            ));
            let k_rot = add_val(
                &mut g,
                &format!("new_k_{l}"),
                DataType::Float16,
                &[1, KV_HEADS, 1, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(k_rot3)],
                vec![k_rot],
            ));
            let nk_t = add_val(
                &mut g,
                &format!("{lp}_nkt"),
                DataType::Float16,
                &[1, KV_HEADS, HEAD_DIM, 1],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(k_rot3)],
                vec![nk_t],
            ));
            let vt = add_val(
                &mut g,
                &format!("new_v_{l}"),
                DataType::Float16,
                &[1, KV_HEADS, 1, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(v_flat)],
                vec![vt],
            ));
            (q_gqa, k_rot, nk_t, vt)
        } else {
            let qk_4d = add_val(
                &mut g,
                &format!("{lp}_qk4"),
                DataType::Float16,
                &[1, seq, Q_HEADS + KV_HEADS, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(qk_flat)],
                vec![qk_4d],
            ));
            let qk_rot = add_val(
                &mut g,
                &format!("{lp}_qkr"),
                DataType::Float16,
                &[1, seq, Q_HEADS + KV_HEADS, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(qk_4d), Some(rope_mat)],
                vec![qk_rot],
            ));
            let qk_t = add_val(
                &mut g,
                &format!("{lp}_qkt"),
                DataType::Float16,
                &[1, Q_HEADS + KV_HEADS, seq, HEAD_DIM],
            );
            let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(qk_rot)], vec![qk_t]);
            tr.attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
            g.insert_node(tr);

            let q_rot = add_val(
                &mut g,
                &format!("{lp}_qr"),
                DataType::Float16,
                &[1, Q_HEADS, seq, HEAD_DIM],
            );
            let k_rot = add_val(
                &mut g,
                &format!("new_k_{l}"),
                DataType::Float16,
                &[1, KV_HEADS, seq, HEAD_DIM],
            );
            let mut sp_rk = Node::new(NodeId(0), "Split", vec![Some(qk_t)], vec![q_rot, k_rot]);
            sp_rk.attributes.insert("axis".into(), Attribute::Int(1));
            g.insert_node(sp_rk);

            let q_gqa = add_val(
                &mut g,
                &format!("{lp}_qgqa"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(q_rot)],
                vec![q_gqa],
            ));
            let nk_t = add_val(
                &mut g,
                &format!("{lp}_nkt"),
                DataType::Float16,
                &[1, KV_HEADS, HEAD_DIM, seq],
            );
            let mut trk = Node::new(NodeId(0), "Transpose", vec![Some(k_rot)], vec![nk_t]);
            trk.attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]));
            g.insert_node(trk);

            let vr = add_val(
                &mut g,
                &format!("{lp}_vr"),
                DataType::Float16,
                &[1, seq, KV_HEADS, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(v_flat)],
                vec![vr],
            ));
            let vt = add_val(
                &mut g,
                &format!("new_v_{l}"),
                DataType::Float16,
                &[1, KV_HEADS, seq, HEAD_DIM],
            );
            let mut trv = Node::new(NodeId(0), "Transpose", vec![Some(vr)], vec![vt]);
            trv.attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
            g.insert_node(trv);
            (q_gqa, k_rot, nk_t, vt)
        };
        new_ks.push(k_rot);
        new_vs.push(vt);

        // 4. Zero-tile 4D broadcast GQA (with `1/sqrt(64)` already folded into `Q`!).
        let total_kv = kv_cap + seq;
        let sc_cat = if gqa_2matmul {
            let all_k = add_val(
                &mut g,
                &format!("{lp}_ak"),
                DataType::Float16,
                &[1, KV_HEADS, HEAD_DIM, total_kv],
            );
            let mut ck = Node::new(
                NodeId(0),
                "Concat",
                vec![Some(past_ks[l]), Some(nk_t)],
                vec![all_k],
            );
            ck.attributes.insert("axis".into(), Attribute::Int(3));
            g.insert_node(ck);
            let sc = add_val(
                &mut g,
                &format!("{lp}_sc"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, total_kv],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(q_gqa), Some(all_k)],
                vec![sc],
            ));
            sc
        } else {
            let sc_past = add_val(
                &mut g,
                &format!("{lp}_scp"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, kv_cap],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(q_gqa), Some(past_ks[l])],
                vec![sc_past],
            ));
            let sc_cur = add_val(
                &mut g,
                &format!("{lp}_scc"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, seq],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(q_gqa), Some(nk_t)],
                vec![sc_cur],
            ));
            let sc = add_val(
                &mut g,
                &format!("{lp}_scat"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, total_kv],
            );
            let mut cat_sc = Node::new(
                NodeId(0),
                "Concat",
                vec![Some(sc_past), Some(sc_cur)],
                vec![sc],
            );
            cat_sc.attributes.insert("axis".into(), Attribute::Int(3));
            g.insert_node(cat_sc);
            sc
        };

        let probs_gqa = if seq == 1 {
            let masked = add_val(
                &mut g,
                &format!("{lp}_smask"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP, total_kv],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(sc_cat), Some(attn_mask)],
                vec![masked],
            ));
            let pr = add_val(
                &mut g,
                &format!("{lp}_probs"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP, total_kv],
            );
            let mut sm = Node::new(NodeId(0), "Softmax", vec![Some(masked)], vec![pr]);
            sm.attributes.insert("axis".into(), Attribute::Int(3));
            g.insert_node(sm);
            pr
        } else {
            let sc_4d = add_val(
                &mut g,
                &format!("{lp}_s4d"),
                DataType::Float16,
                &[1, Q_HEADS, seq, total_kv],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(sc_cat)],
                vec![sc_4d],
            ));
            let masked = add_val(
                &mut g,
                &format!("{lp}_smask"),
                DataType::Float16,
                &[1, Q_HEADS, seq, total_kv],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(sc_4d), Some(attn_mask)],
                vec![masked],
            ));
            let pr4 = add_val(
                &mut g,
                &format!("{lp}_probs4"),
                DataType::Float16,
                &[1, Q_HEADS, seq, total_kv],
            );
            let mut sm = Node::new(NodeId(0), "Softmax", vec![Some(masked)], vec![pr4]);
            sm.attributes.insert("axis".into(), Attribute::Int(3));
            g.insert_node(sm);
            let prg = add_val(
                &mut g,
                &format!("{lp}_probsg"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, total_kv],
            );
            g.insert_node(Node::new(NodeId(0), "Reshape", vec![Some(pr4)], vec![prg]));
            prg
        };

        let ctx_gqa = if gqa_2matmul {
            let all_v = add_val(
                &mut g,
                &format!("{lp}_av"),
                DataType::Float16,
                &[1, KV_HEADS, total_kv, HEAD_DIM],
            );
            let mut cv = Node::new(
                NodeId(0),
                "Concat",
                vec![Some(past_vs[l]), Some(vt)],
                vec![all_v],
            );
            cv.attributes.insert("axis".into(), Attribute::Int(2));
            g.insert_node(cv);
            let ctx = add_val(
                &mut g,
                &format!("{lp}_ctxg"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(probs_gqa), Some(all_v)],
                vec![ctx],
            ));
            ctx
        } else {
            let p_past = add_val(
                &mut g,
                &format!("{lp}_pp"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, kv_cap],
            );
            let p_cur = add_val(
                &mut g,
                &format!("{lp}_pc"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, seq],
            );
            let mut sp_p = Node::new(
                NodeId(0),
                "Split",
                vec![Some(probs_gqa)],
                vec![p_past, p_cur],
            );
            sp_p.attributes.insert("axis".into(), Attribute::Int(3));
            g.insert_node(sp_p);
            let ctx_p = add_val(
                &mut g,
                &format!("{lp}_ctxp"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(p_past), Some(past_vs[l])],
                vec![ctx_p],
            ));
            let ctx_c = add_val(
                &mut g,
                &format!("{lp}_ctxc"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(p_cur), Some(vt)],
                vec![ctx_c],
            ));
            let ctx = add_val(
                &mut g,
                &format!("{lp}_ctxg"),
                DataType::Float16,
                &[1, KV_HEADS, GQA_GROUP * seq, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(ctx_p), Some(ctx_c)],
                vec![ctx],
            ));
            ctx
        };

        let ctx_flat16 = add_val(
            &mut g,
            &format!("{lp}_ctx16"),
            DataType::Float16,
            &[1, seq, HIDDEN],
        );
        if seq == 1 {
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(ctx_gqa)],
                vec![ctx_flat16],
            ));
        } else {
            let ctx_4d = add_val(
                &mut g,
                &format!("{lp}_ctx4"),
                DataType::Float16,
                &[1, Q_HEADS, seq, HEAD_DIM],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(ctx_gqa)],
                vec![ctx_4d],
            ));
            let ctx_t = add_val(
                &mut g,
                &format!("{lp}_ctxt"),
                DataType::Float16,
                &[1, seq, Q_HEADS, HEAD_DIM],
            );
            let mut trc = Node::new(NodeId(0), "Transpose", vec![Some(ctx_4d)], vec![ctx_t]);
            trc.attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
            g.insert_node(trc);
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(ctx_t)],
                vec![ctx_flat16],
            ));
        }
        let ctx_dq = if weight_only_fp16 {
            ctx_flat16
        } else if a8_mode == 2 {
            add_qdq_u8(
                &mut g,
                &format!("{lp}_ctx_qdq"),
                ctx_flat16,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_ctx")],
            )
        } else {
            add_qdq_u16(
                &mut g,
                &format!("{lp}_ctx_qdq"),
                ctx_flat16,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_ctx")],
            )
        };

        // 5. O-proj + Residual Add.
        let o_n = format!("blk.{l}.attn_output.weight");
        let o_out = add_fused_linear(
            &mut g,
            &[&o_n],
            &[HIDDEN],
            &[1.0],
            None,
            &format!("{lp}_o"),
            ctx_dq,
            HIDDEN,
            scales_map[&format!("{lp}_o")],
            a8_mode == 2,
        );
        let r1_raw = add_val(
            &mut g,
            &format!("{lp}_r1"),
            DataType::Float16,
            &[1, seq, HIDDEN],
        );
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(h), Some(o_out)],
            vec![r1_raw],
        ));
        let r1 = if weight_only_fp16 {
            r1_raw
        } else {
            add_qdq_u16(
                &mut g,
                &format!("{lp}_r1_qdq"),
                r1_raw,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_r1")],
            )
        };

        // 6. FFN RMSNorm + ONE fused GateUp `[1, seq, 896] @ [896, 9728]` -> u16 Split -> u16 SwiGLU -> down!
        let rn2_w = add_init(
            &mut g,
            &format!("{lp}_rn2_w"),
            DataType::Float16,
            vec![HIDDEN],
            f32_to_f16_bytes(&gguf.read_f32(&format!("blk.{l}.ffn_norm.weight"))),
        );
        let rn2_out = add_val(
            &mut g,
            &format!("{lp}_rn2"),
            DataType::Float16,
            &[1, seq, HIDDEN],
        );
        let mut rn2 = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(r1), Some(rn2_w)],
            vec![rn2_out],
        );
        rn2.attributes.insert("axis".into(), Attribute::Int(-1));
        rn2.attributes
            .insert("epsilon".into(), Attribute::Float(RMS_EPS));
        g.insert_node(rn2);
        let rn2_dq = if weight_only_fp16 {
            rn2_out
        } else if a8_mode >= 1 {
            add_qdq_u8(
                &mut g,
                &format!("{lp}_rn2_qdq"),
                rn2_out,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_rn2")],
            )
        } else {
            add_qdq_u16(
                &mut g,
                &format!("{lp}_rn2_qdq"),
                rn2_out,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_rn2")],
            )
        };

        let g_sc = scales_map[&format!("{lp}_g")];
        let u_sc = scales_map[&format!("{lp}_u")];
        let gu_sc = ActScale {
            scale: g_sc.scale.max(u_sc.scale),
            zp: 32768,
        };
        let gn = format!("blk.{l}.ffn_gate.weight");
        let un = format!("blk.{l}.ffn_up.weight");
        let gu_out = add_fused_linear(
            &mut g,
            &[&gn, &un],
            &[INTER, INTER],
            &[1.0, 1.0],
            None,
            &format!("{lp}_gu"),
            rn2_dq,
            HIDDEN,
            gu_sc,
            a8_mode >= 1,
        );
        let gate_raw = add_val(
            &mut g,
            &format!("{lp}_gsp"),
            DataType::Float16,
            &[1, seq, INTER],
        );
        let up_raw = add_val(
            &mut g,
            &format!("{lp}_usp"),
            DataType::Float16,
            &[1, seq, INTER],
        );
        let mut sp_gu = Node::new(
            NodeId(0),
            "Split",
            vec![Some(gu_out)],
            vec![gate_raw, up_raw],
        );
        sp_gu.attributes.insert("axis".into(), Attribute::Int(2));
        g.insert_node(sp_gu);

        let act_dq = if weight_only_fp16 {
            let silu = add_val(
                &mut g,
                &format!("{lp}_silu"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Silu",
                vec![Some(gate_raw)],
                vec![silu],
            ));
            let sw = add_val(
                &mut g,
                &format!("{lp}_sw"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(silu), Some(up_raw)],
                vec![sw],
            ));
            sw
        } else if a8_mode == 1 || a8_mode == 2 {
            let gate_q = add_qdq_u8(
                &mut g,
                &format!("{lp}_gq"),
                gate_raw,
                &[1, seq, INTER],
                gu_sc,
            );
            let up_q = add_qdq_u8(&mut g, &format!("{lp}_uq"), up_raw, &[1, seq, INTER], gu_sc);
            let sig = add_val(
                &mut g,
                &format!("{lp}_sig"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Sigmoid",
                vec![Some(gate_q)],
                vec![sig],
            ));
            let sig_q = add_qdq_u8(
                &mut g,
                &format!("{lp}_sigq"),
                sig,
                &[1, seq, INTER],
                ActScale {
                    scale: 1.0 / 65535.0,
                    zp: 0,
                },
            );
            let silu = add_val(
                &mut g,
                &format!("{lp}_silu"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(gate_q), Some(sig_q)],
                vec![silu],
            ));
            let silu_q = add_qdq_u8(
                &mut g,
                &format!("{lp}_siluq"),
                silu,
                &[1, seq, INTER],
                gu_sc,
            );
            let sw = add_val(
                &mut g,
                &format!("{lp}_sw"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(silu_q), Some(up_q)],
                vec![sw],
            ));
            add_qdq_u8(
                &mut g,
                &format!("{lp}_actq"),
                sw,
                &[1, seq, INTER],
                scales_map[&format!("{lp}_act")],
            )
        } else {
            // `a8_mode == 0` or `a8_mode == 3`: keep SwiGLU & down_proj in full 16-bit `UFIXED_POINT_16`!
            let gate_q = add_qdq_u16(
                &mut g,
                &format!("{lp}_gq"),
                gate_raw,
                &[1, seq, INTER],
                gu_sc,
            );
            let up_q = add_qdq_u16(&mut g, &format!("{lp}_uq"), up_raw, &[1, seq, INTER], gu_sc);
            let sig = add_val(
                &mut g,
                &format!("{lp}_sig"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Sigmoid",
                vec![Some(gate_q)],
                vec![sig],
            ));
            let sig_q = add_qdq_u16(
                &mut g,
                &format!("{lp}_sigq"),
                sig,
                &[1, seq, INTER],
                ActScale {
                    scale: 1.0 / 65535.0,
                    zp: 0,
                },
            );
            let silu = add_val(
                &mut g,
                &format!("{lp}_silu"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(gate_q), Some(sig_q)],
                vec![silu],
            ));
            let silu_q = add_qdq_u16(
                &mut g,
                &format!("{lp}_siluq"),
                silu,
                &[1, seq, INTER],
                gu_sc,
            );
            let sw = add_val(
                &mut g,
                &format!("{lp}_sw"),
                DataType::Float16,
                &[1, seq, INTER],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(silu_q), Some(up_q)],
                vec![sw],
            ));
            add_qdq_u16(
                &mut g,
                &format!("{lp}_actq"),
                sw,
                &[1, seq, INTER],
                scales_map[&format!("{lp}_act")],
            )
        };

        let dn = format!("blk.{l}.ffn_down.weight");
        let down_out = add_fused_linear(
            &mut g,
            &[&dn],
            &[HIDDEN],
            &[1.0],
            None,
            &format!("{lp}_down"),
            act_dq,
            INTER,
            scales_map[&format!("{lp}_d")],
            a8_mode == 1 || a8_mode == 2,
        );
        let r2_raw = add_val(
            &mut g,
            &format!("{lp}_r2"),
            DataType::Float16,
            &[1, seq, HIDDEN],
        );
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(r1), Some(down_out)],
            vec![r2_raw],
        ));
        h = if weight_only_fp16 {
            r2_raw
        } else {
            add_qdq_u16(
                &mut g,
                &format!("{lp}_r2_qdq"),
                r2_raw,
                &[1, seq, HIDDEN],
                scales_map[&format!("{lp}_r2")],
            )
        };
    }

    let fn_w = add_init(
        &mut g,
        "final_rn_w",
        DataType::Float16,
        vec![HIDDEN],
        f32_to_f16_bytes(&gguf.read_f32("output_norm.weight")),
    );
    let hidden_out = add_val(&mut g, "hidden_out", DataType::Float16, &[1, seq, HIDDEN]);
    let mut final_rn = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(h), Some(fn_w)],
        vec![hidden_out],
    );
    final_rn
        .attributes
        .insert("axis".into(), Attribute::Int(-1));
    final_rn
        .attributes
        .insert("epsilon".into(), Attribute::Float(RMS_EPS));
    g.insert_node(final_rn);

    let new_k_all = add_val(
        &mut g,
        "new_k_all",
        DataType::Float16,
        &[N_LAYERS, KV_HEADS, seq, HEAD_DIM],
    );
    let mut cat_nk = Node::new(
        NodeId(0),
        "Concat",
        new_ks.into_iter().map(Some).collect(),
        vec![new_k_all],
    );
    cat_nk.attributes.insert("axis".into(), Attribute::Int(0));
    g.insert_node(cat_nk);
    let new_v_all = add_val(
        &mut g,
        "new_v_all",
        DataType::Float16,
        &[N_LAYERS, KV_HEADS, seq, HEAD_DIM],
    );
    let mut cat_nv = Node::new(
        NodeId(0),
        "Concat",
        new_vs.into_iter().map(Some).collect(),
        vec![new_v_all],
    );
    cat_nv.attributes.insert("axis".into(), Attribute::Int(0));
    g.insert_node(cat_nv);

    g.set_inputs(vec![hidden_in, rope_mat, attn_mask, past_k_all, past_v_all]);
    g.set_outputs(vec![hidden_out, new_k_all, new_v_all]);
    g
}

#[test]
#[ignore = "requires Snapdragon X Elite QnnHtp.dll and local Qwen2.5-0.5B-Instruct GGUF"]
fn htp_real_hardware_qwen25_05b_fused_fast_benchmark() {
    let qnn_dir = std::env::var_os("QNN_TEST_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(r"C:\Users\manfr\work\qnn-env\Lib\site-packages\onnxruntime_qnn")
        });
    let gguf_path =
        PathBuf::from(r"C:\Users\manfr\work\models\qwen2.5-0.5b\qwen2.5-0.5b-instruct-q4_0.gguf");
    let scales_path =
        PathBuf::from(r"C:\Users\manfr\work\models\qwen2.5-0.5b-npu\qwen25_05b_act_scales.json");
    if !gguf_path.is_file() || !scales_path.is_file() {
        return;
    }

    let kv_cap: usize = std::env::var("QNN_BENCH_KV_CAP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let gqa_2matmul = std::env::var("QNN_BENCH_GQA2").as_deref() != Ok("0");
    let ar64_fp16 = std::env::var("QNN_BENCH_AR64_FP16").as_deref() != Ok("0");
    let a8_mode: u8 = std::env::var("QNN_BENCH_A8")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let gguf = GgufModel::load(&gguf_path);
    let scales_map = load_act_scales(&scales_path);
    let (_, emb_q4_0) = gguf.tensor_bytes("token_embd.weight");

    let cfg = QnnConfig::htp().with_library_dir(&qnn_dir).with_htp(|h| {
        h.performance_mode = HtpPerformanceMode::Burst;
        h.optimization_level = 3;
        h.precision = if std::env::var("QNN_BENCH_PREC").as_deref() == Ok("fp16") {
            HtpPrecision::Float16
        } else {
            HtpPrecision::Default
        };
        h.weight_sharing_enabled = true;
        h.vtcm_size_mb = std::env::var("QNN_BENCH_VTCM")
            .ok()
            .and_then(|s| s.parse().ok())
            .or(Some(8));
        h.num_hvx_threads = std::env::var("QNN_BENCH_HVX")
            .ok()
            .and_then(|s| s.parse().ok());
        h.enable_dlbc = std::env::var("QNN_BENCH_DLBC").as_deref() != Ok("0");
        h.rpc_control_latency_us = 100;
        h.rpc_polling_time_us = 9999;
    });
    let runtime = QnnRuntime::new(cfg).expect("init HTP");
    let shared = QnnSharedContext::new(Arc::clone(&runtime)).expect("create shared ctx");

    let g_ar64 = build_qwen25_fused_body_graph(
        &gguf,
        &scales_map,
        64,
        kv_cap,
        ar64_fp16,
        gqa_2matmul,
        a8_mode,
    );
    let g_ar1 =
        build_qwen25_fused_body_graph(&gguf, &scales_map, 1, kv_cap, false, gqa_2matmul, a8_mode);
    println!(
        "=== Fused QKV+GateUp+MatRoPE Qwen2.5-0.5B (kv_cap={kv_cap}, gqa2={gqa_2matmul}, ar64_fp16={ar64_fp16}, a8={a8_mode}) ==="
    );
    println!(
        "Graphs: AR-64={} nodes, AR-1={} nodes",
        g_ar64.num_nodes(),
        g_ar1.num_nodes()
    );

    let t_comp = Instant::now();
    let p64 = partition_graph(&shared, &g_ar64, None, false).expect("part ar64");
    assert_eq!(p64.len(), 1);
    let k_ar64 = compile_partition(&shared, &g_ar64, None, &p64[0], "qwen25_fused_ar64".into())
        .expect("comp ar64");
    let p1 = partition_graph(&shared, &g_ar1, None, false).expect("part ar1");
    assert_eq!(p1.len(), 1);
    let k_ar1 = compile_partition(&shared, &g_ar1, None, &p1[0], "qwen25_fused_ar1".into())
        .expect("comp ar1");

    let bin = shared.serialize_binary().expect("serialize shared .bin");
    println!(
        "Compiled & serialized ONE shared .bin in {:.2}s | .bin = {:.2} MiB | stats = {:?}",
        t_comp.elapsed().as_secs_f64(),
        bin.len() as f64 / (1024.0 * 1024.0),
        shared.stats()
    );

    let t_reload = Instant::now();
    let reloaded = QnnSharedContext::from_binary(Arc::clone(&runtime), &bin).expect("reload .bin");
    let run_ar64 = onnx_runtime_ep_qnn::QnnCompiledGraphKernel::new(
        Arc::clone(&reloaded),
        "qwen25_fused_ar64".into(),
        k_ar64.input_specs().to_vec(),
        k_ar64.output_specs().to_vec(),
    )
    .unwrap();
    let run_ar1 = onnx_runtime_ep_qnn::QnnCompiledGraphKernel::new(
        Arc::clone(&reloaded),
        "qwen25_fused_ar1".into(),
        k_ar1.input_specs().to_vec(),
        k_ar1.output_specs().to_vec(),
    )
    .unwrap();
    drop(k_ar64);
    drop(k_ar1);
    drop(shared);
    println!(
        "Reloaded .bin in {:.1} ms",
        t_reload.elapsed().as_secs_f64() * 1e3
    );

    let find_tok = |s: &str| gguf.vocab.iter().position(|t| t == s).unwrap_or(0);
    let im_start = find_tok("<|im_start|>");
    let im_end = find_tok("<|im_end|>");
    let prompt_tokens: Vec<usize> = vec![
        im_start,
        find_tok("system"),
        find_tok("Ċ"),
        find_tok("You"),
        find_tok("Ġare"),
        find_tok("Ġa"),
        find_tok("Ġhelpful"),
        find_tok("Ġassistant"),
        find_tok("."),
        im_end,
        find_tok("Ċ"),
        im_start,
        find_tok("user"),
        find_tok("Ċ"),
        find_tok("What"),
        find_tok("Ġis"),
        find_tok("Ġthe"),
        find_tok("Ġcapital"),
        find_tok("Ġof"),
        find_tok("ĠFrance"),
        find_tok("?"),
        find_tok("ĠAnswer"),
        find_tok("Ġin"),
        find_tok("Ġtwo"),
        find_tok("Ġshort"),
        find_tok("Ġsentences"),
        find_tok("."),
        im_end,
        find_tok("Ċ"),
        im_start,
        find_tok("assistant"),
        find_tok("Ċ"),
    ];
    let prompt_len = prompt_tokens.len();

    let kv_layer_bytes = KV_HEADS * kv_cap * HEAD_DIM * 2;
    let mut past_k = vec![0u8; N_LAYERS * kv_layer_bytes];
    let mut past_v = vec![0u8; N_LAYERS * kv_layer_bytes];
    let neg_inf = half::f16::from_f32(-65504.0).to_le_bytes();
    let zero_f16 = half::f16::from_f32(0.0).to_le_bytes();

    let mut hidden_64 = vec![0u8; 64 * HIDDEN * 2];
    let mut rope_64 = vec![0u8; 64 * HEAD_DIM * HEAD_DIM * 2];
    let mut mask_64 = vec![0u8; 64 * (kv_cap + 64) * 2];
    let mut out_64 = vec![0u8; 64 * HIDDEN * 2];
    let mut nk_64 = vec![0u8; N_LAYERS * KV_HEADS * 64 * HEAD_DIM * 2];
    let mut nv_64 = vec![0u8; N_LAYERS * KV_HEADS * 64 * HEAD_DIM * 2];

    let mut emb_tmp = vec![0.0f32; HIDDEN];
    for (t, &tok) in prompt_tokens.iter().enumerate() {
        gguf.embed_token_f32(tok, &mut emb_tmp);
        for (j, &v) in emb_tmp.iter().enumerate() {
            hidden_64[(t * HIDDEN + j) * 2..][..2]
                .copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
    }
    fill_rope_mat_f16(0, 64, &mut rope_64);
    for r in 0..64 {
        for c in 0..(kv_cap + 64) {
            let val = if c >= kv_cap && (c - kv_cap) <= r {
                zero_f16
            } else {
                neg_inf
            };
            mask_64[(r * (kv_cap + 64) + c) * 2..][..2].copy_from_slice(&val);
        }
    }

    for _ in 0..3 {
        run_ar64
            .execute_raw(
                &[&hidden_64, &rope_64, &mask_64, &past_k, &past_v],
                &mut [&mut out_64, &mut nk_64, &mut nv_64],
            )
            .unwrap();
    }
    let t_pf = Instant::now();
    for _ in 0..5 {
        run_ar64
            .execute_raw(
                &[&hidden_64, &rope_64, &mask_64, &past_k, &past_v],
                &mut [&mut out_64, &mut nk_64, &mut nv_64],
            )
            .unwrap();
    }
    let ar64_ms = t_pf.elapsed().as_secs_f64() * 1e3 / 5.0;
    let ar64_tok_s = 64.0 / (ar64_ms / 1e3);

    // Copy prompt KV into cache.
    let head_row_bytes = HEAD_DIM * 2;
    let layer_nk_64 = KV_HEADS * 64 * head_row_bytes;
    for l in 0..N_LAYERS {
        let l_dst = l * kv_layer_bytes;
        let l_src = l * layer_nk_64;
        for h_idx in 0..KV_HEADS {
            let src_v = l_src + h_idx * 64 * head_row_bytes;
            let dst_v = l_dst + h_idx * kv_cap * head_row_bytes;
            past_v[dst_v..dst_v + prompt_len * head_row_bytes]
                .copy_from_slice(&nv_64[src_v..src_v + prompt_len * head_row_bytes]);
            for t in 0..prompt_len {
                let src_kt = l_src + (h_idx * 64 + t) * head_row_bytes;
                for d in 0..HEAD_DIM {
                    let dst = l_dst + ((h_idx * HEAD_DIM + d) * kv_cap + t) * 2;
                    let src = src_kt + d * 2;
                    past_k[dst..dst + 2].copy_from_slice(&nk_64[src..src + 2]);
                }
            }
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(12);
    let lm_head = FastLmHead::new(emb_q4_0, false, n_threads);
    let last_h_sl = &out_64[(prompt_len - 1) * HIDDEN * 2..prompt_len * HIDDEN * 2];
    let mut last_h = vec![0.0f32; HIDDEN];
    for i in 0..HIDDEN {
        last_h[i] = half::f16::from_le_bytes([last_h_sl[i * 2], last_h_sl[i * 2 + 1]]).to_f32();
    }
    for _ in 0..3 {
        let _ = lm_head.argmax(&last_h);
    }
    let (first_tok, _) = lm_head.argmax(&last_h);

    let mut hidden_1 = vec![0u8; HIDDEN * 2];
    let mut rope_1 = vec![0u8; HEAD_DIM * HEAD_DIM * 2];
    let mut mask_1 = vec![0u8; (kv_cap + 1) * 2];
    let mut out_1 = vec![0u8; HIDDEN * 2];
    let mut nk_1 = vec![0u8; N_LAYERS * KV_HEADS * HEAD_DIM * 2];
    let mut nv_1 = vec![0u8; N_LAYERS * KV_HEADS * HEAD_DIM * 2];

    fill_rope_mat_f16(prompt_len, 1, &mut rope_1);
    for c in 0..(kv_cap + 1) {
        let val = if c < prompt_len || c == kv_cap {
            zero_f16
        } else {
            neg_inf
        };
        mask_1[c * 2..c * 2 + 2].copy_from_slice(&val);
    }
    for _ in 0..5 {
        run_ar1
            .execute_raw(
                &[&hidden_1, &rope_1, &mask_1, &past_k, &past_v],
                &mut [&mut out_1, &mut nk_1, &mut nv_1],
            )
            .unwrap();
    }

    let gen_steps = 64usize;
    let mut generated = vec![first_tok];
    let mut cur_tok = first_tok;
    let mut emb_ms = 0.0f64;
    let mut npu_ms = 0.0f64;
    let mut kv_ms = 0.0f64;
    let mut lm_ms = 0.0f64;
    let layer_nk_1 = KV_HEADS * head_row_bytes;

    let t_all = Instant::now();
    for step in 0..gen_steps {
        let pos = prompt_len + step;
        let t0 = Instant::now();
        gguf.embed_token_f32(cur_tok, &mut emb_tmp);
        for (j, &v) in emb_tmp.iter().enumerate() {
            hidden_1[j * 2..j * 2 + 2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        fill_rope_mat_f16(pos, 1, &mut rope_1);
        for c in 0..(kv_cap + 1) {
            let val = if c < pos || c == kv_cap {
                zero_f16
            } else {
                neg_inf
            };
            mask_1[c * 2..c * 2 + 2].copy_from_slice(&val);
        }
        emb_ms += t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        run_ar1
            .execute_raw(
                &[&hidden_1, &rope_1, &mask_1, &past_k, &past_v],
                &mut [&mut out_1, &mut nk_1, &mut nv_1],
            )
            .unwrap();
        npu_ms += t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        if pos < kv_cap {
            for l in 0..N_LAYERS {
                let l_dst = l * kv_layer_bytes;
                let l_src = l * layer_nk_1;
                for h_idx in 0..KV_HEADS {
                    let src_off = l_src + h_idx * head_row_bytes;
                    let dst_v = l_dst + (h_idx * kv_cap + pos) * head_row_bytes;
                    past_v[dst_v..dst_v + head_row_bytes]
                        .copy_from_slice(&nv_1[src_off..src_off + head_row_bytes]);
                    for d in 0..HEAD_DIM {
                        let dst_k = l_dst + ((h_idx * HEAD_DIM + d) * kv_cap + pos) * 2;
                        past_k[dst_k..dst_k + 2]
                            .copy_from_slice(&nk_1[src_off + d * 2..src_off + d * 2 + 2]);
                    }
                }
            }
        }
        kv_ms += t2.elapsed().as_secs_f64() * 1e3;

        let t3 = Instant::now();
        for i in 0..HIDDEN {
            last_h[i] = half::f16::from_le_bytes([out_1[i * 2], out_1[i * 2 + 1]]).to_f32();
        }
        let (next_tok, _) = lm_head.argmax(&last_h);
        lm_ms += t3.elapsed().as_secs_f64() * 1e3;

        generated.push(next_tok);
        cur_tok = next_tok;
    }

    let avg_ms = t_all.elapsed().as_secs_f64() * 1e3 / gen_steps as f64;
    let tok_s = 1000.0 / avg_ms;
    let total_mib = (bin.len() + lm_head.weight_bytes()) as f64 / (1024.0 * 1024.0);
    println!(
        "\n=== FUSED RESULTS (kv_cap={kv_cap}, gqa2={gqa_2matmul}, {n_threads} CPU threads) ==="
    );
    println!(
        "Decode:  {tok_s:.1} tok/s ({avg_ms:.3} ms/tok) [emb={:.3} ms | npu_24L={:.3} ms | kv_upd={:.3} ms | lm_head={:.3} ms]",
        emb_ms / gen_steps as f64,
        npu_ms / gen_steps as f64,
        kv_ms / gen_steps as f64,
        lm_ms / gen_steps as f64,
    );
    println!(
        "Prefill: {ar64_tok_s:.1} tok/s ({ar64_ms:.2} ms for AR-64) vs Foundry Local 1838 tok/s"
    );
    println!(
        "Footprint: {:.1} MiB (.bin={:.1} MiB + CPU emb/lm_head={:.1} MiB) vs Foundry Local 442 MiB",
        total_mib,
        bin.len() as f64 / (1024.0 * 1024.0),
        lm_head.weight_bytes() as f64 / (1024.0 * 1024.0),
    );
    println!(
        "Generated ({} tokens): {:?}",
        generated.len(),
        gguf.decode_tokens(&generated)
    );
}
