//! Pure-Rust, standards-compliant ISO-BMFF (`.mp4`) muxer and visual frame encoder.
//!
//! Video frames are encoded as spec-compliant H.264 Baseline Profile (`avc1`,
//! `profile_idc = 66`) IDR frames using ITU-T H.264 §7.3.5 `I_PCM` macroblocks
//! (YUV 4:2:0 planar), which decode natively in browsers, QuickTime, VLC, and
//! FFmpeg with zero external binaries or native codec dependencies.
//!
//! Optional stereo/mono PCM audio (such as 48 kHz stereo from a sound VAE) is
//! muxed into a companion ISO-BMFF `twos` (big-endian signed 16-bit PCM) track
//! alongside the video track so players can play synchronized video + audio
//! directly from the single `.mp4` byte stream.

use std::io::Cursor;

use anyhow::{Context, ensure};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use nxrt_metadata::PixelValueRange;

/// Decoded sequence of RGB8 video frames with uniform spatial dimensions.
#[derive(Debug, Clone)]
pub struct RgbFrameSequence {
    pub width: u32,
    pub height: u32,
    /// Each entry is row-major RGB8 bytes of length `width * height * 3`.
    pub frames: Vec<Vec<u8>>,
}

/// Interleaved PCM audio to mux alongside video.
#[derive(Debug, Clone)]
pub struct AudioTrackInput<'a> {
    /// Interleaved signed 16-bit PCM samples (`[L0, R0, L1, R1, ...]`).
    pub pcm_i16: &'a [i16],
    pub sample_rate_hz: u32,
    pub channels: u16,
}

/// Convert raw floating-point pixel tensor values into an RGB8 frame sequence.
///
/// Accepts standard visual tensor layouts:
/// - `[B, 3, T, H, W]` (5D video)
/// - `[B, 3, H, W]` (4D image)
/// - `[3, T, H, W]` (unbatched 4D video when dim 0 == 3 and dim 1 != 3 or T > 1)
/// - `[T, 3, H, W]` (4D frame-major video)
/// - `[3, H, W]` (3D image)
///
/// Only batch index 0 is extracted when `B >= 1`.
pub fn extract_rgb_frames(
    values: &[f32],
    shape: &[i64],
    value_range: PixelValueRange,
) -> anyhow::Result<RgbFrameSequence> {
    let dims: Vec<usize> = shape
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .with_context(|| format!("visual output has negative dimension {d} in {shape:?}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    enum Layout {
        /// `[B, C=3, T, H, W]`
        Bcthw { t: usize, h: usize, w: usize },
        /// `[B, T, C=3, H, W]`
        Btchw { t: usize, h: usize, w: usize },
        /// `[T, C=3, H, W]` (also covers `[1, 3, H, W]` still images)
        Tchw { t: usize, h: usize, w: usize },
        /// `[C=3, H, W]`
        Chw { h: usize, w: usize },
    }

    let layout = match dims.as_slice() {
        [b, 3, t, h, w] if *b >= 1 && *t >= 1 && *h >= 1 && *w >= 1 => Layout::Bcthw {
            t: *t,
            h: *h,
            w: *w,
        },
        [b, t, 3, h, w] if *b >= 1 && *t >= 1 && *h >= 1 && *w >= 1 => Layout::Btchw {
            t: *t,
            h: *h,
            w: *w,
        },
        [t, 3, h, w] if *t >= 1 && *h >= 1 && *w >= 1 => Layout::Tchw {
            t: *t,
            h: *h,
            w: *w,
        },
        [3, h, w] if *h >= 1 && *w >= 1 => Layout::Chw { h: *h, w: *w },
        _ => anyhow::bail!(
            "unsupported visual output shape {shape:?}; expected [B,3,T,H,W], [B,T,3,H,W], [T,3,H,W], or [3,H,W] with RGB channels"
        ),
    };

    let (t, h, w) = match layout {
        Layout::Bcthw { t, h, w } | Layout::Btchw { t, h, w } | Layout::Tchw { t, h, w } => {
            (t, h, w)
        }
        Layout::Chw { h, w } => (1, h, w),
    };
    let width = u32::try_from(w).context("visual width exceeds u32")?;
    let height = u32::try_from(h).context("visual height exceeds u32")?;
    let plane = h.checked_mul(w).context("visual pixel count overflow")?;

    let total_expected = match layout {
        Layout::Bcthw { t, .. } | Layout::Btchw { t, .. } | Layout::Tchw { t, .. } => 3usize
            .checked_mul(t)
            .and_then(|n| n.checked_mul(plane))
            .context("visual tensor element count overflow")?,
        Layout::Chw { .. } => 3usize
            .checked_mul(plane)
            .context("visual tensor element count overflow")?,
    };
    if values.len() < total_expected {
        anyhow::bail!(
            "visual output tensor truncated: len={} < expected {total_expected} for shape={shape:?}",
            values.len()
        );
    }
    if let Some(&bad) = values[..total_expected].iter().find(|v| !v.is_finite()) {
        anyhow::bail!("visual output contains non-finite pixel value {bad}");
    }

    let (mul, add) = match value_range {
        PixelValueRange::ZeroToOne => (255.0_f32, 0.0_f32),
        PixelValueRange::NegativeOneToOne => (127.5_f32, 127.5_f32),
        PixelValueRange::ZeroTo255 => (1.0_f32, 0.0_f32),
    };
    let to_u8 = |sample: f32| -> u8 { (sample * mul + add).round().clamp(0.0, 255.0) as u8 };

    let mut frames = Vec::with_capacity(t);
    for frame_idx in 0..t {
        let mut rgb = vec![0u8; plane * 3];
        let (r_base, g_base, b_base) = match layout {
            Layout::Bcthw { t, .. } => (
                frame_idx * plane,
                (t + frame_idx) * plane,
                (2 * t + frame_idx) * plane,
            ),
            Layout::Btchw { .. } | Layout::Tchw { .. } => (
                (frame_idx * 3) * plane,
                (frame_idx * 3 + 1) * plane,
                (frame_idx * 3 + 2) * plane,
            ),
            Layout::Chw { .. } => (0, plane, 2 * plane),
        };
        let r_plane = &values[r_base..r_base + plane];
        let g_plane = &values[g_base..g_base + plane];
        let b_plane = &values[b_base..b_base + plane];
        for (dst, ((&r, &g), &b)) in rgb
            .chunks_exact_mut(3)
            .zip(r_plane.iter().zip(g_plane.iter()).zip(b_plane.iter()))
        {
            dst[0] = to_u8(r);
            dst[1] = to_u8(g);
            dst[2] = to_u8(b);
        }
        frames.push(rgb);
    }

    Ok(RgbFrameSequence {
        width,
        height,
        frames,
    })
}

/// Encode one RGB8 frame to PNG or JPEG bytes.
pub fn encode_rgb_image(
    width: u32,
    height: u32,
    rgb: &[u8],
    format: ImageFormat,
) -> anyhow::Result<Vec<u8>> {
    let expected = rgb_frame_bytes(width, height)?;
    ensure!(
        rgb.len() == expected,
        "RGB frame {width}x{height} has {} bytes, expected {expected}; supply one complete RGB8 frame",
        rgb.len()
    );
    let img = RgbImage::from_raw(width, height, rgb.to_vec())
        .context("validated RGB8 storage cannot represent the requested frame dimensions")?;
    write_rgb_image(img, format).with_context(|| format!("failed to encode {format:?} image"))
}

/// Encode a single RGB tensor as PNG, checking its declared pixel range before
/// quantization. A small relative tolerance admits numerical overshoot.
pub fn encode_rgb_tensor_png(
    values: &[f32],
    shape: &[i64],
    value_range: PixelValueRange,
) -> anyhow::Result<Vec<u8>> {
    const RANGE_RELATIVE_EPSILON: f32 = 1.0e-5;
    let (minimum, maximum) = values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), value| {
            (min.min(*value), max.max(*value))
        });
    let (range_minimum, range_maximum): (f32, f32) = match value_range {
        PixelValueRange::ZeroToOne => (0.0, 1.0),
        PixelValueRange::NegativeOneToOne => (-1.0, 1.0),
        PixelValueRange::ZeroTo255 => (0.0, 255.0),
    };
    let tolerance = RANGE_RELATIVE_EPSILON * (range_maximum - range_minimum).abs().max(1.0);
    ensure!(
        minimum.is_finite()
            && maximum.is_finite()
            && minimum >= range_minimum - tolerance
            && maximum <= range_maximum + tolerance,
        "image output violates declared {value_range:?} pixel range: [{minimum}, {maximum}]"
    );
    let (height, width, channel_first) = match shape {
        [1, 3, height, width] | [1, 3, 1, height, width] => (*height, *width, true),
        [1, height, width, 3] | [1, 1, height, width, 3] => (*height, *width, false),
        _ => anyhow::bail!(
            "image output must contain one RGB image in NCHW, NTHWC, or NCTHW layout, got {shape:?}"
        ),
    };
    let width = u32::try_from(width).context("generated image width is outside u32")?;
    let height = u32::try_from(height).context("generated image height is outside u32")?;
    let expected = rgb_frame_bytes(width, height)?;
    ensure!(
        values.len() == expected,
        "image output has {} values, expected {expected}; check the declared RGB layout",
        values.len()
    );
    let plane = expected / 3;
    let mut rgb = RgbImage::new(width, height);
    for (offset, pixel) in rgb.pixels_mut().enumerate() {
        let samples = if channel_first {
            [
                values[offset],
                values[plane + offset],
                values[2 * plane + offset],
            ]
        } else {
            let offset = offset * 3;
            [values[offset], values[offset + 1], values[offset + 2]]
        };
        *pixel = Rgb(samples.map(|value| {
            let normalized = match value_range {
                PixelValueRange::ZeroToOne => value,
                PixelValueRange::NegativeOneToOne => (value + 1.0) * 0.5,
                PixelValueRange::ZeroTo255 => value / 255.0,
            };
            (normalized.clamp(0.0, 1.0) * 255.0).round() as u8
        }));
    }
    write_rgb_image(rgb, ImageFormat::Png).context("failed to encode PNG")
}

fn rgb_frame_bytes(width: u32, height: u32) -> anyhow::Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .with_context(|| format!("RGB frame {width}x{height} exceeds the addressable byte count; reduce the frame dimensions"))
}

fn write_rgb_image(image: RgbImage, format: ImageFormat) -> image::ImageResult<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image).write_to(&mut out, format)?;
    Ok(out.into_inner())
}

/// Convert float32 waveform (`[B, C, N]`, `[C, N]`, or `[N]`) in `[-1, 1]` to
/// interleaved signed 16-bit PCM samples plus resolved channel count.
pub fn float_audio_to_interleaved_i16(
    values: &[f32],
    shape: &[i64],
    declared_channels: Option<u16>,
) -> anyhow::Result<(Vec<i16>, u16)> {
    let dims: Vec<usize> = shape
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .with_context(|| format!("audio output has negative dimension {d} in {shape:?}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let (channels, frames) = match dims.as_slice() {
        [b, c, n] if *b >= 1 && *c >= 1 => (*c, *n),
        [c, n] if *c >= 1 && *c <= 8 => (*c, *n),
        [n] => (usize::from(declared_channels.unwrap_or(1)), *n),
        _ => anyhow::bail!(
            "unsupported audio waveform shape {shape:?}; expected [B, C, N], [C, N], or [N]"
        ),
    };
    let ch = u16::try_from(channels).context("audio channel count exceeds u16")?;
    let mut pcm = Vec::with_capacity(frames * channels);
    let quantize =
        |sample: f32| crate::audio::quantize_pcm16(if sample.is_finite() { sample } else { 0.0 });
    if dims.len() == 1 {
        pcm.extend(values.iter().copied().take(frames).map(quantize));
    } else {
        // Planar `[C, N]` (taking batch 0 if `[B, C, N]`) -> interleaved `[N, C]`
        for t in 0..frames {
            for c in 0..channels {
                let sample = values.get(c * frames + t).copied().unwrap_or(0.0);
                pcm.push(quantize(sample));
            }
        }
    }
    Ok((pcm, ch))
}

/// Compute the minimum ITU-T H.264 Baseline `level_idc` whose macroblock frame
/// size, macroblock rate, and max bitrate fit an all-`I_PCM` stream of `(width, height, fps)`.
fn select_h264_level_idc(width: u32, height: u32, fps: f64) -> anyhow::Result<u8> {
    let mb_w = u64::from(width.div_ceil(16));
    let mb_h = u64::from(height.div_ceil(16));
    let mb_fs = mb_w.saturating_mul(mb_h);
    let mb_ps = (mb_fs as f64 * fps).ceil() as u64;
    // I_PCM uses 384 bytes (3072 bits) per 16x16 YUV420 macroblock plus ~4% header/EPB headroom.
    let bitrate_kbps = ((mb_fs as f64 * 3200.0 * fps) / 1000.0).ceil() as u64;
    // (level_idc, max_mbs_per_sec, max_frame_mbs, max_bitrate_kbps) from ITU-T H.264 Table A-1.
    const LEVELS: &[(u8, u64, u64, u64)] = &[
        (30, 40_500, 1_620, 10_000),
        (31, 108_000, 3_600, 14_000),
        (32, 216_000, 5_120, 20_000),
        (40, 245_760, 8_192, 20_000),
        (41, 245_760, 8_192, 50_000),
        (42, 522_240, 8_704, 50_000),
        (50, 589_824, 22_080, 135_000),
        (51, 983_040, 36_864, 240_000),
        (52, 2_073_600, 36_864, 240_000),
        (60, 4_177_920, 139_264, 240_000),
        (61, 8_355_840, 139_264, 480_000),
        (62, 16_711_680, 139_264, 800_000),
    ];
    for &(idc, max_mbps, max_fs, max_kbps) in LEVELS {
        if mb_ps <= max_mbps && mb_fs <= max_fs && bitrate_kbps <= max_kbps {
            return Ok(idc);
        }
    }
    anyhow::bail!(
        "video geometry {width}x{height} @ {fps:.3} fps (~{bitrate_kbps} kbps I_PCM) exceeds ITU-T H.264 Level 6.2 limits (800000 kbps); reduce resolution or frame rate"
    )
}

/// Mux an RGB8 frame sequence and optional PCM audio track into a playable
/// ISO-BMFF `.mp4` container (`avc1` H.264 Baseline `I_PCM` + optional `twos` PCM).
pub fn mux_mp4(
    sequence: &RgbFrameSequence,
    fps: f32,
    audio: Option<AudioTrackInput<'_>>,
) -> anyhow::Result<Vec<u8>> {
    anyhow::ensure!(
        !sequence.frames.is_empty(),
        "cannot mux an MP4 with zero video frames"
    );
    anyhow::ensure!(
        fps.is_finite() && (0.1..=240.0).contains(&fps),
        "MP4 frame rate {fps} is outside supported range [0.1, 240.0] fps"
    );
    // Exact rational timescale: (fps * 1000) ticks/sec with 1000 ticks/frame preserves
    // fractional frame rates such as 12.5 or 23.976 fps without integer rounding drift.
    let video_timescale: u32 = ((f64::from(fps) * 1000.0).round() as u32).max(100);
    let frame_duration: u32 = 1000;
    let effective_fps = f64::from(video_timescale) / f64::from(frame_duration);
    let movie_timescale: u32 = 1000;
    let frame_count = sequence.frames.len() as u32;
    let video_duration_media = frame_count.saturating_mul(frame_duration);
    let movie_duration_ms = ((frame_count as f64 / effective_fps) * 1000.0).round() as u32;

    let level_idc = select_h264_level_idc(sequence.width, sequence.height, effective_fps)?;
    let sps = encode_sps(sequence.width, sequence.height, level_idc);
    let pps = encode_pps();
    let avcc = build_avcc(&sps, &pps);

    // Encode each frame as an AVCC length-prefixed IDR NAL unit using H.264 I_PCM macroblocks.
    let mut video_samples: Vec<Vec<u8>> = Vec::with_capacity(sequence.frames.len());
    for (idx, frame_rgb) in sequence.frames.iter().enumerate() {
        let idr_nal = encode_idr_ipcm_frame(frame_rgb, sequence.width, sequence.height, idx as u32);
        let mut avcc_sample = Vec::with_capacity(4 + idr_nal.len());
        avcc_sample.extend_from_slice(&(idr_nal.len() as u32).to_be_bytes());
        avcc_sample.extend_from_slice(&idr_nal);
        video_samples.push(avcc_sample);
    }

    // Prepare optional audio PCM payload (big-endian signed 16-bit for ISO-BMFF `twos`).
    let audio_bytes: Option<(Vec<u8>, u32, u16, u32)> = match audio {
        Some(track) if !track.pcm_i16.is_empty() && track.channels > 0 => {
            anyhow::ensure!(
                (1..=65_535).contains(&track.sample_rate_hz),
                "MP4 audio sample_rate_hz {} cannot be represented in an ISO-BMFF 16.16 `twos` sample entry (supported range: 1..=65535 Hz)",
                track.sample_rate_hz
            );
            let sample_frames = (track.pcm_i16.len() / usize::from(track.channels)) as u32;
            if sample_frames == 0 {
                None
            } else {
                let mut be = Vec::with_capacity(track.pcm_i16.len() * 2);
                for &s in track.pcm_i16 {
                    be.extend_from_slice(&s.to_be_bytes());
                }
                Some((be, track.sample_rate_hz, track.channels, sample_frames))
            }
        }
        _ => None,
    };

    // Layout: [ftyp][mdat][moov] — putting mdat before moov lets us know exact chunk offsets immediately!
    let ftyp = build_ftyp();
    let mdat_header_offset = ftyp.len() as u32;
    let video_data_start = mdat_header_offset + 8;

    let video_total_bytes: usize = video_samples.iter().map(Vec::len).sum();
    let audio_data_start = video_data_start + video_total_bytes as u32;
    let audio_total_bytes = audio_bytes.as_ref().map_or(0, |(b, _, _, _)| b.len());

    let mut mdat = Vec::with_capacity(8 + video_total_bytes + audio_total_bytes);
    let mdat_size = u32::try_from(8 + video_total_bytes + audio_total_bytes)
        .context("MP4 mdat exceeds 4 GiB 32-bit box size")?;
    mdat.extend_from_slice(&mdat_size.to_be_bytes());
    mdat.extend_from_slice(b"mdat");
    for sample in &video_samples {
        mdat.extend_from_slice(sample);
    }
    if let Some((ref bytes, _, _, _)) = audio_bytes {
        mdat.extend_from_slice(bytes);
    }

    let video_sample_sizes: Vec<u32> = video_samples.iter().map(|s| s.len() as u32).collect();
    let video_trak = build_video_trak(
        1,
        sequence.width,
        sequence.height,
        movie_duration_ms,
        video_timescale,
        video_duration_media,
        frame_duration,
        &avcc,
        &video_sample_sizes,
        video_data_start,
    );

    let audio_trak = audio_bytes.as_ref().map(|(_, sr, ch, sample_frames)| {
        let audio_dur_ms = ((*sample_frames as f64 / f64::from(*sr)) * 1000.0).round() as u32;
        build_audio_trak(2, *sr, *ch, audio_dur_ms, *sample_frames, audio_data_start)
    });

    let total_movie_dur_ms =
        audio_bytes
            .as_ref()
            .map_or(movie_duration_ms, |(_, sr, _, frames)| {
                let audio_ms = ((*frames as f64 / f64::from(*sr)) * 1000.0).round() as u32;
                movie_duration_ms.max(audio_ms)
            });
    let next_track_id = if audio_trak.is_some() { 3 } else { 2 };
    let mvhd = build_mvhd(movie_timescale, total_movie_dur_ms, next_track_id);

    let mut moov_body = Vec::new();
    moov_body.extend_from_slice(&mvhd);
    moov_body.extend_from_slice(&video_trak);
    if let Some(trak) = &audio_trak {
        moov_body.extend_from_slice(trak);
    }
    let moov = mp4_box(b"moov", &moov_body);

    let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&mdat);
    out.extend_from_slice(&moov);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Minimal H.264 Baseline Profile I_PCM encoder (ITU-T H.264 §7.3.2 / §7.3.5)
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    current: u8,
    bits_in_current: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            current: 0,
            bits_in_current: 0,
        }
    }

    fn write_bit(&mut self, bit: bool) {
        self.current = (self.current << 1) | u8::from(bit);
        self.bits_in_current += 1;
        if self.bits_in_current == 8 {
            self.bytes.push(self.current);
            self.current = 0;
            self.bits_in_current = 0;
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            self.write_bit(((value >> shift) & 1) != 0);
        }
    }

    /// Unsigned Exp-Golomb code ue(v).
    fn write_ue(&mut self, value: u32) {
        let code_num = value + 1;
        let bits = 32 - code_num.leading_zeros();
        let leading_zeros = bits - 1;
        for _ in 0..leading_zeros {
            self.write_bit(false);
        }
        self.write_bits(code_num, bits as u8);
    }

    /// Signed Exp-Golomb code se(v).
    fn write_se(&mut self, value: i32) {
        let mapped = if value <= 0 {
            (-2 * value) as u32
        } else {
            (2 * value - 1) as u32
        };
        self.write_ue(mapped);
    }

    fn align_zero(&mut self) {
        while self.bits_in_current != 0 {
            self.write_bit(false);
        }
    }

    fn write_aligned_byte(&mut self, byte: u8) {
        debug_assert_eq!(self.bits_in_current, 0);
        self.bytes.push(byte);
    }

    fn write_rbsp_trailing_bits(&mut self) {
        self.write_bit(true);
        self.align_zero();
    }
}

/// Insert H.264 emulation-prevention bytes (`0x03`) after `0x00 0x00` before
/// `0x00`, `0x01`, `0x02`, or `0x03`.
fn nal_with_epb(nal_header: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 16);
    out.push(nal_header);
    let mut zero_count = 0u8;
    for &b in rbsp {
        if zero_count == 2 && b <= 3 {
            out.push(0x03);
            zero_count = 0;
        }
        out.push(b);
        if b == 0 {
            zero_count = zero_count.saturating_add(1);
        } else {
            zero_count = 0;
        }
    }
    out
}

fn encode_sps(width: u32, height: u32, level_idc: u8) -> Vec<u8> {
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let coded_w = mb_w * 16;
    let coded_h = mb_h * 16;
    let crop_right = (coded_w - width) / 2;
    let crop_bottom = (coded_h - height) / 2;
    let has_crop = crop_right > 0 || crop_bottom > 0;

    let mut bw = BitWriter::new();
    bw.write_bits(66, 8); // profile_idc = Baseline (66)
    bw.write_bits(0xC0, 8); // constraint_set0_flag=1, constraint_set1_flag=1
    bw.write_bits(u32::from(level_idc), 8);
    bw.write_ue(0); // seq_parameter_set_id
    bw.write_ue(0); // log2_max_frame_num_minus4 = 0 (max_frame_num = 16)
    bw.write_ue(2); // pic_order_cnt_type = 2 (no POC syntax in slice header)
    bw.write_ue(0); // max_num_ref_frames = 0 (all IDR)
    bw.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    bw.write_ue(mb_w - 1); // pic_width_in_mbs_minus1
    bw.write_ue(mb_h - 1); // pic_height_in_map_units_minus1
    bw.write_bit(true); // frame_mbs_only_flag = 1
    bw.write_bit(true); // direct_8x8_inference_flag = 1
    bw.write_bit(has_crop);
    if has_crop {
        bw.write_ue(0); // left
        bw.write_ue(crop_right);
        bw.write_ue(0); // top
        bw.write_ue(crop_bottom);
    }
    bw.write_bit(false); // vui_parameters_present_flag = 0
    bw.write_rbsp_trailing_bits();
    nal_with_epb(0x67, &bw.bytes)
}

fn encode_pps() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(0); // pic_parameter_set_id
    bw.write_ue(0); // seq_parameter_set_id
    bw.write_bit(false); // entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0); // num_slice_groups_minus1
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1
    bw.write_bit(false); // weighted_pred_flag
    bw.write_bits(0, 2); // weighted_bipred_idc
    bw.write_se(0); // pic_init_qp_minus26
    bw.write_se(0); // pic_init_qs_minus26
    bw.write_se(0); // chroma_qp_index_offset
    bw.write_bit(false); // deblocking_filter_control_present_flag = 0
    bw.write_bit(false); // constrained_intra_pred_flag
    bw.write_bit(false); // redundant_pic_cnt_present_flag
    bw.write_rbsp_trailing_bits();
    nal_with_epb(0x68, &bw.bytes)
}

fn rgb_to_yuv_planes(rgb: &[u8], width: u32, height: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>, u32, u32) {
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let cw = (mb_w * 16) as usize;
    let ch = (mb_h * 16) as usize;
    let w = width as usize;
    let h = height as usize;

    let mut y_plane = vec![16u8; cw * ch];
    let mut cb_plane = vec![128u8; (cw / 2) * (ch / 2)];
    let mut cr_plane = vec![128u8; (cw / 2) * (ch / 2)];

    let sample_rgb = |x: usize, y: usize| -> (f32, f32, f32) {
        let cx = x.min(w - 1);
        let cy = y.min(h - 1);
        let base = (cy * w + cx) * 3;
        (rgb[base] as f32, rgb[base + 1] as f32, rgb[base + 2] as f32)
    };

    for y in 0..ch {
        for x in 0..cw {
            let (r, g, b) = sample_rgb(x, y);
            let yv = (0.299 * r + 0.587 * g + 0.114 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            y_plane[y * cw + x] = yv;
        }
    }
    let uv_w = cw / 2;
    for y in 0..(ch / 2) {
        for x in 0..uv_w {
            let (r, g, b) = sample_rgb(x * 2, y * 2);
            let cb = (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            let cr = (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            cb_plane[y * uv_w + x] = cb;
            cr_plane[y * uv_w + x] = cr;
        }
    }
    (y_plane, cb_plane, cr_plane, mb_w, mb_h)
}

fn encode_idr_ipcm_frame(rgb: &[u8], width: u32, height: u32, idr_pic_id: u32) -> Vec<u8> {
    let (y_plane, cb_plane, cr_plane, mb_w, mb_h) = rgb_to_yuv_planes(rgb, width, height);
    let cw = (mb_w * 16) as usize;
    let uv_w = cw / 2;

    let mut bw = BitWriter::new();
    // Slice header for IDR I-slice (nal_unit_type = 5)
    bw.write_ue(0); // first_mb_in_slice
    bw.write_ue(7); // slice_type = 7 (all I-slices)
    bw.write_ue(0); // pic_parameter_set_id
    bw.write_bits(0, 4); // frame_num = 0 (always 0 for IDR)
    bw.write_ue(idr_pic_id & 0xFFFF); // idr_pic_id
    // dec_ref_pic_marking for IDR:
    bw.write_bit(false); // no_output_of_prior_pics_flag
    bw.write_bit(false); // long_term_reference_flag
    bw.write_se(0); // slice_qp_delta

    // Macroblock data: each 16x16 macroblock encoded as I_PCM (mb_type = 25).
    for mby in 0..mb_h as usize {
        for mbx in 0..mb_w as usize {
            bw.write_ue(25); // I_PCM
            bw.align_zero(); // pcm_alignment_zero_bit
            for row in 0..16 {
                let start = (mby * 16 + row) * cw + mbx * 16;
                for &val in &y_plane[start..start + 16] {
                    bw.write_aligned_byte(val);
                }
            }
            for row in 0..8 {
                let start = (mby * 8 + row) * uv_w + mbx * 8;
                for &val in &cb_plane[start..start + 8] {
                    bw.write_aligned_byte(val);
                }
            }
            for row in 0..8 {
                let start = (mby * 8 + row) * uv_w + mbx * 8;
                for &val in &cr_plane[start..start + 8] {
                    bw.write_aligned_byte(val);
                }
            }
        }
    }
    bw.write_rbsp_trailing_bits();
    nal_with_epb(0x65, &bw.bytes)
}

fn build_avcc(sps: &[u8], pps: &[u8]) -> Vec<u8> {
    let mut data = Vec::with_capacity(11 + sps.len() + pps.len());
    data.push(1); // configurationVersion
    data.push(sps.get(1).copied().unwrap_or(66)); // AVCProfileIndication
    data.push(sps.get(2).copied().unwrap_or(0xC0)); // profile_compatibility
    data.push(sps.get(3).copied().unwrap_or(41)); // AVCLevelIndication
    data.push(0xFF); // lengthSizeMinusOne = 3 (4-byte NAL lengths)
    data.push(0xE1); // numOfSequenceParameterSets = 1
    data.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    data.extend_from_slice(sps);
    data.push(1); // numOfPictureParameterSets = 1
    data.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    data.extend_from_slice(pps);
    mp4_box(b"avcC", &data)
}

// ---------------------------------------------------------------------------
// ISO-BMFF Box Builders
// ---------------------------------------------------------------------------

fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn mp4_full_box(kind: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let size = (12 + payload.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(kind);
    out.push(version);
    out.push(((flags >> 16) & 0xFF) as u8);
    out.push(((flags >> 8) & 0xFF) as u8);
    out.push((flags & 0xFF) as u8);
    out.extend_from_slice(payload);
    out
}

fn build_ftyp() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"isom"); // major_brand
    p.extend_from_slice(&0x0000_0200u32.to_be_bytes()); // minor_version
    p.extend_from_slice(b"isom");
    p.extend_from_slice(b"iso2");
    p.extend_from_slice(b"avc1");
    p.extend_from_slice(b"mp41");
    mp4_box(b"ftyp", &p)
}

fn build_mvhd(timescale: u32, duration: u32, next_track_id: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(96);
    p.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    p.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    p.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    p.extend_from_slice(&[0u8; 10]); // reserved
    // Unity 3x3 matrix
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&[0u8; 24]); // pre_defined
    p.extend_from_slice(&next_track_id.to_be_bytes());
    mp4_full_box(b"mvhd", 0, 0, &p)
}

fn build_tkhd(track_id: u32, duration: u32, width: u32, height: u32, volume: u16) -> Vec<u8> {
    let mut p = Vec::with_capacity(80);
    p.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    p.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    p.extend_from_slice(&track_id.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes()); // reserved
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&[0u8; 8]); // reserved
    p.extend_from_slice(&0u16.to_be_bytes()); // layer
    p.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    p.extend_from_slice(&volume.to_be_bytes());
    p.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&(width << 16).to_be_bytes());
    p.extend_from_slice(&(height << 16).to_be_bytes());
    mp4_full_box(b"tkhd", 0, 0x000003, &p)
}

fn build_mdhd(timescale: u32, duration: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(20);
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&0x55C4u16.to_be_bytes()); // language = 'und'
    p.extend_from_slice(&0u16.to_be_bytes());
    mp4_full_box(b"mdhd", 0, 0, &p)
}

fn build_hdlr(handler_type: &[u8; 4], name: &[u8]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    p.extend_from_slice(handler_type);
    p.extend_from_slice(&[0u8; 12]); // reserved
    p.extend_from_slice(name);
    p.push(0);
    mp4_full_box(b"hdlr", 0, 0, &p)
}

fn build_dinf() -> Vec<u8> {
    let url = mp4_full_box(b"url ", 0, 1, &[]);
    let mut dref_p = Vec::new();
    dref_p.extend_from_slice(&1u32.to_be_bytes());
    dref_p.extend_from_slice(&url);
    let dref = mp4_full_box(b"dref", 0, 0, &dref_p);
    mp4_box(b"dinf", &dref)
}

#[allow(clippy::too_many_arguments)]
fn build_video_trak(
    track_id: u32,
    width: u32,
    height: u32,
    movie_duration_ms: u32,
    media_timescale: u32,
    media_duration: u32,
    frame_duration: u32,
    avcc: &[u8],
    sample_sizes: &[u32],
    chunk_offset: u32,
) -> Vec<u8> {
    let tkhd = build_tkhd(track_id, movie_duration_ms, width, height, 0);
    let mdhd = build_mdhd(media_timescale, media_duration);
    let hdlr = build_hdlr(b"vide", b"VideoHandler");
    let vmhd = mp4_full_box(b"vmhd", 0, 1, &[0u8; 8]);
    let dinf = build_dinf();

    // avc1 sample entry
    let mut avc1_p = Vec::new();
    avc1_p.extend_from_slice(&[0u8; 6]); // reserved
    avc1_p.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    avc1_p.extend_from_slice(&[0u8; 16]); // pre_defined + reserved
    avc1_p.extend_from_slice(&(width as u16).to_be_bytes());
    avc1_p.extend_from_slice(&(height as u16).to_be_bytes());
    avc1_p.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horizresolution = 72 dpi
    avc1_p.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vertresolution = 72 dpi
    avc1_p.extend_from_slice(&0u32.to_be_bytes()); // reserved
    avc1_p.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    avc1_p.extend_from_slice(&[0u8; 32]); // compressorname
    avc1_p.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
    avc1_p.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined
    avc1_p.extend_from_slice(avcc);
    let avc1 = mp4_box(b"avc1", &avc1_p);

    let mut stsd_p = Vec::new();
    stsd_p.extend_from_slice(&1u32.to_be_bytes());
    stsd_p.extend_from_slice(&avc1);
    let stsd = mp4_full_box(b"stsd", 0, 0, &stsd_p);

    // stts: all frames have identical duration
    let mut stts_p = Vec::new();
    stts_p.extend_from_slice(&1u32.to_be_bytes());
    stts_p.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
    stts_p.extend_from_slice(&frame_duration.to_be_bytes());
    let stts = mp4_full_box(b"stts", 0, 0, &stts_p);

    // stss: every frame is an IDR sync sample
    let mut stss_p = Vec::new();
    stss_p.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
    for i in 1..=(sample_sizes.len() as u32) {
        stss_p.extend_from_slice(&i.to_be_bytes());
    }
    let stss = mp4_full_box(b"stss", 0, 0, &stss_p);

    // stsc: 1 chunk holding all samples
    let mut stsc_p = Vec::new();
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    let stsc = mp4_full_box(b"stsc", 0, 0, &stsc_p);

    // stsz
    let mut stsz_p = Vec::new();
    stsz_p.extend_from_slice(&0u32.to_be_bytes()); // variable sample sizes
    stsz_p.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
    for &sz in sample_sizes {
        stsz_p.extend_from_slice(&sz.to_be_bytes());
    }
    let stsz = mp4_full_box(b"stsz", 0, 0, &stsz_p);

    // stco: 1 chunk at chunk_offset
    let mut stco_p = Vec::new();
    stco_p.extend_from_slice(&1u32.to_be_bytes());
    stco_p.extend_from_slice(&chunk_offset.to_be_bytes());
    let stco = mp4_full_box(b"stco", 0, 0, &stco_p);

    let mut stbl_p = Vec::new();
    for b in [&stsd, &stts, &stss, &stsc, &stsz, &stco] {
        stbl_p.extend_from_slice(b);
    }
    let stbl = mp4_box(b"stbl", &stbl_p);

    let mut minf_p = Vec::new();
    minf_p.extend_from_slice(&vmhd);
    minf_p.extend_from_slice(&dinf);
    minf_p.extend_from_slice(&stbl);
    let minf = mp4_box(b"minf", &minf_p);

    let mut mdia_p = Vec::new();
    mdia_p.extend_from_slice(&mdhd);
    mdia_p.extend_from_slice(&hdlr);
    mdia_p.extend_from_slice(&minf);
    let mdia = mp4_box(b"mdia", &mdia_p);

    let mut trak_p = Vec::new();
    trak_p.extend_from_slice(&tkhd);
    trak_p.extend_from_slice(&mdia);
    mp4_box(b"trak", &trak_p)
}

fn build_audio_trak(
    track_id: u32,
    sample_rate_hz: u32,
    channels: u16,
    movie_duration_ms: u32,
    sample_frames: u32,
    chunk_offset: u32,
) -> Vec<u8> {
    let tkhd = build_tkhd(track_id, movie_duration_ms, 0, 0, 0x0100);
    let mdhd = build_mdhd(sample_rate_hz, sample_frames);
    let hdlr = build_hdlr(b"soun", b"SoundHandler");
    let smhd = mp4_full_box(b"smhd", 0, 0, &[0u8; 4]);
    let dinf = build_dinf();

    // `twos` uncompressed 16-bit big-endian signed PCM sample entry
    let mut twos_p = Vec::new();
    twos_p.extend_from_slice(&[0u8; 6]); // reserved
    twos_p.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    twos_p.extend_from_slice(&[0u8; 8]); // reserved
    twos_p.extend_from_slice(&channels.to_be_bytes());
    twos_p.extend_from_slice(&16u16.to_be_bytes()); // sample_size = 16 bits
    twos_p.extend_from_slice(&[0u8; 4]); // pre_defined + reserved
    twos_p.extend_from_slice(&((sample_rate_hz & 0xFFFF) << 16).to_be_bytes());
    let twos = mp4_box(b"twos", &twos_p);

    let mut stsd_p = Vec::new();
    stsd_p.extend_from_slice(&1u32.to_be_bytes());
    stsd_p.extend_from_slice(&twos);
    let stsd = mp4_full_box(b"stsd", 0, 0, &stsd_p);

    let mut stts_p = Vec::new();
    stts_p.extend_from_slice(&1u32.to_be_bytes());
    stts_p.extend_from_slice(&sample_frames.to_be_bytes());
    stts_p.extend_from_slice(&1u32.to_be_bytes());
    let stts = mp4_full_box(b"stts", 0, 0, &stts_p);

    let mut stsc_p = Vec::new();
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&sample_frames.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    let stsc = mp4_full_box(b"stsc", 0, 0, &stsc_p);

    let frame_bytes = u32::from(channels) * 2;
    let mut stsz_p = Vec::new();
    stsz_p.extend_from_slice(&frame_bytes.to_be_bytes()); // uniform sample size
    stsz_p.extend_from_slice(&sample_frames.to_be_bytes());
    let stsz = mp4_full_box(b"stsz", 0, 0, &stsz_p);

    let mut stco_p = Vec::new();
    stco_p.extend_from_slice(&1u32.to_be_bytes());
    stco_p.extend_from_slice(&chunk_offset.to_be_bytes());
    let stco = mp4_full_box(b"stco", 0, 0, &stco_p);

    let mut stbl_p = Vec::new();
    for b in [&stsd, &stts, &stsc, &stsz, &stco] {
        stbl_p.extend_from_slice(b);
    }
    let stbl = mp4_box(b"stbl", &stbl_p);

    let mut minf_p = Vec::new();
    minf_p.extend_from_slice(&smhd);
    minf_p.extend_from_slice(&dinf);
    minf_p.extend_from_slice(&stbl);
    let minf = mp4_box(b"minf", &minf_p);

    let mut mdia_p = Vec::new();
    mdia_p.extend_from_slice(&mdhd);
    mdia_p.extend_from_slice(&hdlr);
    mdia_p.extend_from_slice(&minf);
    let mdia = mp4_box(b"mdia", &mdia_p);

    let mut trak_p = Vec::new();
    trak_p.extend_from_slice(&tkhd);
    trak_p.extend_from_slice(&mdia);
    mp4_box(b"trak", &trak_p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_image_encoder_rejects_incomplete_and_unaddressable_frames() {
        let missing = encode_rgb_image(2, 2, &[0; 11], ImageFormat::Png).unwrap_err();
        assert!(missing.to_string().contains("expected 12"));
        let overflow = encode_rgb_tensor_png(
            &[0.0],
            &[1, 3, i64::from(u32::MAX), i64::from(u32::MAX)],
            PixelValueRange::ZeroToOne,
        )
        .unwrap_err();
        assert!(overflow.to_string().contains("addressable byte count"));
    }

    #[test]
    fn audio_track_interleaves_clips_and_silences_nonfinite_samples() {
        let (pcm, channels) =
            float_audio_to_interleaved_i16(&[-2.0, f32::NAN, 1.0, 0.5], &[2, 2], None).unwrap();
        assert_eq!(channels, 2);
        assert_eq!(pcm, [-32767, 32767, 0, 16384]);
    }

    #[test]
    fn mux_mp4_produces_valid_isobmff_with_avc1_and_48khz_stereo_audio() {
        let frame = vec![128u8; 16 * 16 * 3];
        let seq = RgbFrameSequence {
            width: 16,
            height: 16,
            frames: vec![frame.clone(), frame],
        };
        let pcm = vec![1000i16; 48000 / 12 * 2]; // 2 frames @ 24fps stereo
        let mp4 = mux_mp4(
            &seq,
            24.0,
            Some(AudioTrackInput {
                pcm_i16: &pcm,
                sample_rate_hz: 48_000,
                channels: 2,
            }),
        )
        .expect("mux_mp4 should succeed");
        assert_eq!(&mp4[4..8], b"ftyp");
        assert!(mp4.windows(4).any(|w| w == b"mdat"));
        assert!(mp4.windows(4).any(|w| w == b"moov"));
        assert!(mp4.windows(4).any(|w| w == b"avc1"));
        assert!(mp4.windows(4).any(|w| w == b"avcC"));
        assert!(mp4.windows(4).any(|w| w == b"twos"));
    }

    #[test]
    fn extract_rgb_frames_handles_5d_video_in_negative_one_to_one() {
        // [B=1, C=3, T=2, H=2, W=2]
        let mut vals = vec![-1.0f32; 3 * 2 * 4];
        // Frame 1 red channel = +1.0 -> 255
        for px in 0..4 {
            vals[4 + px] = 1.0;
        }
        let seq =
            extract_rgb_frames(&vals, &[1, 3, 2, 2, 2], PixelValueRange::NegativeOneToOne).unwrap();
        assert_eq!((seq.width, seq.height, seq.frames.len()), (2, 2, 2));
        assert_eq!(seq.frames[0][0..3], [0, 0, 0]);
        assert_eq!(seq.frames[1][0..3], [255, 0, 0]);
    }
}
