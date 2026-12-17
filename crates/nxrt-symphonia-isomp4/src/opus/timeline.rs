// Copyright (c) 2026 Justin Chu.
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Affine movie/media clock mapping over completely decoded PCM.
use super::invalid;
use crate::atoms::elst::ElstEntry;
use std::ops::Range;
use symphonia_core::errors::Result;

const RATE_ONE: i128 = 1 << 16;
const SAMPLE_RATE: i128 = 48_000; // Opus's normative decoded sample clock.

/// Exact signed sample position or duration; denominators are always positive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Position {
    numerator: i128,
    denominator: i128,
}
impl Position {
    const ZERO: Self = Self {
        numerator: 0,
        denominator: 1,
    };
    fn new(numerator: i128, denominator: i128) -> Result<Self> {
        if denominator <= 0 {
            return Err(invalid(
                "MP4 timeline has a zero/negative clock divisor; repair the media/movie timescale",
            ));
        }
        let g = Self::gcd(numerator.unsigned_abs(), denominator as u128);
        Ok(Self {
            numerator: numerator / g,
            denominator: denominator / g,
        })
    }
    fn integer(n: u64) -> Self {
        Self {
            numerator: i128::from(n),
            denominator: 1,
        }
    }
    pub(super) fn ticks(n: u64, scale: u32) -> Result<Self> {
        Self::new(i128::from(n) * SAMPLE_RATE, i128::from(scale))
    }
    fn overflow() -> symphonia_core::errors::Error {
        invalid(
            "MP4 edit rational clock exceeds the supported exact arithmetic range; shorten the timeline or simplify its clock/rate denominators",
        )
    }
    fn gcd(mut a: u128, mut b: u128) -> i128 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        // One operand is always a strictly positive i128 denominator.
        a as i128
    }
    fn add(self, other: Self) -> Result<Self> {
        let common = Self::gcd(self.denominator as u128, other.denominator as u128);
        let left_factor = other.denominator / common;
        let right_factor = self.denominator / common;
        let left = self
            .numerator
            .checked_mul(left_factor)
            .ok_or_else(Self::overflow)?;
        let right = other
            .numerator
            .checked_mul(right_factor)
            .ok_or_else(Self::overflow)?;
        Self::new(
            left.checked_add(right).ok_or_else(Self::overflow)?,
            self.denominator
                .checked_mul(left_factor)
                .ok_or_else(Self::overflow)?,
        )
    }
    fn multiply(self, numerator: i128, denominator: i128) -> Result<Self> {
        if denominator <= 0 {
            return Err(invalid(
                "MP4 edit rate has a zero divisor; supply a nonzero media rate for endpoint conversion",
            ));
        }
        // Cancel before multiplying: even rate=1 must not overflow a perfectly
        // representable rational position with a large fractional denominator.
        let left = Self::gcd(numerator.unsigned_abs(), self.denominator as u128);
        let right = Self::gcd(self.numerator.unsigned_abs(), denominator as u128);
        Self::new(
            (self.numerator / right)
                .checked_mul(numerator / left)
                .ok_or_else(Self::overflow)?,
            (self.denominator / left)
                .checked_mul(denominator / right)
                .ok_or_else(Self::overflow)?,
        )
    }
    fn neg(self) -> Result<Self> {
        Self::new(
            self.numerator.checked_neg().ok_or_else(Self::overflow)?,
            self.denominator,
        )
    }
    fn sub(self, other: Self) -> Result<Self> {
        self.add(other.neg()?)
    }
    fn rate(self, rate: i32) -> Result<Self> {
        self.multiply(i128::from(rate), RATE_ONE)
    }
    fn divide_rate(self, rate: i32) -> Result<Self> {
        self.multiply(RATE_ONE, i128::from(rate).abs())
    }
    fn less(self, other: Self) -> Result<bool> {
        Ok(self.sub(other)?.numerator < 0)
    }
    pub(super) fn ceil(self) -> Result<u64> {
        if self.numerator < 0 {
            return Err(invalid(
                "MP4 movie timeline has negative duration; repair the edits",
            ));
        }
        let value =
            self.numerator / self.denominator + i128::from(self.numerator % self.denominator != 0);
        u64::try_from(value)
            .ok()
            .filter(|n| *n <= i64::MAX as u64)
            .ok_or_else(|| {
                invalid(
                    "MP4 movie duration overflows the supported frame range; shorten the timeline",
                )
            })
    }
    fn sample(self) -> Result<(usize, f32)> {
        if self.numerator < 0 {
            return Err(invalid(
                "MP4 edit maps before the beginning of decoded media; repair its source range",
            ));
        }
        let floor = self.numerator / self.denominator;
        let index = usize::try_from(floor).map_err(|_| Self::overflow())?;
        let fraction = (self.numerator % self.denominator) as f64 / self.denominator as f64;
        Ok((index, fraction as f32))
    }
}

/// Proof that repeated movie phase has a strictly positive divisor.
#[derive(Clone, Copy, Debug)]
struct RepeatPeriod(Position);
impl RepeatPeriod {
    fn new(position: Position) -> Result<Self> {
        if position.numerator <= 0 {
            return Err(invalid(
                "MP4 repeated edit list requires a positive finite period; supply a nonzero edit duration",
            ));
        }
        Ok(Self(position))
    }
    fn phase(self, frame: u64) -> Result<Position> {
        let period = self.0;
        let numerator = if let Some(product) = i128::from(frame).checked_mul(period.denominator) {
            product % period.numerator
        } else {
            // Exact modular multiplication avoids a false intermediate
            // overflow even when the final phase is representable.
            let modulus = period.numerator as u128;
            let mut left = (frame as u128) % modulus;
            let mut right = (period.denominator as u128) % modulus;
            let mut result = 0u128;
            let add = |a: u128, b: u128| {
                if a >= modulus - b {
                    a - (modulus - b)
                } else {
                    a + b
                }
            };
            while left != 0 {
                if left & 1 != 0 {
                    result = add(result, right);
                }
                left >>= 1;
                if left != 0 {
                    right = add(right, right);
                }
            }
            result as i128
        };
        Position::new(numerator, period.denominator)
    }
}

/// One contiguous decode-order run translated into composition coordinates.
/// Coordinates stay in media ticks until sampling, so sorting needs no rounded PCM grid.
#[derive(Debug)]
struct CompositionSpan {
    begin: i128,
    end: i128,
    decode: u64,
}
#[derive(Debug)]
pub(super) struct Composition {
    spans: Vec<CompositionSpan>,
    scale: u32,
    bounds: Range<Position>,
    declared_duration: Position,
}
impl Composition {
    pub(super) fn compile(
        stts: &crate::atoms::SttsAtom,
        ctts: &crate::atoms::CttsAtom,
        scale: u32,
        declared_duration_ticks: u64,
    ) -> Result<Self> {
        // A run intersection is emitted per boundary, never per coded sample.
        const MAX_SPANS: usize = 8192;
        let bound = stts
            .entries
            .len()
            .checked_add(ctts.runs.len())
            .ok_or_else(Position::overflow)?
            .min(MAX_SPANS);
        let mut spans: Vec<CompositionSpan> = Vec::new();
        spans.try_reserve_exact(bound).map_err(|_|invalid("MP4 Opus composition metadata allocation failed; reduce run count or free Host memory"))?;
        let (mut run, mut left) = (0, ctts.runs.first().map_or(0, |r| r.sample_count));
        let mut decode = 0u64;
        let mut samples = 0u64;
        for duration in &stts.entries {
            let mut remaining = duration.sample_count;
            if remaining != 0 && duration.sample_delta == 0 {
                return Err(invalid(
                    "MP4 Opus composition has a zero stts duration; repair the decode clock",
                ));
            }
            while remaining != 0 {
                let offset=ctts.runs.get(run).ok_or_else(||invalid("MP4 Opus composition/stts sample counts disagree; repair the canonical timing tables"))?.offset;
                let count = remaining.min(left);
                if count == 0 {
                    return Err(invalid(
                        "MP4 Opus composition run has no samples; repair CTTS",
                    ));
                }
                let ticks = u64::from(count)
                    .checked_mul(u64::from(duration.sample_delta))
                    .ok_or_else(Position::overflow)?;
                let end = decode.checked_add(ticks).ok_or_else(Position::overflow)?;
                if let Some(offset) = offset {
                    let begin = i128::from(decode) + i128::from(offset);
                    let finish = i128::from(end) + i128::from(offset);
                    if let Some(previous) = spans.last_mut().filter(|previous| {
                        previous.end == begin
                            && i128::from(previous.decode) + previous.end - previous.begin
                                == i128::from(decode)
                    }) {
                        // Same offset across a decode-contiguous boundary: retain
                        // interpolation continuity without expanding per sample.
                        previous.end = finish;
                    } else {
                        if spans.len() == MAX_SPANS {
                            return Err(invalid(
                                "MP4 Opus composition exceeds the 8192 compressed-span metadata limit; coalesce timing runs",
                            ));
                        }
                        spans.push(CompositionSpan {
                            begin,
                            end: finish,
                            decode,
                        });
                    }
                }
                decode = end;
                remaining -= count;
                left -= count;
                samples += u64::from(count);
                if left == 0 {
                    run += 1;
                    left = ctts.runs.get(run).map_or(0, |r| r.sample_count);
                }
            }
        }
        if samples != ctts.sample_count || run != ctts.runs.len() || decode != stts.total_duration {
            return Err(invalid(
                "MP4 Opus composition/stts sample counts or decode duration disagree; repair the canonical timing tables",
            ));
        }
        let minimum = spans.iter().map(|s| s.begin).min().unwrap_or(0);
        let maximum = spans.iter().map(|s| s.end).max().unwrap_or(0);
        if declared_duration_ticks == u64::MAX {
            return Err(invalid(
                "MP4 Opus mdhd duration is unknown; supply a complete finite media duration independently of composition coordinates",
            ));
        }
        // Only nonnegative composition time is addressable by an edit. Keep
        // every coded packet in the decode clock, but fully negative intervals
        // cannot make any presented sample ambiguous. Intervals crossing zero
        // remain candidates and must still reject overlap in the visible domain.
        spans.retain(|s| s.end > 0);
        spans.sort_unstable_by_key(|s| s.begin);
        for pair in spans.windows(2) {
            if pair[1].begin < pair[0].end {
                return Err(invalid(
                    "MP4 Opus composition intervals overlap and map one presentation time to multiple decoded samples; repair CTTS ordering or render an explicit mix before import",
                ));
            }
        }
        Ok(Self {
            spans,
            scale,
            bounds: Position::new(minimum * SAMPLE_RATE, i128::from(scale))?
                ..Position::new(maximum * SAMPLE_RATE, i128::from(scale))?,
            declared_duration: Position::ticks(declared_duration_ticks, scale)?,
        })
    }
    fn sample(&self, position: Position) -> Result<Option<(Position, usize)>> {
        // Exact inverse lookup. Gaps are this runtime's silence policy, not
        // an ISO guarantee. No decoder reordering or seek is performed.
        if position.less(self.bounds.start)? || !position.less(self.bounds.end)? {
            return Ok(None);
        }
        let mut lo = 0;
        let mut hi = self.spans.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let end = Position::new(self.spans[mid].end * SAMPLE_RATE, i128::from(self.scale))?;
            if position.less(end)? {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let Some(span) = self.spans.get(lo) else {
            return Ok(None);
        };
        let begin = Position::new(span.begin * SAMPLE_RATE, i128::from(self.scale))?;
        if position.less(begin)? {
            return Ok(None);
        }
        let raw = Position::ticks(span.decode, self.scale)?.add(position.sub(begin)?)?;
        let raw_end = Position::new(
            (i128::from(span.decode) + span.end - span.begin) * SAMPLE_RATE,
            i128::from(self.scale),
        )?;
        let last = usize::try_from(
            raw_end
                .ceil()?
                .checked_sub(1)
                .ok_or_else(Position::overflow)?,
        )
        .map_err(|_| Position::overflow())?;
        Ok(Some((raw, last)))
    }
}

#[derive(Clone, Copy, Debug)]
struct MediaRate(i32);
impl MediaRate {
    fn from_entry(entry: &ElstEntry) -> Self {
        // The fraction is the low unsigned half of a signed 16.16 value.
        Self((i32::from(entry.media_rate_int) << 16) | i32::from(entry.media_rate_frac as u16))
    }
}
#[derive(Debug)]
struct Segment {
    output: Range<u64>,
    movie: Range<Position>,
    source: Option<(Position, MediaRate)>,
}
#[derive(Debug)]
pub struct OpusTimeline {
    segments: Vec<Segment>,
    media_frames: u64,
    media_end: Position,
    composition: Option<Composition>,
    output_frames: u64,
    repeat_period: Option<RepeatPeriod>,
}
impl OpusTimeline {
    pub(super) fn compile(
        edits: Option<&[ElstEntry]>,
        media_scale: u32,
        movie_scale: u32,
        media_ticks: u64,
        movie_duration: Option<u64>,
        repeat: bool,
        composition: Option<Composition>,
    ) -> Result<Self> {
        let decoded_end = Position::ticks(media_ticks, media_scale)?;
        let media_frames = decoded_end.ceil()?;
        // A duration is not an absolute CTS endpoint. The default edit uses
        // declared media duration; explicit edits retain original CTS coordinates.
        let (media_end, default_duration) = if let Some(c) = &composition {
            (
                if c.bounds.end.less(c.declared_duration)? {
                    c.declared_duration
                } else {
                    c.bounds.end
                },
                c.declared_duration,
            )
        } else {
            (decoded_end, decoded_end)
        };
        let default_edit = edits.is_none_or(|e| e.is_empty());
        let movie_end = movie_duration
            .filter(|n| *n != 0 && *n != u64::MAX)
            .map(|n| Position::ticks(n, movie_scale))
            .transpose()?;
        let implied = ElstEntry {
            segment_duration: 0,
            media_time: 0,
            media_rate_int: 1,
            media_rate_frac: 0,
        };
        let edits = edits
            .filter(|v| !v.is_empty())
            .unwrap_or(std::slice::from_ref(&implied));
        let mut planned = Vec::new();
        planned.try_reserve_exact(edits.len()).map_err(|_| {
            invalid("MP4 timeline edit allocation failed; reduce edit count or free Host memory")
        })?;
        let mut known = Position::ZERO;
        let mut unresolved = 0;
        for (index, edit) in edits.iter().enumerate() {
            if edit.media_time < -1 {
                return Err(invalid(format!(
                    "MP4 Opus edit {index} has invalid media_time={}; use -1 for an empty edit or a nonnegative media position",
                    edit.media_time
                )));
            }
            let rate = MediaRate::from_entry(edit);
            let source = if edit.media_time == -1 {
                None
            } else {
                Some(Position::ticks(edit.media_time as u64, media_scale)?)
            };
            if let Some(start) = source
                && media_end.less(start)?
            {
                return Err(invalid(format!(
                    "MP4 Opus edit {index} exceeds complete media range; repair its source position"
                )));
            }
            let duration = if edit.segment_duration != 0 {
                Some(Position::ticks(edit.segment_duration, movie_scale)?)
            } else if let Some(start) = source.filter(|_| rate.0 != 0) {
                if rate.0 > 0 {
                    Some(
                        (if default_edit {
                            default_duration
                        } else {
                            media_end.sub(start)?
                        })
                        .divide_rate(rate.0)?,
                    )
                } else {
                    if unresolved != 0 {
                        return Err(invalid(
                            "MP4 implicit empty/dwell duration before an implicit reverse edit is underdetermined on the global sample grid; supply explicit edit durations",
                        ));
                    }
                    // Include a sample at media time zero if the global grid
                    // reaches it. Stop at the first subsequent grid timestamp.
                    let zero = known.add(start.divide_rate(rate.0)?)?;
                    let stop = u64::try_from(zero.numerator / zero.denominator)
                        .ok()
                        .and_then(|n| n.checked_add(1))
                        .filter(|n| *n <= i64::MAX as u64)
                        .ok_or_else(Position::overflow)?;
                    Some(Position::integer(stop).sub(known)?)
                }
            } else {
                unresolved += 1;
                None
            };
            if let Some(duration) = duration {
                if duration.numerator < 0 {
                    return Err(invalid(format!(
                        "MP4 Opus edit {index} exceeds complete media range; repair its source position"
                    )));
                }
                known = known.add(duration)?;
            }
            planned.push((source, rate, duration));
        }
        let remaining = if unresolved != 0 {
            if unresolved != 1 {
                return Err(invalid(
                    "MP4 timeline has multiple implicit empty/dwell durations without unique boundaries; supply explicit durations",
                ));
            }
            let end = movie_end.ok_or_else(|| invalid("MP4 implicit empty/dwell edit requires a finite movie duration; supply its duration or a complete finite movie header"))?;
            let n = end.sub(known)?;
            if n.numerator < 0 {
                return Err(invalid(
                    "MP4 implicit edit exceeds the declared movie duration; repair the edit/header durations",
                ));
            }
            Some(n)
        } else {
            None
        };
        let mut segments = Vec::new();
        segments.try_reserve_exact(planned.len() + 1).map_err(|_| {
            invalid("MP4 timeline segment allocation failed; reduce edit count or free Host memory")
        })?;
        let mut cursor = Position::ZERO;
        for (index, (source, rate, duration)) in planned.into_iter().enumerate() {
            let duration = duration
                .or(remaining)
                .expect("implicit duration resolved once");
            let end = cursor.add(duration)?;
            let first = cursor.ceil()?;
            let last = end.ceil()?;
            let source = if let Some(start) = source {
                if !repeat && last > first {
                    // An affine edit is monotone. Its first and last actual
                    // global-grid timestamps prove every materialized sample;
                    // the exclusive endpoint itself is never sampled.
                    for frame in [first, last - 1] {
                        let point =
                            start.add(Position::integer(frame).sub(cursor)?.rate(rate.0)?)?;
                        if point.numerator < 0 || !point.less(media_end)? {
                            return Err(invalid(format!(
                                "MP4 Opus edit {index} exceeds complete media range at an actual global-grid sample; repair its start/duration/rate"
                            )));
                        }
                    }
                }
                // Every edit is sampled on one global output grid, preserving
                // fractional phase across edits instead of rounding each length.
                Some((start, rate))
            } else {
                None
            };
            segments.push(Segment {
                output: first..last,
                movie: cursor..end,
                source,
            });
            cursor = end;
        }
        let repeat_period = if repeat {
            let period = RepeatPeriod::new(cursor)?;
            cursor=movie_end.ok_or_else(||invalid("MP4 repeated edit list requires a finite movie endpoint; supply a complete finite movie header"))?;
            Some(period)
        } else {
            None
        };
        if let Some(end) = movie_end.filter(|_| !repeat)
            && cursor.less(end)?
        {
            segments.push(Segment {
                output: cursor.ceil()?..end.ceil()?,
                movie: cursor..end,
                source: None,
            });
            cursor = end;
        }
        Ok(Self {
            segments,
            media_frames,
            media_end,
            composition,
            output_frames: cursor.ceil()?,
            repeat_period,
        })
    }
    pub(super) fn unit_range(&self) -> Option<Range<u64>> {
        if self.repeat_period.is_some() || self.composition.is_some() {
            return None;
        }
        match self.segments.as_slice() {
            [
                Segment {
                    output,
                    source: Some((start, MediaRate(rate))),
                    ..
                },
            ] if *rate == RATE_ONE as i32 && output.start == 0 && start.denominator == 1 => {
                let begin = u64::try_from(start.numerator).ok()?;
                Some(begin..begin.checked_add(output.end)?)
            }
            _ => None,
        }
    }
    pub fn media_frames(&self) -> u64 {
        self.media_frames
    }
    pub fn output_frames(&self) -> u64 {
        self.output_frames
    }
    /// Render each canonical channel at its affine media position. Fractional
    /// positions use linear interpolation; a dwell holds that media-time value.
    /// Unit-rate integer cuts retain bit-exact copies. The input and output
    /// backings must fit simultaneously; no decoder seek or repeated decode.
    pub fn render_interleaved(
        &self,
        media: Vec<f32>,
        channels: usize,
        maximum_pcm_bytes: usize,
    ) -> Result<Vec<f32>> {
        let input = usize::try_from(self.media_frames)
            .ok()
            .and_then(|n| n.checked_mul(channels));
        if channels == 0 || input != Some(media.len()) {
            return Err(invalid(
                "MP4 Opus timeline requires complete owned media PCM and actual nonzero channel metadata; validate EOF first",
            ));
        }
        let count = usize::try_from(self.output_frames)
            .ok()
            .and_then(|n| n.checked_mul(channels))
            .ok_or_else(|| invalid("MP4 timeline output exceeds Host range; shorten the edits"))?;
        let required = media
            .capacity()
            .checked_add(count)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| invalid("MP4 timeline PCM peak overflows; shorten the edits"))?;
        if required > maximum_pcm_bytes {
            return Err(invalid(format!(
                "MP4 Opus timeline PCM peak requires {required} bytes, exceeding max_decoded_bytes={maximum_pcm_bytes}; shorten the edits or raise decoded PCM policy"
            )));
        }
        let mut output = Vec::new();
        output.try_reserve_exact(count).map_err(|_| {
            invalid(
                "MP4 timeline PCM output allocation failed; shorten the edits or free Host memory",
            )
        })?;
        let mut render = |edit: usize, segment: &Segment, movie_position: Position| -> Result<()> {
            if let Some((first, rate)) = segment.source {
                let position = first.add(movie_position.sub(segment.movie.start)?.rate(rate.0)?)?;
                // Repeated periods can meet a different fractional global
                // phase on later cycles. Validate each bounded actual point,
                // after PCM peak admission and before any result publication.
                if position.numerator < 0 || !position.less(self.media_end)? {
                    return Err(invalid(format!(
                        "MP4 Opus edit {edit} exceeds complete media range at an actual global-grid sample; shorten or shift the edit/repeated movie duration"
                    )));
                }
                let (position, last) = if let Some(composition) = &self.composition {
                    let Some(sample) = composition.sample(position)? else {
                        output.resize(output.len() + channels, 0.0);
                        return Ok(());
                    };
                    sample
                } else {
                    (position, self.media_frames as usize - 1)
                };
                let (index, fraction) = position.sample()?;
                if index >= self.media_frames as usize {
                    return Err(invalid(
                        "MP4 edit sample lies outside complete media; repair its clock/rate boundaries",
                    ));
                }
                let next = (index + 1).min(last);
                for channel in 0..channels {
                    let a = media[index * channels + channel];
                    output.push(if fraction == 0.0 {
                        a
                    } else {
                        a + (media[next * channels + channel] - a) * fraction
                    });
                }
            } else {
                output.resize(output.len() + channels, 0.0);
            }
            Ok(())
        };
        if let Some(period) = self.repeat_period {
            // Resolve the exact phase without expanding the descriptor list or
            // rounding each repeat. Binary search keeps work logarithmic in edits.
            for frame in 0..self.output_frames {
                let phase = period.phase(frame)?;
                let (mut lo, mut hi) = (0, self.segments.len());
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if phase.less(self.segments[mid].movie.end)? {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                let segment = self.segments.get(lo).ok_or_else(|| {
                    invalid("MP4 repeated timeline has no covering edit; repair its boundaries")
                })?;
                render(lo, segment, phase)?;
            }
        } else {
            for (edit, segment) in self.segments.iter().enumerate() {
                for frame in segment.output.clone() {
                    render(edit, segment, Position::integer(frame))?;
                }
            }
        }
        debug_assert_eq!(output.len(), count);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::{Position, RepeatPeriod};
    #[test]
    fn rational_clock_cancels_identity_rates_and_shared_divisors_before_multiplication() {
        let numerator = (1_i128 << 120) + 1;
        let denominator = 1_i128 << 80;
        let clock = Position::new(numerator, denominator).unwrap();
        assert_eq!(clock.rate(65536).unwrap(), clock);
        assert_eq!(clock.divide_rate(65536).unwrap(), clock);
        assert_eq!(
            clock.add(clock).unwrap(),
            Position::new(2 * numerator, denominator).unwrap()
        );
        assert_eq!(clock.rate(-65536).unwrap().neg().unwrap(), clock);
        assert_eq!(
            RepeatPeriod::new(clock)
                .unwrap()
                .phase(u64::MAX >> 1)
                .unwrap(),
            Position::new(1329227995783706947084192431097249793, denominator).unwrap()
        );
        assert!(clock.ceil().unwrap() < (1_u64 << 41));
    }
    fn timeline(
        start: i64,
        duration: u64,
        rate: i32,
        media_ticks: u64,
        scales: (u32, u32),
        movie_end: u64,
        repeat: bool,
    ) -> super::OpusTimeline {
        let edit = crate::atoms::elst::ElstEntry {
            segment_duration: duration,
            media_time: start,
            media_rate_int: (rate >> 16) as i16,
            media_rate_frac: rate as u16 as i16,
        };
        super::OpusTimeline::compile(
            Some(&[edit]),
            scales.0,
            scales.1,
            media_ticks,
            Some(movie_end),
            repeat,
            None,
        )
        .unwrap()
    }
    #[test]
    fn actual_sample_bounds_include_reverse_zero_without_sampling_exclusive_endpoints() {
        let media: Vec<_> = (10..490).map(|n| n as f32).collect();
        let reverse = timeline(479, 480, -65536, 480, (48000, 48000), 480, false);
        assert_eq!(
            reverse.render_interleaved(media.clone(), 1, 4096).unwrap(),
            media.iter().rev().copied().collect::<Vec<_>>()
        );
        let forward = timeline(0, 639, 196608, 479, (48000, 192000), 639, false);
        assert_eq!(
            forward
                .render_interleaved(media[..479].to_vec(), 1, 4096)
                .unwrap(),
            media[..479].iter().step_by(3).copied().collect::<Vec<_>>()
        );
        let invalid = crate::atoms::elst::ElstEntry {
            segment_duration: 481,
            media_time: 479,
            media_rate_int: -1,
            media_rate_frac: 0,
        };
        assert!(
            super::OpusTimeline::compile(
                Some(&[invalid]),
                48000,
                48000,
                480,
                Some(481),
                false,
                None
            )
            .unwrap_err()
            .to_string()
            .contains("actual global-grid sample")
        );
        // Valid media ends at1.5, not the rounded owned-PCM length2.
        let invalid = crate::atoms::elst::ElstEntry {
            segment_duration: 2,
            media_time: 2,
            media_rate_int: 0,
            media_rate_frac: -32768,
        };
        assert!(
            super::OpusTimeline::compile(Some(&[invalid]), 96000, 48000, 3, Some(2), false, None)
                .unwrap_err()
                .to_string()
                .contains("actual global-grid sample")
        );
    }
    #[test]
    fn repeated_grid_validates_later_phases_only_after_output_policy_and_keeps_result_private() {
        let valid = timeline(1, 7, -65536, 2, (48000, 240000), 20, true);
        assert_eq!(
            valid.render_interleaved(vec![10.0, 20.0], 1, 64).unwrap(),
            vec![20.0, 10.0, 14.0, 18.0]
        );
        let bad = timeline(1, 7, -65536, 2, (48000, 240000), 35, true);
        assert!(
            bad.render_interleaved(vec![10.0, 20.0], 1, 64)
                .unwrap_err()
                .to_string()
                .contains("actual global-grid sample")
        );
        let enormous = timeline(1, 7, -65536, 2, (48000, 240000), 1_u64 << 50, true);
        assert!(
            enormous
                .render_interleaved(vec![10.0, 20.0], 1, 64)
                .unwrap_err()
                .to_string()
                .contains("timeline PCM peak")
        );
        assert_eq!(
            valid.render_interleaved(vec![10.0, 20.0], 1, 64).unwrap(),
            vec![20.0, 10.0, 14.0, 18.0]
        );
    }
    #[test]
    fn compressed_composition_count_does_not_expand_into_per_sample_indices() {
        let stts = crate::atoms::SttsAtom {
            entries: vec![crate::atoms::stts::SampleDurationEntry {
                sample_count: u32::MAX,
                sample_delta: 1,
            }],
            total_duration: u64::from(u32::MAX),
        };
        let ctts = crate::atoms::CttsAtom {
            sample_count: u64::from(u32::MAX),
            has_nonzero_offsets: true,
            runs: vec![crate::atoms::ctts::CompositionOffsetRun {
                sample_count: u32::MAX,
                offset: Some(1),
            }],
            exceeds_presentation_limit: false,
        };
        let composition =
            super::Composition::compile(&stts, &ctts, 48000, u64::from(u32::MAX)).unwrap();
        assert_eq!(composition.spans.len(), 1);
        assert!(composition.sample(Position::ZERO).unwrap().is_none());
        assert_eq!(
            composition.sample(Position::integer(1)).unwrap().unwrap().0,
            Position::ZERO
        );
        let timeline = super::OpusTimeline::compile(
            None,
            48000,
            48000,
            u64::from(u32::MAX),
            Some(u64::from(u32::MAX)),
            false,
            Some(composition),
        )
        .unwrap();
        assert_eq!(timeline.output_frames(), u64::from(u32::MAX));
        // No enormous PCM/index allocation is required by compile; rendering
        // rejects a missing complete backing before any publication.
        assert!(timeline.render_interleaved(Vec::new(), 1, 64).is_err());
    }
    #[test]
    fn reordered_composition_maps_distinct_pcm_and_preserves_gap_policy() {
        let stts = crate::atoms::SttsAtom {
            entries: vec![crate::atoms::stts::SampleDurationEntry {
                sample_count: 2,
                sample_delta: 2,
            }],
            total_duration: 4,
        };
        let make = |offsets: [i64; 2]| crate::atoms::CttsAtom {
            sample_count: 2,
            has_nonzero_offsets: true,
            runs: offsets
                .into_iter()
                .map(|offset| crate::atoms::ctts::CompositionOffsetRun {
                    sample_count: 1,
                    offset: Some(offset),
                })
                .collect(),
            exceeds_presentation_limit: false,
        };
        let composition = super::Composition::compile(&stts, &make([2, -2]), 48000, 4).unwrap();
        let timeline =
            super::OpusTimeline::compile(None, 48000, 48000, 4, Some(4), false, Some(composition))
                .unwrap();
        assert_eq!(
            timeline
                .render_interleaved(vec![10., 20., 30., 40.], 1, 64)
                .unwrap(),
            vec![30., 40., 10., 20.]
        );
        let composition = super::Composition::compile(&stts, &make([1, 1]), 48000, 4).unwrap();
        let timeline =
            super::OpusTimeline::compile(None, 48000, 48000, 4, Some(4), false, Some(composition))
                .unwrap();
        assert_eq!(
            timeline
                .render_interleaved(vec![10., 20., 30., 40.], 1, 64)
                .unwrap(),
            vec![0., 10., 20., 30.]
        );
        assert!(
            super::Composition::compile(&stts, &make([0, -1]), 48000, 4)
                .unwrap_err()
                .to_string()
                .contains("overlap")
        );
    }
    #[test]
    fn negative_only_composition_overlap_is_invisible_but_visible_overlap_rejects() {
        let stts = crate::atoms::SttsAtom {
            entries: vec![crate::atoms::stts::SampleDurationEntry {
                sample_count: 3,
                sample_delta: 2,
            }],
            total_duration: 6,
        };
        let make = |offsets: [i64; 3]| crate::atoms::CttsAtom {
            sample_count: 3,
            has_nonzero_offsets: true,
            runs: offsets
                .into_iter()
                .map(|offset| crate::atoms::ctts::CompositionOffsetRun {
                    sample_count: 1,
                    offset: Some(offset),
                })
                .collect(),
            exceeds_presentation_limit: false,
        };
        // Both first packets present on [-6,-4), but still occupy distinct
        // decode positions. The later visible packet uses original PCM [4,6).
        let composition = super::Composition::compile(&stts, &make([-6, -8, 0]), 48000, 6).unwrap();
        assert_eq!(composition.spans.len(), 1);
        let timeline =
            super::OpusTimeline::compile(None, 48000, 48000, 6, Some(6), false, Some(composition))
                .unwrap();
        assert_eq!(
            timeline
                .render_interleaved(vec![10., 20., 30., 40., 50., 60.], 1, 64)
                .unwrap(),
            vec![0., 0., 0., 0., 50., 60.]
        );
        // An interval ending exactly at zero is also invisible, even if it
        // overlaps the negative portion of another interval that crosses zero.
        let composition = super::Composition::compile(&stts, &make([-2, -3, 0]), 48000, 6).unwrap();
        let timeline =
            super::OpusTimeline::compile(None, 48000, 48000, 6, Some(6), false, Some(composition))
                .unwrap();
        assert_eq!(
            timeline
                .render_interleaved(vec![10., 20., 30., 40., 50., 60.], 1, 64)
                .unwrap(),
            vec![40., 0., 0., 0., 50., 60.]
        );
        for offsets in [[-1, -2, 0], [0, -1, 0]] {
            let error = super::Composition::compile(&stts, &make(offsets), 48000, 6).unwrap_err();
            assert!(
                error.to_string().contains("overlap"),
                "{offsets:?}: {error}"
            );
        }
    }
    #[test]
    fn fractional_composition_disconnected_boundaries_hold_distinct_tail_values() {
        let stts = crate::atoms::SttsAtom {
            entries: vec![crate::atoms::stts::SampleDurationEntry {
                sample_count: 2,
                sample_delta: 2,
            }],
            total_duration: 4,
        };
        for (offsets, duration, expected) in [
            ([2, -2], 8, vec![30., 35., 40., 40., 10., 15., 20., 20.]),
            (
                [0, 1],
                10,
                vec![10., 15., 20., 20., 0., 0., 30., 35., 40., 40.],
            ),
        ] {
            let ctts = crate::atoms::CttsAtom {
                sample_count: 2,
                has_nonzero_offsets: true,
                runs: offsets
                    .into_iter()
                    .map(|offset| crate::atoms::ctts::CompositionOffsetRun {
                        sample_count: 1,
                        offset: Some(offset),
                    })
                    .collect(),
                exceeds_presentation_limit: false,
            };
            let composition = super::Composition::compile(&stts, &ctts, 48000, 4).unwrap();
            let edit = crate::atoms::elst::ElstEntry {
                segment_duration: duration,
                media_time: 0,
                media_rate_int: 0,
                media_rate_frac: -32768,
            };
            let timeline = super::OpusTimeline::compile(
                Some(&[edit]),
                48000,
                48000,
                4,
                Some(duration),
                false,
                Some(composition),
            )
            .unwrap();
            assert_eq!(
                timeline
                    .render_interleaved(vec![10., 20., 30., 40.], 1, 128)
                    .unwrap(),
                expected
            );
        }
    }
}
