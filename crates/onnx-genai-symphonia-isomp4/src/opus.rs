// Copyright (c) 2026 Justin Chu.
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//! Complete-file Opus presentation over explicit rational movie/media clocks.
mod timeline;
use crate::atoms::TrakAtom;
use onnx_genai_symphonia_mkv::opus::{HeaderInfo, packet_info};
use std::{num::NonZero, ops::Range};
use symphonia_core::{
    codecs::{CodecParameters, audio::well_known::CODEC_ID_OPUS},
    errors::{Error, Result},
    formats::Track,
    packet::Packet,
    units::{Duration, TimeBase, Timestamp},
};
pub use timeline::OpusTimeline;

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::IoError(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn frames(ticks: u64, scale: u32, field: &str) -> Result<u64> {
    let product = u128::from(ticks) * 48_000;
    if scale == 0 || product % u128::from(scale) != 0 {
        return Err(invalid(format!(
            "MP4 Opus {field}={ticks} at timescale={scale} is not sample-exact at 48000 Hz; export an exact sample clock or convert to WAV"
        )));
    }
    u64::try_from(product / u128::from(scale)).map_err(|_| {
        invalid(format!(
            "MP4 Opus {field} exceeds the supported frame range; shorten the recording"
        ))
    })
}

pub(crate) struct Presentation {
    track: u32,
    scale: u32,
    clip: Range<u64>,
    timeline: Option<std::sync::Arc<OpusTimeline>>,
    cursor: u64,
    valid: u64,
    packets: u32,
    expected_packets: u32,
}
impl Presentation {
    pub(crate) fn configure(
        track: &mut Track,
        trak: &TrakAtom,
        movie_scale: u32,
        movie_duration: u64,
        fragmented: bool,
    ) -> Result<Option<Self>> {
        let Some(CodecParameters::Audio(params)) = track.codec_params.as_mut() else {
            return Ok(None);
        };
        if params.codec != CODEC_ID_OPUS {
            return Ok(None);
        }
        let fail = |reason: &str| {
            invalid(format!(
                "MP4 Opus track {} {reason}; use a complete nonfragmented recording with finite rational-clock edits, or convert to WAV",
                track.id
            ))
        };
        if fragmented {
            return Err(fail("uses unsupported fragmented presentation"));
        }
        let header = HeaderInfo::parse(
            params
                .extra_data
                .as_deref()
                .ok_or_else(|| fail("has no canonical dOps identification header"))?,
        )?;
        let table = &trak.mdia.minf.stbl;
        let extra = params
            .extra_data
            .as_deref()
            .ok_or_else(|| fail("has no canonical dOps header"))?;
        // HeaderInfo has validated length and the supported fully routed family.
        let coded = if extra[18] == 0 {
            u32::from(extra[9])
        } else {
            u32::from(extra[19]) + u32::from(extra[20])
        };
        if table.stsd.audio_sample_entry_channels() != Some(coded) {
            return Err(fail(
                "sample-entry channelcount disagrees with dOps stream/coupled counts",
            ));
        }
        if let Some(ctts) = &table.composition_offsets {
            if ctts.exceeds_presentation_limit {
                return Err(fail("exceeds the 4096-run composition metadata limit"));
            }
            if ctts.sample_count != u64::from(table.stsz.sample_count) {
                return Err(fail(
                    "composition sample count disagrees with complete media sample count",
                ));
            }
        }
        if table
            .stsc
            .entries
            .iter()
            .any(|entry| entry.sample_desc_index != 1)
        {
            return Err(fail("changes its sample description"));
        }
        let edits = trak.edts.as_ref().and_then(|edit| edit.elst.as_ref());
        if edits.is_some_and(|edits| edits.exceeds_presentation_limit) {
            return Err(fail("exceeds the 4096-entry presentation metadata limit"));
        }
        if edits.is_some_and(|edits| edits.flags > 1) {
            return Err(fail(
                "uses reserved edit-list flags; set flags to 0 or finite-repeat bit 1",
            ));
        }
        let scale = trak.mdia.mdhd.timescale.get();
        let composition = table
            .composition_offsets
            .as_ref()
            .filter(|ctts| ctts.has_nonzero_offsets)
            .map(|ctts| {
                timeline::Composition::compile(&table.stts, ctts, scale, trak.mdia.mdhd.duration)
            })
            .transpose()
            .map_err(|source| {
                invalid(format!(
                    "MP4 Opus track {} composition preflight: {source}",
                    track.id
                ))
            })?;
        let timeline = OpusTimeline::compile(
            edits.map(|edits| edits.entries.as_slice()),
            scale,
            movie_scale,
            table.stts.total_duration,
            Some(movie_duration),
            edits.is_some_and(|edits| edits.flags & 1 != 0),
            composition,
        )?;
        let length = timeline.output_frames();
        // Integer unit-rate cuts keep their original packet-trim fast path.
        // Other affine/empty edits decode complete media once, then render.
        let (clip, timeline) = if let Some(source) = timeline.unit_range() {
            (source, None)
        } else {
            (
                0..timeline.media_frames(),
                Some(std::sync::Arc::new(timeline)),
            )
        };
        let count = table
            .stts
            .entries
            .iter()
            .try_fold(0_u32, |n, e| n.checked_add(e.sample_count))
            .ok_or_else(|| fail("sample count overflows"))?;
        if count == 0 || count != table.stsz.sample_count {
            return Err(fail(
                "edit exceeds its complete media range or sample tables disagree",
            ));
        }
        params
            .with_sample_rate(48_000)
            .with_channels(header.channels)
            .with_max_frames_per_packet(5760);
        track.time_base = Some(TimeBase::from_recip(
            NonZero::new(48_000).expect("constant nonzero clock"),
        ));
        track.num_frames = Some(length);
        track.duration = Some(Duration::new(length));
        track.start_ts = Timestamp::new(0);
        // dOps preSkip is informative for full playback. The edit owns every
        // cut; setting delay here would invite a second automatic header skip.
        track.delay = None;
        track.padding = None;
        Ok(Some(Self {
            track: track.id,
            scale,
            clip,
            timeline,
            cursor: 0,
            valid: 0,
            packets: 0,
            expected_packets: count,
        }))
    }
    pub(crate) fn timeline(&self) -> Option<std::sync::Arc<OpusTimeline>> {
        self.timeline.clone()
    }
    pub(crate) fn track(&self) -> u32 {
        self.track
    }
    pub(crate) fn packet(&mut self, packet: &mut Packet) -> Result<()> {
        let raw = packet_info(&packet.data)?.raw_frames() as u64;
        let ts = u64::try_from(packet.pts.get())
            .map_err(|_| invalid("MP4 Opus negative coded timestamp; repair stts"))?;
        let ts = frames(ts, self.scale, "packet timestamp")?;
        let next = self
            .packets
            .checked_add(1)
            .ok_or_else(|| invalid("MP4 Opus packet counter overflow"))?;
        let declared = if next == self.expected_packets {
            timeline::Position::ticks(packet.dur.get(), self.scale)?.ceil()?
        } else {
            frames(packet.dur.get(), self.scale, "packet duration")?
        };
        // Only the final sample may signal fewer valid frames than its raw TOC.
        if ts != self.cursor
            || declared == 0
            || declared > raw
            || next > self.expected_packets
            || (next != self.expected_packets && declared != raw)
        {
            return Err(invalid(format!(
                "MP4 Opus track {} packet {next} clock/duration disagrees with raw TOC: timestamp={ts}, cursor={}, duration={declared}, raw={raw}; repair the sample tables",
                self.track, self.cursor
            )));
        }
        let end = self
            .cursor
            .checked_add(raw)
            .ok_or_else(|| invalid("MP4 Opus raw cursor overflow"))?;
        let start_cut = self.clip.start.saturating_sub(self.cursor).min(raw);
        let valid_end = self.clip.end.saturating_sub(self.cursor).min(raw);
        let valid = valid_end.saturating_sub(start_cut);
        packet.pts = Timestamp::new(
            i64::try_from(self.cursor)
                .map_err(|_| invalid("MP4 Opus timestamp exceeds signed range"))?,
        );
        packet.dts = packet.pts;
        packet.dur = Duration::new(valid);
        packet.trim_start = Duration::new(start_cut);
        packet.trim_end = Duration::new(raw - start_cut - valid);
        self.valid = self
            .valid
            .checked_add(valid)
            .ok_or_else(|| invalid("MP4 Opus valid-frame counter overflow"))?;
        self.cursor = end;
        self.packets = next;
        Ok(())
    }
    pub(crate) fn finish(&self) -> Result<()> {
        if self.packets != self.expected_packets
            || self.cursor < self.clip.end
            || self.valid != self.clip.end - self.clip.start
        {
            return Err(invalid(format!(
                "MP4 Opus track {} ended before its declared complete edit: packets {}/{}, valid frames {}/{}; supply a complete recording",
                self.track,
                self.packets,
                self.expected_packets,
                self.valid,
                self.clip.end - self.clip.start
            )));
        }
        Ok(())
    }
}
