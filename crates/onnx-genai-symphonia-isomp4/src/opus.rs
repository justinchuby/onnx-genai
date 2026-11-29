// Copyright (c) 2026 Justin Chu.
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//! Complete-file, one unit-rate edit. All PCM cuts belong to this packet contract.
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
                "MP4 Opus track {} {reason}; use a complete nonfragmented recording with one sample-exact unit-rate edit, or convert to WAV",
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
        if table.has_composition_offsets {
            return Err(fail("uses unsupported composition offsets"));
        }
        if table
            .stsc
            .entries
            .iter()
            .any(|entry| entry.sample_desc_index != 1)
        {
            return Err(fail("changes its sample description"));
        }
        let edits = trak
            .edts
            .as_ref()
            .and_then(|edit| edit.elst.as_ref())
            .ok_or_else(|| fail("has no edit list"))?;
        if edits.entry_count != 1 {
            return Err(fail(
                "requires exactly one edit; multiple/empty timelines are unsupported",
            ));
        }
        let edit = edits
            .first
            .as_ref()
            .ok_or_else(|| fail("has an empty edit list"))?;
        if edit.media_time < 0
            || edit.segment_duration == 0
            || edit.media_rate_int != 1
            || edit.media_rate_frac != 0
        {
            return Err(fail(
                "has an unsupported empty, implicit-duration, dwell or non-unit-rate edit",
            ));
        }
        let scale = trak.mdia.mdhd.timescale.get();
        let start = frames(edit.media_time as u64, scale, "elst.media_time")?;
        let length = frames(edit.segment_duration, movie_scale, "elst.segment_duration")?;
        let end = start
            .checked_add(length)
            .ok_or_else(|| fail("edit end overflows"))?;
        let media = frames(table.stts.total_duration, scale, "stts.total_duration")?;
        let count = table
            .stts
            .entries
            .iter()
            .try_fold(0_u32, |n, e| n.checked_add(e.sample_count))
            .ok_or_else(|| fail("sample count overflows"))?;
        if length == 0 || end > media || count == 0 || count != table.stsz.sample_count {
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
            clip: start..end,
            cursor: 0,
            valid: 0,
            packets: 0,
            expected_packets: count,
        }))
    }
    pub(crate) fn track(&self) -> u32 {
        self.track
    }
    pub(crate) fn packet(&mut self, packet: &mut Packet) -> Result<()> {
        let raw = packet_info(&packet.data)?.raw_frames() as u64;
        let ts = u64::try_from(packet.pts.get())
            .map_err(|_| invalid("MP4 Opus negative coded timestamp; repair stts"))?;
        let ts = frames(ts, self.scale, "packet timestamp")?;
        let declared = frames(packet.dur.get(), self.scale, "packet duration")?;
        let next = self
            .packets
            .checked_add(1)
            .ok_or_else(|| invalid("MP4 Opus packet counter overflow"))?;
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
