// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use symphonia_core::util::bits;

use crate::atoms::decode_error;
use crate::atoms::{Atom, AtomHeader, AtomIterator, ReadAtom, Result};

/// Edit list entry.
#[allow(dead_code)]
#[derive(Debug)]
pub struct ElstEntry {
    pub segment_duration: u64,
    pub media_time: i64,
    pub media_rate_int: i16,
    pub media_rate_frac: i16,
}

/// Edit list atom.
#[allow(dead_code)]
#[derive(Debug)]
pub struct ElstAtom {
    pub entry_count: u32,
    pub flags: u32,
    pub entries: Vec<ElstEntry>,
    pub exceeds_presentation_limit: bool,
}

impl Atom for ElstAtom {
    fn read<R: ReadAtom>(it: &mut AtomIterator<R>, header: &AtomHeader) -> Result<Self> {
        let (version, flags) = it.read_extended_header()?;

        if version > 1 {
            return decode_error("isomp4 (elst): invalid elst version");
        }

        let entry_count = it.read_u32()?;

        // Bound retained edit metadata independently of sample/PCM admission.
        // Legacy codecs ignore edits; an oversized table is skipped rather than
        // imposing the selected Opus profile on an unrelated default track.
        let row_bytes = if version == 0 { 12_u64 } else { 20 };
        let needed = 8 + u64::from(entry_count) * row_bytes;
        if header.data_size().is_none_or(|size| size < needed) {
            return decode_error(
                "isomp4 (elst): entry count exceeds atom payload; repair edit-list size",
            );
        }
        const MAX_PRESENTATION_EDITS: u32 = 4096;
        let exceeds_presentation_limit = entry_count > MAX_PRESENTATION_EDITS;
        let mut entries = Vec::new();
        if !exceeds_presentation_limit {
            entries.try_reserve_exact(entry_count as usize).map_err(|_| {
                crate::opus::invalid("MP4 edit metadata allocation failed; reduce the edit count or free host memory")
            })?;
        }
        for _ in 0..if exceeds_presentation_limit {
            0
        } else {
            entry_count
        } {
            let (segment_duration, media_time) = match version {
                0 => (
                    u64::from(it.read_u32()?),
                    i64::from(bits::sign_extend_leq32_to_i32(it.read_u32()?, 32)),
                ),
                1 => (
                    it.read_u64()?,
                    bits::sign_extend_leq64_to_i64(it.read_u64()?, 64),
                ),
                _ => unreachable!(),
            };

            let media_rate_int = bits::sign_extend_leq16_to_i16(it.read_u16()?, 16);
            let media_rate_frac = bits::sign_extend_leq16_to_i16(it.read_u16()?, 16);

            entries.push(ElstEntry {
                segment_duration,
                media_time,
                media_rate_int,
                media_rate_frac,
            });
        }
        Ok(ElstAtom {
            entry_count,
            flags,
            entries,
            exceeds_presentation_limit,
        })
    }
}
