// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::atoms::{Atom, AtomHeader, AtomIterator, ReadAtom, Result, decode_error};

/// Bound retained canonical runs independently of the advertised sample count.
pub const MAX_COMPOSITION_RUNS: usize = 4096;
#[derive(Debug)]
pub struct CompositionOffsetRun {
    pub sample_count: u32,
    /// None is version1 INT32_MIN: decode for reference, never output.
    pub offset: Option<i64>,
}
/// Validated composition runs. Large unselected tables are scanned but not retained.
#[derive(Debug)]
pub struct CttsAtom {
    pub sample_count: u64,
    pub has_nonzero_offsets: bool,
    pub runs: Vec<CompositionOffsetRun>,
    pub exceeds_presentation_limit: bool,
}
impl Atom for CttsAtom {
    fn read<R: ReadAtom>(it: &mut AtomIterator<R>, header: &AtomHeader) -> Result<Self> {
        let (version, flags) = it.read_extended_header()?;
        if version > 1 || flags != 0 {
            return decode_error(
                "isomp4 (ctts): invalid version/flags; use version 0 or 1 with zero flags",
            );
        }
        let count = it.read_u32()?;
        if header
            .data_size()
            .is_none_or(|n| n < 8 + u64::from(count) * 8)
        {
            return decode_error(
                "isomp4 (ctts): entry count exceeds atom payload; repair composition run table",
            );
        }
        let exceeds_presentation_limit = u64::from(count) > MAX_COMPOSITION_RUNS as u64;
        let mut runs = Vec::new();
        if !exceeds_presentation_limit {
            runs.try_reserve_exact(count as usize).map_err(|_| symphonia_core::errors::Error::DecodeError("isomp4 (ctts): composition metadata allocation failed; reduce runs or free Host memory"))?;
        }
        let mut sample_count = 0u64;
        let mut has_nonzero_offsets = false;
        for _ in 0..count {
            let samples = it.read_u32()?;
            let offset = it.read_u32()?;
            sample_count = sample_count.checked_add(u64::from(samples)).ok_or(
                symphonia_core::errors::Error::DecodeError(
                    "isomp4 (ctts): total sample count overflows; shorten composition table",
                ),
            )?;
            has_nonzero_offsets |= offset != 0;
            if !exceeds_presentation_limit && samples != 0 {
                runs.push(CompositionOffsetRun {
                    sample_count: samples,
                    offset: if version == 1 && offset == 0x8000_0000 {
                        None
                    } else {
                        Some(if version == 0 {
                            i64::from(offset)
                        } else {
                            i64::from(offset as i32)
                        })
                    },
                });
            }
        }
        Ok(Self {
            sample_count,
            has_nonzero_offsets,
            runs,
            exceeds_presentation_limit,
        })
    }
}
