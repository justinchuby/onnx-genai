// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::atoms::{Atom, AtomHeader, AtomIterator, ReadAtom, Result, decode_error};

/// Validated composition runs; no count-controlled metadata allocation.
#[derive(Debug)]
pub struct CttsAtom {
    pub sample_count: u64,
    pub has_nonzero_offsets: bool,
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
        }
        Ok(Self {
            sample_count,
            has_nonzero_offsets,
        })
    }
}
