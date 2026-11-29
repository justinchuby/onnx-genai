// Copyright (c) 2026 Justin Chu.
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//! Independent per-request encoded packet-copy quota, not a process host ledger.
use std::{
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use symphonia_core::{errors::Result, packet::Packet};
#[derive(Debug, Clone, Copy)]
pub struct PacketStagingLimit(NonZeroUsize);
impl PacketStagingLimit {
    pub const APPLICATION_POLICY: Self = Self(NonZeroUsize::new(512 * 1024).unwrap());
    pub const fn new(bytes: NonZeroUsize) -> Self {
        Self(bytes)
    }
    pub const fn bytes(self) -> usize {
        self.0.get()
    }
}
struct Quota {
    limit: usize,
    live: AtomicUsize,
}
#[derive(Clone)]
pub struct PacketBudget(Arc<Quota>);
impl PacketBudget {
    pub fn new(limit: PacketStagingLimit) -> Self {
        Self(Arc::new(Quota {
            limit: limit.bytes(),
            live: AtomicUsize::new(0),
        }))
    }
    pub fn live_bytes(&self) -> usize {
        self.0.live.load(Ordering::Acquire)
    }
    pub(crate) fn reserve(&self, bytes: usize) -> Result<Permit> {
        self.0.live.fetch_update(Ordering::AcqRel,Ordering::Acquire,|live|live.checked_add(bytes).filter(|n|*n<=self.0.limit))
            .map_err(|live|crate::opus::invalid(format!("MP4 encoded packet staging requires {bytes} bytes with {live} already live, exceeding packet_staging_bytes={}; raise the independent encoded-packet quota or shorten/repacketize this source (allocation has not started)",self.0.limit)))?;
        Ok(Permit {
            quota: self.clone(),
            bytes,
        })
    }
}
pub(crate) struct Permit {
    quota: PacketBudget,
    bytes: usize,
}
impl Drop for Permit {
    fn drop(&mut self) {
        self.quota.0.live.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
/// Funds the original packet backing delivered by this reader until it drops.
/// Field order frees its Box before releasing the permit, including decode errors.
/// Explicit external copies are separate allocations outside this quota domain.
pub struct OwnedPacket {
    packet: Packet,
    _permit: Permit,
}
impl OwnedPacket {
    pub fn packet(&self) -> &Packet {
        &self.packet
    }
}

pub(crate) trait Admission {
    type Grant;
    type Output;
    fn reserve(&self, bytes: usize) -> Result<Self::Grant>;
    fn wrap(packet: Packet, grant: Self::Grant) -> Self::Output;
}
pub(crate) struct Unbudgeted;
impl Admission for Unbudgeted {
    type Grant = ();
    type Output = Packet;
    fn reserve(&self, _bytes: usize) -> Result<()> {
        Ok(())
    }
    fn wrap(packet: Packet, _grant: ()) -> Packet {
        packet
    }
}
impl Admission for &PacketBudget {
    type Grant = Permit;
    type Output = OwnedPacket;
    fn reserve(&self, bytes: usize) -> Result<Permit> {
        PacketBudget::reserve(self, bytes)
    }
    fn wrap(packet: Packet, grant: Permit) -> OwnedPacket {
        OwnedPacket {
            packet,
            _permit: grant,
        }
    }
}
