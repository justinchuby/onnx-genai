//! A map's original metadata admission remains attached to that exact map.
//! Every replacement keeps only the one fixed initial/origin owner, never a
//! chain of preceding maps. Tensor payload stays with the graph's real owner.
use super::funded_owner::FundedRc;
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::Context;
use onnx_genai_ort::MtpPastSnapshot;
use std::rc::Rc;

struct MapOwner {
    backing: MtpPastSnapshot,
    _origin_owner: Option<FundedRc<MapOwner>>,
    // Last: both the map and fixed origin backing die before their funding.
    _descriptors: Rc<ProcessorExternalAdmission>,
}
#[derive(Clone)]
pub(super) struct CacheState {
    snapshot: MtpPastSnapshot,
    owner: FundedRc<MapOwner>,
}
impl CacheState {
    pub(super) fn snapshot(&self) -> &MtpPastSnapshot {
        &self.snapshot
    }
    pub(super) fn retained_bytes(&self) -> anyhow::Result<u64> {
        let origin = self
            .owner
            ._origin_owner
            .as_ref()
            .map_or(0, |owner| owner._descriptors.bytes());
        self.snapshot
            .payload_bytes()?
            .checked_add(self.owner._descriptors.bytes())
            .and_then(|bytes| bytes.checked_add(origin))
            .context("Native MTP retained cache charge overflows")
    }
    fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.snapshot.shares_cache_storage(&self.owner.backing),
            "Native MTP cache no longer matches its original map admission; restore a complete funded boundary"
        );
        Ok(())
    }
}
/// Affine reservation for precisely one replacement map/header.
pub(super) struct NextMapCredit(ProcessorExternalAdmission);
pub(super) struct CacheOwner {
    initial: CacheState,
    current: CacheState,
    scope: ProcessorAllocationScope,
    replacement_bytes: u64,
}
impl CacheOwner {
    pub(super) fn new(
        scope: ProcessorAllocationScope,
        snapshot: MtpPastSnapshot,
        map_bytes: u64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            snapshot.is_empty(),
            "Native MTP map ownership must start at its actual empty runner boundary; import a complete funded capsule for nonempty state"
        );
        let owner_bytes =
            u64::try_from(std::mem::size_of::<MapOwner>() + 2 * std::mem::size_of::<usize>())?;
        let replacement_bytes = map_bytes
            .checked_add(owner_bytes)
            .context("Native MTP cache owner metadata overflows; reduce declared cache ports")?;
        let initial_bytes = replacement_bytes
            .checked_add(u64::try_from(2 * std::mem::size_of::<usize>())?)
            .context("Native MTP initial origin metadata overflows; reduce declared cache ports")?;
        let descriptors = scope.reserve_external(initial_bytes, ProcessorAllocationRole::SemanticState)
            .context("admit Native MTP original empty cache/origin metadata; release Host headroom before creating this participant")?;
        let owner = {
            let owner_credit = Rc::new(descriptors);
            FundedRc::new(
                owner_credit.clone(),
                MapOwner {
                    backing: snapshot.clone(),
                    _origin_owner: None,
                    _descriptors: owner_credit,
                },
            )?
        };
        let initial = CacheState { snapshot, owner };
        Ok(Self {
            current: initial.clone(),
            initial,
            scope,
            replacement_bytes,
        })
    }
    pub(super) fn scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
    pub(super) fn is_initial(&self) -> bool {
        FundedRc::ptr_eq(&self.current.owner, &self.initial.owner)
            && self
                .current
                .snapshot
                .shares_cache_storage(&self.initial.snapshot)
            && self.current.snapshot.len() == self.initial.snapshot.len()
    }
    pub(super) fn initial(&self) -> CacheState {
        self.initial.clone()
    }
    pub(super) fn capture(&self) -> anyhow::Result<CacheState> {
        self.current.validate()?;
        Ok(self.current.clone())
    }
    pub(super) fn prepare_map(&self) -> anyhow::Result<NextMapCredit> {
        Ok(NextMapCredit(self.scope.reserve_external(self.replacement_bytes, ProcessorAllocationRole::SemanticState)
            .context("admit Native MTP replacement map before its head forward; release Host headroom or reduce its cache inventory")?))
    }
    // Credit comes before backing so every failure drops backing before refund.
    pub(super) fn adopt(
        &mut self,
        credit: NextMapCredit,
        snapshot: MtpPastSnapshot,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            snapshot.shares_runner_origin(&self.initial.snapshot),
            "Native MTP cache belongs to another actual runner; validate/import its full provider-bound state before installing it"
        );
        let owner = if snapshot.shares_cache_storage(&self.current.snapshot) {
            self.current.owner.clone()
        } else if snapshot.shares_cache_storage(&self.initial.snapshot) {
            self.initial.owner.clone()
        } else {
            {
                let owner_credit = Rc::new(credit.0);
                FundedRc::new(
                    owner_credit.clone(),
                    MapOwner {
                        backing: snapshot.clone(),
                        _origin_owner: Some(self.initial.owner.clone()),
                        _descriptors: owner_credit,
                    },
                )?
            }
        };
        self.current = CacheState { snapshot, owner };
        self.current.validate()
    }
    pub(super) fn imported(
        &self,
        credit: NextMapCredit,
        snapshot: MtpPastSnapshot,
    ) -> anyhow::Result<CacheState> {
        anyhow::ensure!(
            snapshot.shares_runner_origin(&self.initial.snapshot),
            "Native MTP imported cache has another runner origin; preflight against this actual participant before reading"
        );
        let state = CacheState {
            snapshot: snapshot.clone(),
            owner: {
                let owner_credit = Rc::new(credit.0);
                FundedRc::new(
                    owner_credit.clone(),
                    MapOwner {
                        backing: snapshot,
                        _origin_owner: Some(self.initial.owner.clone()),
                        _descriptors: owner_credit,
                    },
                )?
            },
        };
        state.validate()?;
        Ok(state)
    }
    pub(super) fn finish_reset(&mut self, snapshot: MtpPastSnapshot) -> anyhow::Result<()> {
        anyhow::ensure!(
            snapshot.shares_cache_storage(&self.initial.snapshot),
            "Native MTP private close did not restore its original empty map; keep its current funding and restore the complete undo boundary"
        );
        self.current = self.initial.clone();
        Ok(())
    }
    pub(super) fn restore(&mut self, state: CacheState) -> anyhow::Result<()> {
        state.validate()?;
        anyhow::ensure!(
            state.snapshot.shares_runner_origin(&self.initial.snapshot),
            "Native MTP undo cache has a foreign runner origin; restore the owning participant before retrying"
        );
        self.current = state;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
