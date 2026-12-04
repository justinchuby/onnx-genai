//! Immutable cache maps retain their actual Tensor backing through ordinary Rc owners.
//! Every replacement keeps only the one fixed initial/origin owner, never a
//! chain of preceding maps. Tensor payload stays with the graph's real owner.
use crate::ProcessorAllocationScope;
use onnx_genai_ort::MtpPastSnapshot;
use std::rc::Rc;

struct MapOwner {
    backing: MtpPastSnapshot,
    _origin_owner: Option<Rc<MapOwner>>,
}
#[derive(Clone)]
pub(super) struct CacheState {
    snapshot: MtpPastSnapshot,
    owner: Rc<MapOwner>,
}
impl CacheState {
    pub(super) fn snapshot(&self) -> &MtpPastSnapshot {
        &self.snapshot
    }
    pub(super) fn retained_bytes(&self) -> anyhow::Result<u64> {
        Ok(self.snapshot.payload_bytes()?)
    }
    fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.snapshot.shares_cache_storage(&self.owner.backing),
            "Native MTP cache no longer matches its retained cache map; restore its complete owning boundary"
        );
        Ok(())
    }
}
pub(super) struct CacheOwner {
    initial: CacheState,
    current: CacheState,
    scope: ProcessorAllocationScope,
}
impl CacheOwner {
    pub(super) fn new(
        scope: ProcessorAllocationScope,
        snapshot: MtpPastSnapshot,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            snapshot.is_empty(),
            "Native MTP map ownership must start at its actual empty runner boundary; import a complete funded capsule for nonempty state"
        );
        let owner = Rc::new(MapOwner {
            backing: snapshot.clone(),
            _origin_owner: None,
        });
        let initial = CacheState { snapshot, owner };
        Ok(Self {
            current: initial.clone(),
            initial,
            scope,
        })
    }
    pub(super) fn scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
    pub(super) fn is_initial(&self) -> bool {
        Rc::ptr_eq(&self.current.owner, &self.initial.owner)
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
    pub(super) fn adopt(&mut self, snapshot: MtpPastSnapshot) -> anyhow::Result<()> {
        anyhow::ensure!(
            snapshot.shares_runner_origin(&self.initial.snapshot),
            "Native MTP cache belongs to another actual runner; validate/import its full provider-bound state before installing it"
        );
        let owner = if snapshot.shares_cache_storage(&self.current.snapshot) {
            self.current.owner.clone()
        } else if snapshot.shares_cache_storage(&self.initial.snapshot) {
            self.initial.owner.clone()
        } else {
            Rc::new(MapOwner {
                backing: snapshot.clone(),
                _origin_owner: Some(self.initial.owner.clone()),
            })
        };
        self.current = CacheState { snapshot, owner };
        self.current.validate()
    }
    pub(super) fn imported(&self, snapshot: MtpPastSnapshot) -> anyhow::Result<CacheState> {
        anyhow::ensure!(
            snapshot.shares_runner_origin(&self.initial.snapshot),
            "Native MTP imported cache has another runner origin; preflight against this actual participant before reading"
        );
        let state = CacheState {
            snapshot: snapshot.clone(),
            owner: Rc::new(MapOwner {
                backing: snapshot,
                _origin_owner: Some(self.initial.owner.clone()),
            }),
        };
        state.validate()?;
        Ok(state)
    }
    pub(super) fn finish_reset(&mut self, snapshot: MtpPastSnapshot) -> anyhow::Result<()> {
        anyhow::ensure!(
            snapshot.shares_cache_storage(&self.initial.snapshot),
            "Native MTP private close did not restore its original empty map; keep its current backing and restore the complete undo boundary"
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
