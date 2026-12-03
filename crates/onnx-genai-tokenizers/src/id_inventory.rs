//! Canonical actual token-ID membership, independent of spelling count and output width.
use std::{convert::TryFrom, sync::Arc};
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenIdInventory {
    ids: Arc<[u32]>,
    prefix: usize,
}
impl TokenIdInventory {
    pub fn from_ids(ids: impl IntoIterator<Item = u32>) -> Self {
        let mut ids: Vec<_> = ids.into_iter().collect();
        ids.sort_unstable();
        ids.dedup();
        let prefix = ids
            .iter()
            .enumerate()
            .take_while(|(index, id)| u32::try_from(*index).ok() == Some(**id))
            .count();
        Self {
            ids: ids.into(),
            prefix,
        }
    }
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    pub fn contains(&self, id: u32) -> bool {
        self.position(id).is_some()
    }
    pub fn position(&self, id: u32) -> Option<usize> {
        self.ids.binary_search(&id).ok()
    }
    pub fn contiguous_prefix_len(&self) -> usize {
        self.prefix
    }
    pub fn maximum_id(&self) -> Option<u32> {
        self.ids.last().copied()
    }
    pub fn extent(&self) -> u64 {
        self.maximum_id().map_or(0, |id| u64::from(id) + 1)
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn holes_aliases_and_high_input_ids_do_not_allocate_by_span() {
        let ids = super::TokenIdInventory::from_ids([0, 1, 2, 2, 40, u32::MAX]);
        assert_eq!(ids.ids(), &[0, 1, 2, 40, u32::MAX]);
        assert_eq!(ids.len(), 5);
        assert_eq!(ids.contiguous_prefix_len(), 3);
        assert_eq!(ids.extent(), 1u64 << 32);
        assert!(ids.contains(40));
        assert!(!ids.contains(3));
    }
}
