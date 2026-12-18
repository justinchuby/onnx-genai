//! Canonical actual token-ID membership, independent of spelling count and output width.
use std::sync::Arc;

/// Sorted, unique original token IDs. Gaps do not consume storage.
/// A vocabulary entry does not by itself authorize generation of the ID.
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
        let index = id as usize;
        if index < self.prefix {
            return Some(index);
        }
        self.ids[self.prefix..]
            .binary_search(&id)
            .ok()
            .map(|offset| self.prefix + offset)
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
        assert_eq!(ids.position(0), Some(0));
        assert_eq!(ids.position(2), Some(2));
        assert_eq!(ids.position(3), None);
        assert_eq!(ids.position(40), Some(3));
        assert_eq!(ids.position(u32::MAX), Some(4));
    }
}
