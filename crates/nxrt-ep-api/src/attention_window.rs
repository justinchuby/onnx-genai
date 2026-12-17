use nxrt_ir::Node;

use crate::{EpError, Result};

pub fn validate_attention_head_attributes(
    opset: u64,
    q_rank: Option<usize>,
    q_heads: bool,
    kv_heads: bool,
) -> Result<()> {
    if opset >= 25 && q_rank == Some(4) && (q_heads || kv_heads) {
        return Err(EpError::KernelFailed(
            "Attention: q_num_heads and kv_num_heads are not valid for 4D Q at opset 25 or later; remove both attributes and use the head dimensions from Q and K".into(),
        ));
    }
    Ok(())
}

/// Inclusive, independent bounds relative to the absolute query position.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionWindow {
    pub left: Option<i64>,
    pub right: Option<i64>,
}

impl AttentionWindow {
    pub fn from_node(node: &Node, opset: u64) -> Result<Self> {
        let bound = |name| match node.attr(name) {
            None => Ok(None),
            Some(_) if opset < 25 => Err(EpError::KernelFailed(format!(
                "Attention: {name} requires opset 25 or later; remove it from this opset-{opset} node"
            ))),
            Some(attr) => match attr.as_int() {
                Some(-1) => Ok(None),
                Some(value) if value >= 0 => Ok(Some(value)),
                _ => Err(EpError::KernelFailed(format!(
                    "Attention: invalid {name}={attr:?}; set it to the integer -1 (unbounded) or a nonnegative integer"
                ))),
            },
        };
        Ok(Self {
            left: bound("left_window_size")?,
            right: bound("right_window_size")?,
        })
    }

    pub const fn is_active(self) -> bool {
        self.left.is_some() || self.right.is_some()
    }

    /// True when a padded fixed-capacity KV binding can safely derive the valid
    /// attended length from the attention mask frontier.
    ///
    /// Unwindowed attention always satisfies this. Causal left-window attention
    /// (`is_causal = 1` with no `right_window_size`) also satisfies it because
    /// the query's absolute position is `dev_len - q_seq + i`, which depends
    /// only on the mask frontier and `q_seq`, and the causal right boundary
    /// coincides with the padding frontier on the last query row. Non-causal
    /// windows and explicit right windows can attend beyond the last query row
    /// or shift the frontier semantics, so they keep logical past extents.
    pub const fn allows_capacity_mask_frontier(self, is_causal: bool) -> bool {
        !self.is_active() || (is_causal && self.right.is_none())
    }

    /// Half-open intersection with the valid key interval; an empty row has
    /// equal endpoints. A negative query position is meaningful for external KV.
    pub fn key_range(self, position: i64, valid_keys: usize, causal: bool) -> (usize, usize) {
        let clip = |index: i64| (index.max(0) as u64).min(valid_keys as u64) as usize;
        let start = self
            .left
            .map_or(0, |left| clip(position.saturating_sub(left)));
        let right = if causal { Some(0) } else { self.right };
        let end = right.map_or(valid_keys, |right| {
            clip(position.saturating_add(right).saturating_add(1))
        });
        (start.min(end), end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};

    #[test]
    fn attention25_validates_window_attrs_at_schema_boundary() {
        let mut node = Node::new(NodeId(0), "Attention", vec![], vec![]);
        assert!(!AttentionWindow::from_node(&node, 24).unwrap().is_active());
        node.attributes
            .insert("left_window_size".into(), Attribute::Int(-1));
        assert!(
            AttentionWindow::from_node(&node, 24)
                .unwrap_err()
                .to_string()
                .contains("requires opset 25")
        );
        assert!(!AttentionWindow::from_node(&node, 25).unwrap().is_active());
        for invalid in [Attribute::Int(-2), Attribute::Float(1.0)] {
            node.attributes.insert("right_window_size".into(), invalid);
            assert!(
                AttentionWindow::from_node(&node, 25)
                    .unwrap_err()
                    .to_string()
                    .contains("invalid right_window_size")
            );
        }
    }

    #[test]
    fn allows_capacity_mask_frontier_distinguishes_causal_left_window() {
        let none = AttentionWindow::default();
        assert!(none.allows_capacity_mask_frontier(false));
        assert!(none.allows_capacity_mask_frontier(true));

        let left_only = AttentionWindow {
            left: Some(127),
            right: None,
        };
        assert!(left_only.allows_capacity_mask_frontier(true));
        assert!(!left_only.allows_capacity_mask_frontier(false));

        let with_right = AttentionWindow {
            left: Some(127),
            right: Some(0),
        };
        assert!(!with_right.allows_capacity_mask_frontier(true));
        assert!(!with_right.allows_capacity_mask_frontier(false));

        let right_only = AttentionWindow {
            left: None,
            right: Some(4),
        };
        assert!(!right_only.allows_capacity_mask_frontier(true));
        assert!(!right_only.allows_capacity_mask_frontier(false));
    }
}
