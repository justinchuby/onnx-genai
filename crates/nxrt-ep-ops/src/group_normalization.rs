//! Shared GroupNormalization capability guard for native EP implementations.

use nxrt_ir::Node;

/// Reject unsupported accumulation precision at claim time and kernel construction.
pub fn unsupported_stash(node: &Node, opset: u64) -> Option<String> {
    if opset < 21 {
        return None;
    }
    let stash = match node.attr("stash_type") {
        None => 1,
        Some(attribute) => match attribute.as_int() {
            Some(value) => value,
            None => {
                return Some(
                    "GroupNormalization stash_type must be an integer; use FLOAT stash_type=1"
                        .into(),
                );
            }
        },
    };
    (stash != 1).then(|| format!(
        "GroupNormalization stash_type={stash} is unsupported by this EP (only FLOAT stash_type=1 is implemented); retain the source opset or choose an EP that supports the requested accumulation precision"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};

    #[test]
    fn group_normalization_stash_is_opset_gated_and_actionable() {
        let mut node = Node::new(NodeId(0), "GroupNormalization", vec![], vec![]);
        assert!(unsupported_stash(&node, 18).is_none());
        assert!(unsupported_stash(&node, 21).is_none());
        for stash in [0, 10, 11] {
            node.attributes
                .insert("stash_type".into(), Attribute::Int(stash));
            assert!(unsupported_stash(&node, 20).is_none());
            let reason = unsupported_stash(&node, 21).unwrap();
            assert!(reason.contains(&format!("stash_type={stash}")));
            assert!(reason.contains("only FLOAT stash_type=1"));
        }
        node.attributes
            .insert("stash_type".into(), Attribute::Int(1));
        assert!(unsupported_stash(&node, 29).is_none());
        node.attributes
            .insert("stash_type".into(), Attribute::String(b"FLOAT".to_vec()));
        assert!(
            unsupported_stash(&node, 21)
                .unwrap()
                .contains("must be an integer")
        );
    }
}
