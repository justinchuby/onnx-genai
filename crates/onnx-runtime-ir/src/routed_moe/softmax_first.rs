//! Shared private operator contract, independent of target launch limits.
use crate::{Attribute, Node};
use std::num::NonZeroUsize;

pub const OP: &str = "AffineSoftmaxFirstMoE";

#[derive(Debug)]
pub struct AffineBank {
    block: NonZeroUsize,
    zero: u8,
}
impl AffineBank {
    pub fn block(&self) -> NonZeroUsize {
        self.block
    }
    pub fn zero(&self) -> u8 {
        self.zero
    }
}
#[derive(Debug)]
pub struct Attributes {
    pub k: NonZeroUsize,
    pub first: AffineBank,
    pub down: AffineBank,
}
impl Attributes {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        if node.attributes.len() != 5
            || node.attributes.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "k" | "first_block" | "first_zero" | "down_block" | "down_zero"
                )
            })
        {
            return Err(format!(
                "{OP}: expected k and two affine block/zero pairs; remove unsupported attributes"
            ));
        }
        let positive = |key| {
            node.attr(key)
                .and_then(Attribute::as_int)
                .and_then(|v| usize::try_from(v).ok())
                .and_then(NonZeroUsize::new)
                .ok_or_else(|| {
                    format!(
                        "{OP}: {key} must be a positive INT64; bind valid routing/bank metadata"
                    )
                })
        };
        let bank = |block, zero| -> Result<AffineBank, String> {
            let value = node
                .attr(zero)
                .and_then(Attribute::as_int)
                .and_then(|v| u8::try_from(v).ok())
                .filter(|&v| v <= 15)
                .ok_or_else(|| format!("{OP}: {zero} must be a UINT4 zero point in 0..=15"))?;
            Ok(AffineBank {
                block: positive(block)?,
                zero: value,
            })
        };
        Ok(Self {
            k: positive("k")?,
            first: bank("first_block", "first_zero")?,
            down: bank("down_block", "down_zero")?,
        })
    }
}

/// Logical dimensions proved by the shared topology matcher. Targets impose
/// physical workspace/launch bounds separately through declared admission.
#[derive(Clone, Copy, Debug)]
pub struct DispatchGeometry {
    pub tokens: usize,
    pub k: usize,
    pub experts: usize,
    pub hidden: usize,
    pub intermediate: usize,
}
impl DispatchGeometry {
    pub fn checked_routes(self) -> Option<usize> {
        let Self {
            tokens,
            k,
            experts,
            hidden,
            intermediate,
        } = self;
        if k == 0 || k > experts || hidden == 0 || intermediate == 0 {
            return None;
        }
        let routes = tokens.checked_mul(k)?;
        for count in [
            tokens.checked_mul(hidden)?,
            tokens.checked_mul(experts)?,
            routes.checked_mul(intermediate)?,
            experts
                .checked_mul(2)?
                .checked_mul(intermediate)?
                .checked_mul(hidden)?,
        ] {
            std::alloc::Layout::array::<f32>(count).ok()?;
        }
        Some(routes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NodeId;
    fn node() -> Node {
        let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
        node.attributes = [
            ("k", 2),
            ("first_block", 16),
            ("first_zero", 7),
            ("down_block", 16),
            ("down_zero", 7),
        ]
        .into_iter()
        .map(|(name, value)| (name.into(), Attribute::Int(value)))
        .collect();
        node
    }
    #[test]
    fn attributes_prove_positive_blocks_and_nibble_zero_points() {
        let parsed = Attributes::from_node(&node()).unwrap();
        assert_eq!(
            (
                parsed.k.get(),
                parsed.first.block().get(),
                parsed.down.zero()
            ),
            (2, 16, 7)
        );
        for (name, value) in [
            ("k", 0),
            ("first_block", 0),
            ("down_zero", 16),
            ("first_zero", -1),
        ] {
            let mut n = node();
            n.attributes.insert(name.into(), Attribute::Int(value));
            let message = Attributes::from_node(&n).unwrap_err();
            assert!(message.contains(OP) && message.contains(name), "{message}");
        }
        let mut n = node();
        n.attributes.insert("extra".into(), Attribute::Int(0));
        assert!(Attributes::from_node(&n).is_err());
    }
}
