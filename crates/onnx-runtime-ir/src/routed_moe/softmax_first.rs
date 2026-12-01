//! Shared private operator contract, independent of target launch limits.
use super::BankEncoding;
use crate::{Attribute, Node};
use std::num::NonZeroUsize;

pub const OP: &str = "SoftmaxFirstRoutedMoE";

#[derive(Debug)]
pub struct Attributes {
    pub k: NonZeroUsize,
    pub first: BankEncoding,
    pub down: BankEncoding,
}
impl Attributes {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        if let Some(key) = node.attributes.keys().find(|key| {
            !matches!(
                key.as_str(),
                "k" | "first_format"
                    | "first_block"
                    | "first_zero"
                    | "first_shape"
                    | "down_format"
                    | "down_block"
                    | "down_zero"
                    | "down_shape"
            )
        }) {
            return Err(format!(
                "{OP}: unsupported attribute {key}; use k and explicit expert bank encoding metadata"
            ));
        }
        let k = node
            .attr("k")
            .and_then(Attribute::as_int)
            .and_then(|v| usize::try_from(v).ok())
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| {
                format!("{OP}: k must be a positive INT64; bind valid routing metadata")
            })?;
        let bank = |prefix| BankEncoding::from_node(node, prefix).map_err(|e| format!("{OP}: {e}"));
        Ok(Self {
            k,
            first: bank("first")?,
            down: bank("down")?,
        })
    }
    /// Replace the complete attribute contract, including source-node attributes.
    pub fn write_attributes(&self, node: &mut Node) -> Result<(), String> {
        let k = i64::try_from(self.k.get()).map_err(|_| format!("{OP}: k exceeds INT64"))?;
        node.attributes.clear();
        node.attributes.insert("k".into(), Attribute::Int(k));
        self.first.write_attributes(node, "first")?;
        self.down.write_attributes(node, "down")
    }
}

/// Logical dimensions proved by the shared topology matcher. Targets impose
/// physical workspace/launch bounds separately through declared admission.
/// Claiming uses `Dim`; execution uses `usize`. Only concrete geometry exposes
/// checked capacity, so symbolic qualification is not a workspace certificate.
#[derive(Clone, Copy, Debug)]
pub struct DispatchGeometry<T = usize> {
    pub tokens: T,
    pub k: usize,
    pub experts: usize,
    pub hidden: usize,
    pub intermediate: usize,
}
impl<T> DispatchGeometry<T> {
    /// Preserve projection geometry while resolving the token extent at a
    /// boundary. Dynamic compilation never proves a whole-batch workspace;
    /// actual execution must check that layout again with concrete tokens.
    pub fn with_tokens<U>(self, tokens: U) -> DispatchGeometry<U> {
        DispatchGeometry {
            tokens,
            k: self.k,
            experts: self.experts,
            hidden: self.hidden,
            intermediate: self.intermediate,
        }
    }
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
        for prefix in ["first", "down"] {
            node.attributes.insert(
                format!("{prefix}_format"),
                Attribute::String("affine:u4".into()),
            );
        }
        node
    }
    #[test]
    fn attributes_prove_positive_blocks_and_nibble_zero_points() {
        let parsed = Attributes::from_node(&node()).unwrap();
        assert_eq!(parsed.k.get(), 2);
        assert!(matches!(
            parsed.first,
            BankEncoding::Affine { block: 16, zero: 7 }
        ));
        assert!(matches!(
            parsed.down,
            BankEncoding::Affine { block: 16, zero: 7 }
        ));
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
    #[test]
    fn complete_contract_roundtrips_all_banks_and_rejects_legacy_or_conflicting_metadata() {
        use crate::dequantize_packed::{Format, Metadata};
        for &format in Format::ALL {
            let mut packed = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
            packed
                .attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            packed.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![3, 4, format.block().0 as i64]),
            );
            let attributes = Attributes {
                k: NonZeroUsize::new(2).unwrap(),
                first: BankEncoding::Packed(Metadata::from_node(&packed).unwrap()),
                down: BankEncoding::Affine { block: 1, zero: 7 },
            };
            let mut encoded = node();
            attributes.write_attributes(&mut encoded).unwrap();
            let decoded = Attributes::from_node(&encoded).unwrap();
            let mut encoded_again = node();
            decoded.write_attributes(&mut encoded_again).unwrap();
            assert_eq!(encoded.attributes.len(), encoded_again.attributes.len());
            for (name, expected) in &encoded.attributes {
                let actual = encoded_again
                    .attributes
                    .get(name)
                    .expect("roundtrip attribute");
                match (expected, actual) {
                    (Attribute::Int(a), Attribute::Int(b)) => assert_eq!(a, b),
                    (Attribute::String(a), Attribute::String(b)) => assert_eq!(a, b),
                    (Attribute::Ints(a), Attribute::Ints(b)) => assert_eq!(a, b),
                    _ => panic!("bank attribute {name} changed type"),
                }
            }
            encoded
                .attributes
                .insert("first_block".into(), Attribute::Int(1));
            assert!(Attributes::from_node(&encoded).is_err());
        }
        let mut legacy = node();
        legacy.attributes.remove("first_format");
        legacy.attributes.remove("down_format");
        assert!(
            Attributes::from_node(&legacy)
                .unwrap_err()
                .contains("first_format")
        );
    }
}
