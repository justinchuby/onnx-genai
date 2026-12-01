//! Private routed MoE over explicitly encoded expert banks. Routing semantics
//! match the recognized standard ONNX region, independently of bank encoding.
use crate::{Attribute, DataType, Node, dequantize_packed::Metadata};

pub const OP: &str = "QuantizedRoutedMoE";
pub const THRESHOLD: f32 = 1e-8;

/// Fixed positional contract: activation/router, then code/scale/zero for each
/// expert bank. Packed banks omit scale/zero operands rather than changing slots.
pub const INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, &[DataType::Float32]),
    (1, &[DataType::Float32]),
    (2, &[DataType::Uint8]),
    (3, &[DataType::Float32]),
    (4, &[DataType::Uint8]),
    (5, &[DataType::Uint8]),
    (6, &[DataType::Float32]),
    (7, &[DataType::Uint8]),
];
pub const OUTPUT_DTYPES: &[(usize, &[DataType])] = &[(0, &[DataType::Float32])];

pub mod expert_body;

/// Selected-logit routing and interleaved clipped SwiGLU contract. The same
/// metadata drives the local kernel and exported provider body graphs.
#[derive(Debug)]
pub struct Attributes {
    pub k: std::num::NonZeroUsize,
    pub alpha: f32,
    pub beta: f32,
    pub limit: f32,
    pub first: BankEncoding,
    pub down: BankEncoding,
}
impl Attributes {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        if let Some(key) = node.attributes.keys().find(|key| {
            !matches!(
                key.as_str(),
                "k" | "alpha"
                    | "beta"
                    | "limit"
                    | "first_format"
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
                "unsupported attribute {key:?}; use explicit routing/activation and bank encoding attributes"
            ));
        }
        let k = node
            .attr("k")
            .and_then(Attribute::as_int)
            .and_then(|v| usize::try_from(v).ok())
            .and_then(std::num::NonZeroUsize::new)
            .ok_or("k must be a positive INT64")?;
        let float = |key| match node.attr(key) {
            Some(Attribute::Float(value)) if value.is_finite() => Ok(*value),
            _ => Err(format!("{key} must be a finite FLOAT")),
        };
        let limit = float("limit")?;
        if limit <= 0. {
            return Err("limit must be positive".into());
        }
        Ok(Self {
            k,
            alpha: float("alpha")?,
            beta: float("beta")?,
            limit,
            first: BankEncoding::from_node(node, "first")?,
            down: BankEncoding::from_node(node, "down")?,
        })
    }
}

/// Cold, validated encoding metadata; execution dispatches once per bank pair.
#[derive(Debug)]
pub enum BankEncoding {
    Affine { block: usize, zero: u8 },
    Packed(Metadata),
}

impl BankEncoding {
    pub fn from_node(node: &Node, prefix: &str) -> Result<Self, String> {
        let key = |suffix: &str| format!("{prefix}_{suffix}");
        let name = node
            .attr(&key("format"))
            .and_then(Attribute::as_str)
            .ok_or_else(|| {
                format!(
                    "{} must declare affine:u4 or a canonical GGUF profile",
                    key("format")
                )
            })?;
        if name == "affine:u4" {
            if node.attr(&key("shape")).is_some() {
                return Err(format!(
                    "{} conflicts with affine:u4; remove packed shape metadata",
                    key("shape")
                ));
            }
            let block = node
                .attr(&key("block"))
                .and_then(Attribute::as_int)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("{} must be a positive INT64", key("block")))?;
            let zero = node
                .attr(&key("zero"))
                .and_then(Attribute::as_int)
                .and_then(|v| u8::try_from(v).ok())
                .filter(|&v| v <= 15)
                .ok_or_else(|| format!("{} must be a UINT4 value", key("zero")))?;
            Ok(Self::Affine { block, zero })
        } else {
            if ["block", "zero"]
                .iter()
                .any(|s| node.attr(&key(s)).is_some())
            {
                return Err(format!(
                    "{prefix} GGUF bank conflicts with affine block/zero attributes; remove them"
                ));
            }
            let mut encoded = Node::new(node.id, "DequantizePacked", vec![], vec![]);
            encoded
                .attributes
                .insert("format".into(), Attribute::String(name.into()));
            encoded.attributes.insert(
                "shape".into(),
                node.attr(&key("shape")).cloned().ok_or_else(|| {
                    format!("{} must declare [experts, features, depth]", key("shape"))
                })?,
            );
            let metadata =
                Metadata::from_node(&encoded).map_err(|e| format!("{prefix} expert bank: {e}"))?;
            if metadata.shape().len() != 3 {
                return Err(format!(
                    "{} must be [experts, features, depth], received {:?}",
                    key("shape"),
                    metadata.shape()
                ));
            }
            Ok(Self::Packed(metadata))
        }
    }

    pub fn write_attributes(&self, node: &mut Node, prefix: &str) -> Result<(), String> {
        let attrs = match self {
            Self::Affine { block, zero } => {
                if *block == 0 || *zero > 15 {
                    return Err(format!(
                        "{prefix} affine bank requires a positive block and UINT4 zero point"
                    ));
                }
                let block = i64::try_from(*block).map_err(|_| {
                    format!("{prefix} block exceeds INT64; use representable metadata")
                })?;
                vec![
                    ("format", Attribute::String("affine:u4".into())),
                    ("block", Attribute::Int(block)),
                    ("zero", Attribute::Int(i64::from(*zero))),
                ]
            }
            Self::Packed(m) => {
                if m.dtype() != crate::DataType::Float32 || m.shape().len() != 3 {
                    return Err(format!(
                        "{prefix} requires canonical FLOAT packed decoding of [experts, features, depth]"
                    ));
                }
                let shape = m
                    .shape()
                    .iter()
                    .map(|&v| i64::try_from(v).map_err(|_| format!("{prefix} shape exceeds INT64")))
                    .collect::<Result<_, _>>()?;
                vec![
                    ("format", Attribute::String(m.format().name().into())),
                    ("shape", Attribute::Ints(shape)),
                ]
            }
        };
        node.attributes.extend(
            attrs
                .into_iter()
                .map(|(suffix, value)| (format!("{prefix}_{suffix}"), value)),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NodeId, dequantize_packed::Format};
    #[test]
    fn all_bank_encodings_roundtrip_and_reject_conflicting_attributes() {
        for encoding in std::iter::once(BankEncoding::Affine { block: 3, zero: 15 }).chain(
            Format::ALL.iter().map(|&format| {
                let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
                node.attributes
                    .insert("format".into(), Attribute::String(format.name().into()));
                node.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![3, 5, format.block().0 as i64]),
                );
                BankEncoding::Packed(Metadata::from_node(&node).unwrap())
            }),
        ) {
            let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
            encoding.write_attributes(&mut node, "first").unwrap();
            let parsed = BankEncoding::from_node(&node, "first").unwrap();
            match (&encoding, &parsed) {
                (
                    BankEncoding::Affine { block: a, zero: b },
                    BankEncoding::Affine { block: c, zero: d },
                ) => assert_eq!((a, b), (c, d)),
                (BankEncoding::Packed(a), BankEncoding::Packed(b)) => {
                    assert_eq!(a.format(), b.format());
                    assert_eq!(a.shape(), b.shape());
                    assert_eq!(a.dtype(), b.dtype());
                    assert_eq!(a.packed_bytes(), b.packed_bytes());
                }
                _ => panic!("bank encoding changed through attribute roundtrip"),
            }
            let (key, attr) = match encoding {
                BankEncoding::Affine { .. } => ("first_shape", Attribute::Ints(vec![3, 5, 32])),
                _ => ("first_zero", Attribute::Int(7)),
            };
            node.attributes.insert(key.into(), attr);
            let error = BankEncoding::from_node(&node, "first").unwrap_err();
            assert!(error.contains("conflict"), "{error}");
        }
    }
    #[test]
    fn unrepresentable_or_invalid_affine_metadata_never_partially_writes_attributes() {
        let mut invalid = vec![
            BankEncoding::Affine { block: 0, zero: 7 },
            BankEncoding::Affine { block: 2, zero: 16 },
        ];
        if let Some(block) = usize::try_from(i64::MAX)
            .ok()
            .and_then(|n| n.checked_add(1))
        {
            invalid.push(BankEncoding::Affine { block, zero: 7 });
        }
        for encoding in invalid {
            let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
            node.attributes.insert("k".into(), Attribute::Int(2));
            assert!(encoding.write_attributes(&mut node, "down").is_err());
            assert_eq!(node.attributes.len(), 1);
            assert_eq!(node.attr("k").and_then(Attribute::as_int), Some(2));
        }
    }
}

/// Full-axis-probability routing with contiguous gate/up halves.
pub mod softmax_first;
