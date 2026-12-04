//! Coarse cold-load admission, not allocator accounting or a process RSS bound.
use crate::{LoaderError, proto::onnx};
use prost_reflect::{DescriptorPool, Kind, MessageDescriptor};
use std::num::NonZeroUsize;

/// Independent ONNX input and expansion guardrails. External mapped payloads
/// remain governed by mapping admission, not by `inline_tensor_bytes`.
/// Defaults permit large binary ONNX graphs; text fixtures have a smaller
/// parsing bound. Item/node/depth bounds stop compact structural explosions.
#[derive(Clone, Copy, Debug)]
pub struct OnnxLoadLimits {
    /// Binary input and the protobuf representation produced by function expansion (default 2 GiB).
    pub binary_bytes: NonZeroUsize,
    /// TextFormat source bytes before parsing (default 64 MiB).
    pub text_bytes: NonZeroUsize,
    /// Aggregate materialized inline tensor payload bytes (default 2 GiB).
    pub inline_tensor_bytes: NonZeroUsize,
    /// Conservative protobuf fields/repeated elements (default 2,000,000).
    pub proto_items: NonZeroUsize,
    /// Source and expanded node admission (default 1,000,000).
    pub expanded_nodes: NonZeroUsize,
    /// Nested protobuf/TextFormat and function expansion depth (default 64).
    pub nesting_depth: NonZeroUsize,
}
impl Default for OnnxLoadLimits {
    fn default() -> Self {
        Self {
            binary_bytes: NonZeroUsize::new(2 * 1024 * 1024 * 1024).unwrap(),
            text_bytes: NonZeroUsize::new(64 * 1024 * 1024).unwrap(),
            inline_tensor_bytes: NonZeroUsize::new(2 * 1024 * 1024 * 1024).unwrap(),
            proto_items: NonZeroUsize::new(2_000_000).unwrap(),
            expanded_nodes: NonZeroUsize::new(1_000_000).unwrap(),
            nesting_depth: NonZeroUsize::new(64).unwrap(),
        }
    }
}
impl OnnxLoadLimits {
    pub fn check_binary(&self, bytes: &[u8]) -> Result<(), LoaderError> {
        check("binary_bytes", bytes.len(), self.binary_bytes.get())
    }
}
pub(crate) fn check(
    limit: &'static str,
    requested: usize,
    maximum: usize,
) -> Result<(), LoaderError> {
    if requested > maximum {
        Err(LoaderError::LoadLimit {
            limit,
            requested,
            maximum,
        })
    } else {
        Ok(())
    }
}
fn add(
    total: &mut usize,
    amount: usize,
    limit: &'static str,
    maximum: usize,
) -> Result<(), LoaderError> {
    *total = total.checked_add(amount).ok_or(LoaderError::LoadLimit {
        limit,
        requested: usize::MAX,
        maximum,
    })?;
    check(limit, *total, maximum)
}
fn malformed(detail: &str) -> LoaderError {
    LoaderError::ProtobufParse(detail.into())
}
fn varint(bytes: &[u8], at: &mut usize) -> Result<u64, LoaderError> {
    let mut n = 0u64;
    for shift in (0..70).step_by(7) {
        let b = *bytes
            .get(*at)
            .ok_or_else(|| malformed("truncated wire varint"))?;
        *at += 1;
        if shift == 63 && b > 1 {
            return Err(malformed("overflowing wire varint"));
        }
        n |= u64::from(b & 127) << shift;
        if b < 128 {
            return Ok(n);
        }
    }
    Err(malformed("overflowing wire varint"))
}
fn take<'a>(bytes: &'a [u8], at: &mut usize, count: usize) -> Result<&'a [u8], LoaderError> {
    let end = at
        .checked_add(count)
        .ok_or_else(|| malformed("wire length overflow"))?;
    let out = bytes
        .get(*at..end)
        .ok_or_else(|| malformed("truncated wire field"))?;
    *at = end;
    Ok(out)
}
fn packed_count(
    bytes: &[u8],
    kind: &Kind,
    items_so_far: usize,
    maximum: usize,
) -> Result<usize, LoaderError> {
    let width = match kind {
        Kind::Double | Kind::Fixed64 | Kind::Sfixed64 => 8,
        Kind::Float | Kind::Fixed32 | Kind::Sfixed32 => 4,
        _ => 0,
    };
    if width != 0 {
        if !bytes.len().is_multiple_of(width) {
            return Err(malformed("misaligned packed field length"));
        }
        return Ok(bytes.len() / width);
    }
    let mut at = 0;
    let mut count = 0;
    while at < bytes.len() {
        count += 1;
        let requested = items_so_far
            .checked_add(count)
            .ok_or(LoaderError::LoadLimit {
                limit: "proto_items",
                requested: usize::MAX,
                maximum,
            })?;
        check("proto_items", requested, maximum)?;
        varint(bytes, &mut at)?;
    }
    Ok(count)
}
#[derive(Default)]
struct TensorSize {
    dtype: i32,
    external: bool,
    raw: usize,
    strings: usize,
    float: usize,
    double: usize,
    int32: usize,
    int64: usize,
    uint64: usize,
}
impl TensorSize {
    fn bytes(&self) -> Result<usize, LoaderError> {
        if self.dtype == 8 {
            return Ok(self.strings);
        }
        if self.raw != 0 {
            return Ok(self.raw);
        }
        let (count, width) = match self.dtype {
            1 | 14 => (self.float, 4),
            11 | 15 => (self.double, 8),
            7 => (self.int64, 8),
            13 => (self.uint64, 8),
            12 => (self.uint64, 4),
            6 => (self.int32, 4),
            4 | 5 | 10 | 16 => (self.int32, 2),
            27 | 28 => {
                return self
                    .int32
                    .checked_mul(6)
                    .and_then(|n| n.checked_add(7))
                    .map(|n| n / 8)
                    .ok_or_else(|| malformed("FLOAT6 payload size overflow"));
            }
            _ => (self.int32, 1),
        };
        count
            .checked_mul(width)
            .ok_or_else(|| malformed("typed payload size overflow"))
    }
}
/// Runs before prost/DynamicMessage allocations. Descriptor-driven structure
/// validation counts packed repeated elements individually, not packed fields.
pub(crate) fn admit_wire(bytes: &[u8], limits: &OnnxLoadLimits) -> Result<(), LoaderError> {
    use std::sync::OnceLock;
    static POOL: OnceLock<DescriptorPool> = OnceLock::new();
    limits.check_binary(bytes)?;
    let pool = POOL.get_or_init(|| {
        DescriptorPool::decode(crate::proto::FILE_DESCRIPTOR_SET)
            .expect("valid generated ONNX descriptors")
    });
    let desc = pool
        .get_message_by_name("onnx.ModelProto")
        .expect("ONNX ModelProto descriptor");
    let mut budget = WireBudget {
        limits,
        items: 0,
        nodes: 0,
        inline: 0,
    };
    budget.message(bytes, Some(&desc), 1, None, false, false)?;
    Ok(())
}
struct WireBudget<'a> {
    limits: &'a OnnxLoadLimits,
    items: usize,
    nodes: usize,
    inline: usize,
}
impl WireBudget<'_> {
    fn message(
        &mut self,
        bytes: &[u8],
        desc: Option<&MessageDescriptor>,
        depth: usize,
        group: Option<u32>,
        merged_tensor: bool,
        external_weight: bool,
    ) -> Result<usize, LoaderError> {
        check("nesting_depth", depth, self.limits.nesting_depth.get())?;
        let tensor = desc.is_some_and(|d| d.full_name() == "onnx.TensorProto");
        if desc.is_some_and(|d| d.full_name() == "onnx.NodeProto") {
            add(
                &mut self.nodes,
                1,
                "expanded_nodes",
                self.limits.expanded_nodes.get(),
            )?;
        }
        let mut size = TensorSize::default();
        let mut at = 0;
        while at < bytes.len() {
            let key = varint(bytes, &mut at)?;
            let number =
                u32::try_from(key >> 3).map_err(|_| malformed("wire field number overflow"))?;
            if number == 0 || number > 0x1fff_ffff {
                return Err(malformed("invalid wire field number"));
            }
            let wire = key & 7;
            if wire == 4 {
                if group == Some(number) {
                    return Ok(at);
                }
                return Err(malformed("unexpected end-group"));
            }
            let field = desc.and_then(|d| d.get_field(number));
            let kind = field.as_ref().map(|f| f.kind());
            let mut scalar = 0;
            let payload = match wire {
                0 => {
                    scalar = varint(bytes, &mut at)?;
                    &bytes[at..at]
                }
                1 => take(bytes, &mut at, 8)?,
                2 => {
                    let n = usize::try_from(varint(bytes, &mut at)?)
                        .map_err(|_| malformed("wire length overflow"))?;
                    take(bytes, &mut at, n)?
                }
                3 => {
                    let used =
                        self.message(&bytes[at..], None, depth + 1, Some(number), false, false)?;
                    take(bytes, &mut at, used)?
                }
                5 => take(bytes, &mut at, 4)?,
                _ => return Err(malformed("invalid wire type")),
            };
            let packed = wire == 2
                && field.as_ref().is_some_and(|f| f.is_list())
                && kind
                    .as_ref()
                    .is_some_and(|k| !matches!(k, Kind::Message(_) | Kind::String | Kind::Bytes));
            let count = if packed {
                packed_count(
                    payload,
                    kind.as_ref().unwrap(),
                    self.items,
                    self.limits.proto_items.get(),
                )?
            } else {
                1
            };
            add(
                &mut self.items,
                count.max(1),
                "proto_items",
                self.limits.proto_items.get(),
            )?;
            if let Some(Kind::Message(child)) = kind.as_ref()
                && wire == 2
            {
                self.message(
                    payload,
                    Some(child),
                    depth + 1,
                    None,
                    field.as_ref().is_some_and(|f| !f.is_list()),
                    field
                        .as_ref()
                        .is_some_and(|f| f.full_name() == "onnx.GraphProto.initializer"),
                )?;
            }
            if tensor {
                // Count duplicate fields too: prost appends repeated values and
                // last scalar wins. Charge raw/string occurrences conservatively.
                match number {
                    2 if wire == 0 => size.dtype = scalar as i32,
                    14 if wire == 0 => size.external = scalar == 1,
                    4 => size.float += count,
                    5 => size.int32 += count,
                    6 if wire == 2 => size.strings = size.strings.saturating_add(payload.len()),
                    7 => size.int64 += count,
                    9 if wire == 2 => size.raw = size.raw.saturating_add(payload.len()),
                    10 => size.double += count,
                    11 => size.uint64 += count,
                    _ => {}
                }
            }
        }
        if group.is_some() {
            return Err(malformed("unterminated group"));
        }
        if tensor {
            add(
                &mut self.inline,
                if merged_tensor {
                    // Singular embedded messages merge across occurrences.
                    // A later fragment can change dtype/location, so bound all
                    // typed storage without trusting this fragment's scalar flags.
                    size.raw
                        .saturating_add(size.strings)
                        .saturating_add(size.float.saturating_mul(4))
                        .saturating_add(size.double.saturating_mul(8))
                        .saturating_add(size.int32.saturating_mul(4))
                        .saturating_add(size.int64.saturating_mul(8))
                        .saturating_add(size.uint64.saturating_mul(8))
                } else if external_weight && size.external {
                    0
                } else {
                    size.bytes()?
                },
                "inline_tensor_bytes",
                self.limits.inline_tensor_bytes.get(),
            )?;
        }
        Ok(at)
    }
}
/// Lexical admission before the TextFormat parser allocates repeated values.
/// Strings/comments are skipped; values/field names/list members all consume
/// conservative items. This is intentionally not a second TextFormat parser.
pub(crate) fn admit_text(text: &str, limits: &OnnxLoadLimits) -> Result<(), LoaderError> {
    check("text_bytes", text.len(), limits.text_bytes.get())?;
    let b = text.as_bytes();
    let mut at = 0;
    let mut depth = 0usize;
    let mut items = 0;
    while at < b.len() {
        match b[at] {
            b'#' => {
                while at < b.len() && b[at] != b'\n' {
                    at += 1;
                }
            }
            b'/' if b.get(at + 1) == Some(&b'/') => {
                while at < b.len() && b[at] != b'\n' {
                    at += 1;
                }
            }
            b'/' if b.get(at + 1) == Some(&b'*') => {
                at += 2;
                while at + 1 < b.len() && &b[at..at + 2] != b"*/" {
                    at += 1;
                }
                at = (at + 2).min(b.len());
            }
            quote @ (b'\'' | b'"') => {
                add(&mut items, 1, "proto_items", limits.proto_items.get())?;
                at += 1;
                while at < b.len() {
                    let c = b[at];
                    at += 1;
                    if c == b'\\' {
                        at = (at + 1).min(b.len());
                    } else if c == quote {
                        break;
                    }
                }
            }
            b'{' | b'<' | b'[' => {
                depth += 1;
                check("nesting_depth", depth + 1, limits.nesting_depth.get())?;
                at += 1;
            }
            b'}' | b'>' | b']' => {
                depth = depth.saturating_sub(1);
                at += 1;
            }
            c if c.is_ascii_whitespace() || matches!(c, b':' | b',' | b';') => at += 1,
            _ => {
                add(&mut items, 1, "proto_items", limits.proto_items.get())?;
                at += 1;
                while at < b.len()
                    && !b[at].is_ascii_whitespace()
                    && !matches!(
                        b[at],
                        b'{' | b'}'
                            | b'<'
                            | b'>'
                            | b'['
                            | b']'
                            | b':'
                            | b','
                            | b';'
                            | b'\''
                            | b'"'
                            | b'#'
                            | b'/'
                    )
                {
                    at += 1;
                }
            }
        }
    }
    Ok(())
}

pub(crate) struct InlineTensorBudget<'a> {
    limits: &'a OnnxLoadLimits,
    bytes: usize,
}
impl<'a> InlineTensorBudget<'a> {
    pub(crate) fn new(limits: &'a OnnxLoadLimits) -> Self {
        Self { limits, bytes: 0 }
    }
    pub(crate) fn for_model(
        model: &onnx::ModelProto,
        limits: &'a OnnxLoadLimits,
    ) -> Result<Self, LoaderError> {
        let mut budget = Self::new(limits);
        if let Some(graph) = &model.graph {
            budget.graph(graph)?;
        }
        for f in &model.functions {
            for a in &f.attribute_proto {
                budget.attribute(a)?;
            }
            for n in &f.node {
                for a in &n.attribute {
                    budget.attribute(a)?;
                }
            }
        }
        for training in &model.training_info {
            if let Some(g) = &training.initialization {
                budget.graph(g)?;
            }
            if let Some(g) = &training.algorithm {
                budget.graph(g)?;
            }
        }
        Ok(budget)
    }
    pub(crate) fn charge(&mut self, t: &onnx::TensorProto) -> Result<(), LoaderError> {
        let size = TensorSize {
            dtype: t.data_type,
            external: t.data_location == 1,
            raw: t.raw_data.len(),
            strings: t.string_data.iter().map(Vec::len).sum(),
            float: t.float_data.len(),
            double: t.double_data.len(),
            int32: t.int32_data.len(),
            int64: t.int64_data.len(),
            uint64: t.uint64_data.len(),
        };
        add(
            &mut self.bytes,
            size.bytes()?,
            "inline_tensor_bytes",
            self.limits.inline_tensor_bytes.get(),
        )
    }
    pub(crate) fn graph(&mut self, g: &onnx::GraphProto) -> Result<(), LoaderError> {
        for t in &g.initializer {
            if t.data_location != 1 {
                self.charge(t)?;
            }
        }
        for t in &g.sparse_initializer {
            self.sparse(t)?;
        }
        for n in &g.node {
            for a in &n.attribute {
                self.attribute(a)?;
            }
        }
        Ok(())
    }
    pub(crate) fn attribute(&mut self, a: &onnx::AttributeProto) -> Result<(), LoaderError> {
        for t in a.t.iter().chain(&a.tensors) {
            self.charge(t)?;
        }
        for t in a.sparse_tensor.iter().chain(&a.sparse_tensors) {
            self.sparse(t)?;
        }
        for g in a.g.iter().chain(&a.graphs) {
            self.graph(g)?;
        }
        Ok(())
    }
    fn sparse(&mut self, t: &onnx::SparseTensorProto) -> Result<(), LoaderError> {
        if let Some(v) = &t.values {
            self.charge(v)?;
        }
        if let Some(i) = &t.indices {
            self.charge(i)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;
    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }
    fn model_with_tensors(tensors: Vec<onnx::TensorProto>) -> Vec<u8> {
        onnx::ModelProto {
            graph: Some(onnx::GraphProto {
                initializer: tensors,
                ..Default::default()
            }),
            ..Default::default()
        }
        .encode_to_vec()
    }
    fn rejected(result: Result<(), LoaderError>, expected: &str) {
        assert!(matches!(result, Err(LoaderError::LoadLimit { limit, .. }) if limit == expected));
    }
    #[test]
    fn adjacent_comments_cannot_hide_text_nesting_before_parse() {
        let limits = OnnxLoadLimits {
            nesting_depth: std::num::NonZeroUsize::new(2).unwrap(),
            ..Default::default()
        };
        assert!(admit_text("graph/* {} */{}", &limits).is_ok());
        assert!(matches!(
            admit_text("graph/*}*/{node/*}*/{}}", &limits),
            Err(LoaderError::LoadLimit {
                limit: "nesting_depth",
                ..
            })
        ));
    }

    #[test]
    fn packed_items_refuse_before_visiting_the_unadmitted_suffix() {
        assert!(matches!(
            packed_count(&[0, 0, 0, 0x80], &Kind::Int64, 0, 2),
            Err(LoaderError::LoadLimit {
                limit: "proto_items",
                requested: 3,
                maximum: 2
            })
        ));
    }

    #[test]
    fn admission_counts_packed_items_and_actual_typed_bytes_before_decode() {
        // Each small varint is one wire byte but materializes as eight bytes.
        let bytes = model_with_tensors(vec![onnx::TensorProto {
            data_type: 7,
            int64_data: vec![0; 5],
            ..Default::default()
        }]);
        let mut limits = OnnxLoadLimits {
            inline_tensor_bytes: nz(39),
            ..Default::default()
        };
        rejected(
            crate::proto::admit_model(&bytes, &limits),
            "inline_tensor_bytes",
        );
        limits.inline_tensor_bytes = nz(40);
        assert_eq!(
            crate::proto::decode_model(&bytes, &limits)
                .unwrap()
                .graph
                .unwrap()
                .initializer[0]
                .int64_data,
            vec![0; 5]
        );
        limits.proto_items = nz(4);
        rejected(crate::proto::admit_model(&bytes, &limits), "proto_items");
        assert!(crate::proto::decode_model(&bytes, &OnnxLoadLimits::default()).is_ok());
    }
    #[test]
    fn admission_bounds_singular_tensor_wire_fragments_before_prost_merges_them() {
        fn field(tag: u8, payload: &[u8]) -> Vec<u8> {
            assert!(payload.len() < 128);
            let mut out = vec![tag, payload.len() as u8];
            out.extend_from_slice(payload);
            out
        }
        // Attribute.t appears twice. Prost merges the messages: the second
        // fragment changes FLOAT to INT64 while retaining the first payload.
        let mut attribute = field(0x2a, &[0x10, 1, 0x3a, 2, 0, 0]);
        attribute.extend(field(0x2a, &[0x10, 7]));
        let node = field(0x2a, &attribute);
        let graph = field(0x0a, &node);
        let bytes = field(0x3a, &graph);
        let decoded = onnx::ModelProto::decode(bytes.as_slice()).unwrap();
        let tensor = decoded
            .graph
            .unwrap()
            .node
            .remove(0)
            .attribute
            .remove(0)
            .t
            .unwrap();
        assert_eq!(tensor.data_type, 7);
        assert_eq!(tensor.int64_data, [0, 0]);
        rejected(
            crate::proto::admit_model(
                &bytes,
                &OnnxLoadLimits {
                    inline_tensor_bytes: nz(15),
                    ..Default::default()
                },
            ),
            "inline_tensor_bytes",
        );
        assert!(
            crate::proto::decode_model(
                &bytes,
                &OnnxLoadLimits {
                    inline_tensor_bytes: nz(16),
                    ..Default::default()
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn admission_aggregates_inline_payloads_but_not_external_mapped_extents() {
        let a = onnx::TensorProto {
            data_type: 1,
            raw_data: vec![0; 8],
            ..Default::default()
        };
        let bytes = model_with_tensors(vec![a.clone(), a]);
        let limits = OnnxLoadLimits {
            inline_tensor_bytes: nz(15),
            ..Default::default()
        };
        rejected(
            crate::proto::admit_model(&bytes, &limits),
            "inline_tensor_bytes",
        );
        let external = model_with_tensors(vec![onnx::TensorProto {
            data_type: 1,
            data_location: 1,
            dims: vec![1_000_000],
            external_data: vec![onnx::StringStringEntryProto {
                key: "length".into(),
                value: "4000000".into(),
            }],
            ..Default::default()
        }]);
        assert!(crate::proto::admit_model(&external, &limits).is_ok());
        let mut budget = InlineTensorBudget::new(&limits);
        budget
            .charge(&onnx::TensorProto {
                data_type: 12,
                uint64_data: vec![1; 3],
                ..Default::default()
            })
            .unwrap();
        assert!(matches!(
            budget.charge(&onnx::TensorProto {
                data_type: 7,
                int64_data: vec![1],
                ..Default::default()
            }),
            Err(LoaderError::LoadLimit {
                limit: "inline_tensor_bytes",
                ..
            })
        ));
    }
    #[test]
    fn admission_rejects_nested_graph_and_node_explosion_then_accepts_healthy_model() {
        let nested = onnx::GraphProto {
            node: vec![onnx::NodeProto::default()],
            ..Default::default()
        };
        let model = onnx::ModelProto {
            graph: Some(onnx::GraphProto {
                node: vec![onnx::NodeProto {
                    attribute: vec![onnx::AttributeProto {
                        g: Some(nested),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let bytes = model.encode_to_vec();
        rejected(
            crate::proto::admit_model(
                &bytes,
                &OnnxLoadLimits {
                    nesting_depth: nz(4),
                    ..Default::default()
                },
            ),
            "nesting_depth",
        );
        rejected(
            crate::proto::admit_model(
                &bytes,
                &OnnxLoadLimits {
                    expanded_nodes: nz(1),
                    ..Default::default()
                },
            ),
            "expanded_nodes",
        );
        assert!(crate::proto::decode_model(&bytes, &OnnxLoadLimits::default()).is_ok());
    }
    #[test]
    fn text_admission_limits_lists_depth_and_generated_binary_without_counting_string_punctuation()
    {
        let text = "graph { initializer { data_type: 7 int64_data: [0, 0, 0, 0, 0] } }";
        let limits = OnnxLoadLimits {
            proto_items: nz(5),
            ..Default::default()
        };
        assert!(matches!(
            crate::proto::textproto_to_binary(text, &limits),
            Err(LoaderError::LoadLimit {
                limit: "proto_items",
                ..
            })
        ));
        let limits = OnnxLoadLimits {
            nesting_depth: nz(2),
            ..Default::default()
        };
        assert!(matches!(
            crate::proto::textproto_to_binary(text, &limits),
            Err(LoaderError::LoadLimit {
                limit: "nesting_depth",
                ..
            })
        ));
        let limits = OnnxLoadLimits {
            binary_bytes: nz(1),
            ..Default::default()
        };
        assert!(matches!(
            crate::proto::textproto_to_binary(text, &limits),
            Err(LoaderError::LoadLimit {
                limit: "binary_bytes",
                ..
            })
        ));
        assert!(
            crate::proto::textproto_to_binary(
                "doc_string: '{[[<}#' # {{{\ngraph {}",
                &OnnxLoadLimits::default()
            )
            .is_ok()
        );
    }
    #[test]
    fn binary_and_text_files_are_bounded_and_failure_does_not_poison_retry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "nxrt-loader-limits-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let binary = dir.join("model.onnx");
        let text = dir.join("model.textproto");
        std::fs::write(&binary, [0; 33]).unwrap();
        std::fs::write(&text, "graph {} # a long comment").unwrap();
        let limits = OnnxLoadLimits {
            binary_bytes: nz(32),
            text_bytes: nz(8),
            ..Default::default()
        };
        assert!(matches!(
            crate::read_model_binary(&binary, &limits),
            Err(LoaderError::LoadLimit {
                limit: "binary_bytes",
                requested: 33,
                maximum: 32
            })
        ));
        assert!(matches!(
            crate::read_model_binary(&text, &limits),
            Err(LoaderError::LoadLimit {
                limit: "text_bytes",
                requested: 9,
                maximum: 8
            })
        ));
        std::fs::write(&text, "graph {}").unwrap();
        let bytes = crate::read_model_binary(&text, &limits).unwrap();
        assert!(
            crate::proto::decode_model(&bytes, &limits)
                .unwrap()
                .graph
                .is_some()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
