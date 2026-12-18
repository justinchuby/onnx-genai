//! Precision contract for storage-aware attention. The standard ONNX operator
//! keeps its Q/K/cache type relationship; only this private lowering separates
//! Float32 query arithmetic from the retained K/V representation.

use std::sync::LazyLock;

use crate::pattern::{Input, MatchOptions, MatchSession, Pattern, PatternError};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId};

pub const OP: &str = "StorageAttention";
pub const SOURCE_OPSET: &str = "source_opset";
pub const KV_COMPUTE_DTYPE: &str = "kv_compute_dtype";
pub const SOURCE_VERSIONS: [u32; 3] = [23, 24, 25];
pub const DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Bool,
    DataType::Int32,
    DataType::Int64,
];
const KV_DTYPES: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
pub const INPUT_DTYPES: &[(usize, &[DataType])] = &[
    (0, &[DataType::Float32]),
    (1, KV_DTYPES),
    (2, KV_DTYPES),
    (
        3,
        &[
            DataType::Bool,
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
        ],
    ),
    (4, KV_DTYPES),
    (5, KV_DTYPES),
    (6, &[DataType::Int32, DataType::Int64]),
];

/// Shared claim/shape contract; unknown tensor types remain deferred, not guessed.
pub fn validate_input_types(
    node: &Node,
    dtype: impl Fn(usize) -> Option<DataType>,
) -> Result<(), String> {
    for index in 0..3 {
        if !node.inputs.get(index).is_some_and(Option::is_some) {
            return Err(format!(
                "{OP}: required Q/K/V input {index} is absent; bind all three operands"
            ));
        }
    }
    let has = |index| node.inputs.get(index).is_some_and(Option::is_some);
    if has(4) != has(5) {
        return Err(format!(
            "{OP}: past_key/past_value must be paired; bind both histories or omit both"
        ));
    }
    for &(index, allowed) in INPUT_DTYPES {
        if has(index)
            && let Some(actual) = dtype(index)
            && !allowed.contains(&actual)
        {
            return Err(format!(
                "{OP}: input {index} uses {actual:?}, expected {allowed:?}; preserve Float32 queries and declare supported KV storage/mask/length types"
            ));
        }
    }
    for (current, past) in [(1, 4), (2, 5)] {
        if has(past)
            && let (Some(a), Some(b)) = (dtype(current), dtype(past))
            && a != b
        {
            return Err(format!(
                "{OP}: input {current} dtype {a:?} differs from past input {past} dtype {b:?}; preserve one storage representation per cache"
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvComputePrecision {
    #[default]
    Storage,
    Float32,
    Float16,
    BFloat16,
}

impl KvComputePrecision {
    pub fn dtype(self) -> Option<DataType> {
        match self {
            Self::Storage => None,
            Self::Float32 => Some(DataType::Float32),
            Self::Float16 => Some(DataType::Float16),
            Self::BFloat16 => Some(DataType::BFloat16),
        }
    }

    pub fn attribute(self) -> Attribute {
        Attribute::Int(self.dtype().map_or(0, |dtype| dtype as i64))
    }

    pub fn from_node(node: &Node) -> Result<Self, String> {
        match node.attr(KV_COMPUTE_DTYPE) {
            None | Some(Attribute::Int(0)) => Ok(Self::Storage),
            Some(Attribute::Int(value)) if *value == DataType::Float32 as i64 => Ok(Self::Float32),
            Some(Attribute::Int(value)) if *value == DataType::Float16 as i64 => Ok(Self::Float16),
            Some(Attribute::Int(value)) if *value == DataType::BFloat16 as i64 => {
                Ok(Self::BFloat16)
            }
            value => Err(format!(
                "{OP}: {KV_COMPUTE_DTYPE}={value:?} is invalid; use ONNX dtype 0 (preserve storage), 1 (Float32), 10 (Float16), or 16 (BFloat16). This attribute affects temporary arithmetic, not retained-state dtype"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Metadata {
    pub source_opset: u32,
    pub compute: KvComputePrecision,
}

impl Metadata {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        for name in node.attributes.keys() {
            if !matches!(
                name.as_str(),
                SOURCE_OPSET
                    | KV_COMPUTE_DTYPE
                    | "scale"
                    | "is_causal"
                    | "q_num_heads"
                    | "kv_num_heads"
                    | "qk_matmul_output_mode"
                    | "softcap"
                    | "left_window_size"
                    | "right_window_size"
                    | "softmax_precision"
            ) {
                return Err(format!(
                    "{OP}: attribute {name:?} is not implemented; retain the original operator or implement its precision/attention semantics before lowering"
                ));
            }
        }
        let source_opset = node
            .attr(SOURCE_OPSET)
            .and_then(Attribute::as_int)
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| SOURCE_VERSIONS.contains(value))
            .ok_or_else(|| {
                format!(
                    "{OP}: missing or unsupported {SOURCE_OPSET}={:?}; preserve the resolved ONNX Attention schema revision (23, 24, or 25), not private version 1 or the model-wide opset import",
                    node.attr(SOURCE_OPSET)
                )
            })?;
        if let Some(value) = node.attr("softmax_precision")
            && !matches!(value, Attribute::Int(0 | 1))
        {
            return Err(format!(
                "{OP}: softmax_precision={value:?} is not implemented by Float32 accumulation; use source-default/Float32 precision or retain a provider that implements the requested precision"
            ));
        }
        Ok(Self {
            source_opset,
            compute: KvComputePrecision::from_node(node)?,
        })
    }
}

fn attention_signature<const N: usize>() -> Pattern {
    let mut pattern = Pattern::builder();
    let args = pattern.slot_sequence("args", 3, Some(7));
    let outputs = pattern
        .node("Attention", [Input::Sequence(args)])
        .outputs::<N>();
    pattern
        .finish_outputs(outputs)
        .expect("generated ONNX Attention signature must compile; fix positional slot construction")
}

static ATTENTION: LazyLock<[Pattern; 4]> = LazyLock::new(|| {
    [
        attention_signature::<1>(),
        attention_signature::<2>(),
        attention_signature::<3>(),
        attention_signature::<4>(),
    ]
});
static CAST: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort("(input) => return Cast(input)")
        .expect("built-in storage Cast pattern must compile; fix its definition")
});
static SHAPE_QUERY: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        "(input) => {
            out = Shape(input) | Size(input)
            return out
        }",
    )
    .expect("built-in metadata-query pattern must compile; fix its definition")
});

struct Load {
    original: ValueId,
    stored: ValueId,
    cast: Option<NodeId>,
    shape_users: Vec<NodeId>,
    lexically_captured: bool,
}

/// A checked replacement for one source Attention and its narrowing stores.
/// Real Float32 consumers of a widened load survive. Shape/Size consumers are
/// redirected to storage so a metadata-only dependency cannot retain a decode.
pub struct Region {
    source: Node,
    replacement: Node,
    loads: Vec<Load>,
    stores: Vec<NodeId>,
    output_shape_users: Vec<(NodeId, ValueId)>,
}

pub enum Recognition {
    NotAttention,
    Declined(String),
    Matched(Box<Region>),
}

fn matches(
    session: &MatchSession<'_>,
    pattern: &Pattern,
    node: NodeId,
) -> Result<bool, PatternError> {
    Ok(session
        .match_at(pattern, node, MatchOptions::default())?
        .is_some())
}

fn plain_cast(node: &Node, dtype: DataType) -> bool {
    node.attributes.len() == 1 && node.attr("to").and_then(Attribute::as_int) == Some(dtype as i64)
}

fn load(
    graph: &Graph,
    session: &MatchSession<'_>,
    original: ValueId,
) -> Result<Load, PatternError> {
    let mut result = Load {
        original,
        stored: original,
        cast: None,
        shape_users: vec![],
        lexically_captured: session.has_lexical_capture(original),
    };
    if graph.value(original).dtype() != DataType::Float32 {
        return Ok(result);
    }
    let Some(producer) = graph.value(original).producer else {
        return Ok(result);
    };
    if !matches(session, &CAST, producer)? || !plain_cast(graph.node(producer), DataType::Float32) {
        return Ok(result);
    }
    let Some(stored) = graph.node(producer).inputs[0] else {
        return Ok(result);
    };
    if !matches!(
        graph.value(stored).tensor_dtype(),
        Some(DataType::Float16 | DataType::BFloat16)
    ) {
        return Ok(result);
    }
    result.stored = stored;
    result.cast = Some(producer);
    for consumer in graph.consumers(original) {
        if matches(session, &SHAPE_QUERY, consumer)? {
            result.shape_users.push(consumer);
        }
    }
    Ok(result)
}

/// Recognize a storage boundary, not a model identity. An explicit compute
/// precision also permits Float32 histories with separately rounded operands.
pub fn recognize(
    graph: &Graph,
    session: &MatchSession<'_>,
    id: NodeId,
    compute: KvComputePrecision,
) -> Result<Recognition, PatternError> {
    let source = graph.node(id);
    if source.op_type != "Attention" || !source.is_default_domain() {
        return Ok(Recognition::NotAttention);
    }
    let decline = |reason: &str| Recognition::Declined(format!("Attention #{}: {reason}", id.0));
    if source.has_runtime_artifact() || !source.overload.is_empty() {
        return Ok(decline(
            "retain the already compiled/overloaded operator; its semantics are not an unfused standard Attention",
        ));
    }
    if source.attr(SOURCE_OPSET).is_some() || source.attr(KV_COMPUTE_DTYPE).is_some() {
        return Ok(decline(
            "runtime precision attributes do not belong on standard Attention; use the private operator contract or the explicit CPU policy",
        ));
    }
    let Some(pattern) = source
        .outputs
        .len()
        .checked_sub(1)
        .and_then(|i| ATTENTION.get(i))
    else {
        return Ok(decline(
            "storage lowering requires the standard one-through-four positional outputs",
        ));
    };
    if !matches(session, pattern, id)? {
        return Ok(decline(
            "input/output slots do not match standard Attention; preserve the original graph boundary",
        ));
    }
    for slot in [0, 1, 2, 4, 5] {
        if let Some(value) = source.inputs.get(slot).copied().flatten()
            && graph.value(value).tensor_dtype().is_none()
        {
            return Ok(decline(
                "operand dtype is unresolved; infer its tensor type before proving a storage-precision boundary",
            ));
        }
    }
    let Some(source_opset) = graph.effective_opset(source) else {
        return Ok(decline(
            "source opset is missing; declare the original ONNX revision before storage lowering",
        ));
    };
    let Some(source_revision) = SOURCE_VERSIONS
        .into_iter()
        .rev()
        .find(|version| u64::from(*version) <= source_opset)
    else {
        return Ok(decline(
            "the source predates implemented Attention semantics; retain its original provider",
        ));
    };
    let Some(q) = source.inputs[0] else {
        return Ok(decline("Q is absent; bind the standard query operand"));
    };
    if graph.value(q).dtype() != DataType::Float32 {
        return Ok(decline(
            "storage-aware Float32 accumulation requires a Float32 query; do not narrow or reinterpret it implicitly",
        ));
    }
    for slot in [0, 3] {
        if let Some(value) = source.outputs.get(slot).copied().flatten()
            && graph.value(value).tensor_dtype() != Some(DataType::Float32)
        {
            return Ok(decline(
                "Y/QK output dtype violates the source Float32 query relationship; resolve correct output types before lowering",
            ));
        }
    }
    let mut replacement = source.clone();
    replacement.op_type = OP.into();
    replacement.domain = crate::RUNTIME_DOMAIN.into();
    replacement.version = Some(1);
    replacement.attributes.insert(
        SOURCE_OPSET.into(),
        Attribute::Int(i64::from(source_revision)),
    );
    replacement
        .attributes
        .insert(KV_COMPUTE_DTYPE.into(), compute.attribute());
    if let Err(reason) = Metadata::from_node(&replacement) {
        return Ok(Recognition::Declined(reason));
    }
    let has_key = source.inputs.get(4).copied().flatten().is_some();
    let has_value = source.inputs.get(5).copied().flatten().is_some();
    if has_key != has_value {
        return Ok(decline(
            "past K/V must be paired; fix the source cache boundary",
        ));
    }
    if let Some(past) = source.inputs.get(5).copied().flatten()
        && let Some(current) = source.inputs.get(2).copied().flatten()
        && graph.value(current).dtype() != graph.value(past).dtype()
    {
        return Ok(decline(
            "the source standard Attention V/past_value T2 relationship is invalid; correct the source types before lowering",
        ));
    }
    let mut loads = Vec::new();
    for slot in [1, 2, 4, 5] {
        let Some(value) = source.inputs.get(slot).copied().flatten() else {
            if slot < 3 {
                return Ok(decline(
                    "current K/V is absent; bind both standard operands",
                ));
            }
            continue;
        };
        if (slot == 1 || slot == 4) && graph.value(value).dtype() != DataType::Float32 {
            return Ok(decline(
                "the source standard Attention Q/K/cache T1 relationship is invalid; storage lowering must not legalize a malformed source operator",
            ));
        }
        let found = load(graph, session, value)?;
        let dtype = graph.value(found.stored).dtype();
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Ok(decline(
                "KV storage dtype is unsupported; keep the original provider or supply a declared floating storage representation",
            ));
        }
        replacement.inputs[slot] = Some(found.stored);
        loads.push(found);
    }
    for (current, past) in [(1, 4), (2, 5)] {
        if let (Some(a), Some(b)) = (
            replacement.inputs.get(current).copied().flatten(),
            replacement.inputs.get(past).copied().flatten(),
        ) && graph.value(a).dtype() != graph.value(b).dtype()
        {
            return Ok(decline(
                "current/past storage dtypes differ; preserve a single representation per cache",
            ));
        }
    }
    if compute == KvComputePrecision::Storage
        && loads
            .iter()
            .all(|load| graph.value(load.stored).dtype() == DataType::Float32)
    {
        return Ok(decline(
            "there is no low-precision storage boundary or explicit temporary-precision policy; retain the existing Float32 attention fast path",
        ));
    }
    let mut stores = Vec::new();
    let mut output_shape_users = Vec::new();
    for (output, input) in [(1, 1), (2, 2)] {
        let Some(value) = source.outputs.get(output).copied().flatten() else {
            continue;
        };
        let Some(stored) = replacement.inputs[input] else {
            continue;
        };
        let Some(original) = source.inputs[input] else {
            continue;
        };
        if graph.value(value).tensor_dtype() != Some(graph.value(original).dtype()) {
            return Ok(decline(
                "source present-cache dtype violates its standard input/cache relationship; correct source output type metadata before lowering",
            ));
        }
        let dtype = graph.value(stored).dtype();
        if graph.value(value).dtype() == dtype {
            continue;
        }
        if graph.outputs().contains(&value) || session.has_lexical_capture(value) {
            return Ok(decline(
                "a Float32 present cache is itself published; retain its explicit precision boundary instead of hiding a whole-cache decode",
            ));
        }
        let mut store = None;
        for consumer in graph.consumers(value) {
            if matches(session, &SHAPE_QUERY, consumer)? {
                output_shape_users.push((consumer, value));
            } else if matches(session, &CAST, consumer)?
                && plain_cast(graph.node(consumer), dtype)
                && store.is_none()
            {
                store = Some(consumer);
            } else {
                return Ok(decline(
                    "present cache has a live non-storage consumer or multiple stores; retain those Float32 values rather than changing output semantics",
                ));
            }
        }
        let Some(store) = store else {
            return Ok(decline(
                "present cache lacks its declared narrowing store; retain the original output contract",
            ));
        };
        let target = graph.node(store).outputs[0].expect("Cast pattern guarantees one output");
        if graph.value(target).tensor_dtype() != Some(dtype) {
            return Ok(decline(
                "narrowing-store dtype facts disagree with its Cast target; repair source type metadata before lowering",
            ));
        }
        replacement.outputs[output] = Some(target);
        for (_, value) in &mut output_shape_users {
            if *value == source.outputs[output].expect("present output exists") {
                *value = target;
            }
        }
        stores.push(store);
    }
    Ok(Recognition::Matched(Box::new(Region {
        source: source.clone(),
        replacement,
        loads,
        stores,
        output_shape_users,
    })))
}

impl Region {
    /// Inspect the proposed logical operator before a provider chooses to lower it.
    pub fn replacement(&self) -> &Node {
        &self.replacement
    }

    /// Whether graph work observes a present cache, apart from publishing it
    /// as an output. A provider whose external outputs expose their physical
    /// extent must not replace the logical intermediate in that case.
    pub fn has_present_observers(&self, graph: &Graph, session: &MatchSession<'_>) -> bool {
        !self.output_shape_users.is_empty()
            || self
                .replacement
                .outputs
                .iter()
                .skip(1)
                .take(2)
                .flatten()
                .any(|&value| graph.has_uses(value) || session.has_lexical_capture(value))
    }

    pub fn apply(self, graph: &mut Graph) -> Result<(), PatternError> {
        let Some(current) = graph.try_node(self.source.id) else {
            return Err(PatternError::predicate(
                "StorageAttention source was removed; rebuild recognition before applying this region",
            ));
        };
        if current.inputs != self.source.inputs
            || current.outputs != self.source.outputs
            || current.op_type != self.source.op_type
            || current.domain != self.source.domain
        {
            return Err(PatternError::predicate(
                "StorageAttention source changed after recognition; rebuild the match session before applying",
            ));
        }
        for store in self.stores {
            graph.remove_node(store);
        }
        graph.ensure_opset_import(crate::RUNTIME_DOMAIN, 1);
        graph.replace_node(self.source.id, self.replacement);
        for (shape, target) in self.output_shape_users {
            graph.replace_input(shape, 0, Some(target));
        }
        for load in self.loads {
            for shape in load.shape_users {
                if graph.node(shape).inputs[0] == Some(load.original) {
                    graph.replace_input(shape, 0, Some(load.stored));
                }
            }
            if let Some(cast) = load.cast
                && !load.lexically_captured
                && graph.try_node(cast).is_some()
                && !graph.has_uses(load.original)
                && !graph.outputs().contains(&load.original)
            {
                graph.remove_node(cast);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NodeId, static_shape};

    fn cast(graph: &mut Graph, input: ValueId, dtype: DataType) -> (ValueId, NodeId) {
        let output = graph.create_value(dtype, graph.value(input).shape().to_vec());
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        node.attributes
            .insert("to".into(), Attribute::Int(dtype as i64));
        (output, graph.insert_node(node))
    }

    struct Fixture {
        graph: Graph,
        attention: NodeId,
        past_load: NodeId,
        past: ValueId,
        wide_past: ValueId,
        present: ValueId,
        wide_present: ValueId,
        shape_past: NodeId,
        shape_present: NodeId,
    }

    fn fixture(dtype: DataType) -> Fixture {
        let mut graph = Graph::new();
        graph.set_opset_import("", 23);
        let q = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 2]));
        let mut inputs = vec![q];
        let mut attention_inputs = vec![Some(q)];
        let mut loads = Vec::new();
        for sequence in [1, 1, 3, 3] {
            let stored = graph.create_value(dtype, static_shape([1, 1, sequence, 2]));
            inputs.push(stored);
            let (widened, cast) = cast(&mut graph, stored, DataType::Float32);
            loads.push((stored, widened, cast));
        }
        attention_inputs.extend([Some(loads[0].1), Some(loads[1].1), None]);
        attention_inputs.extend([Some(loads[2].1), Some(loads[3].1)]);
        graph.set_inputs(inputs);
        let y = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 2]));
        let pk = graph.create_value(DataType::Float32, static_shape([1, 1, 4, 2]));
        let pv = graph.create_value(DataType::Float32, static_shape([1, 1, 4, 2]));
        let attention = graph.insert_node(Node::new(
            NodeId(0),
            "Attention",
            attention_inputs,
            vec![y, pk, pv],
        ));
        let (stored_pk, _) = cast(&mut graph, pk, dtype);
        let (stored_pv, _) = cast(&mut graph, pv, dtype);
        let past_shape = graph.create_value(DataType::Int64, static_shape([4]));
        let shape_past = graph.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(loads[2].1)],
            vec![past_shape],
        ));
        let present_shape = graph.create_value(DataType::Int64, static_shape([4]));
        let shape_present = graph.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(pk)],
            vec![present_shape],
        ));
        graph.set_outputs(vec![y, stored_pk, stored_pv, past_shape, present_shape]);
        Fixture {
            graph,
            attention,
            past_load: loads[2].2,
            past: loads[2].0,
            wide_past: loads[2].1,
            present: stored_pk,
            wide_present: pk,
            shape_past,
            shape_present,
        }
    }

    fn rewrite(graph: &mut Graph, id: NodeId) {
        let region = {
            let session = MatchSession::new(graph).unwrap();
            match recognize(graph, &session, id, KvComputePrecision::Storage).unwrap() {
                Recognition::Matched(region) => region,
                Recognition::Declined(reason) => panic!("{reason}"),
                Recognition::NotAttention => panic!("fixture must contain Attention"),
            }
        };
        region.apply(graph).unwrap();
        graph.validate().unwrap();
    }

    #[test]
    fn storage_rewrite_preserves_public_caches_and_eliminates_metadata_only_widening() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut f = fixture(dtype);
            let outputs = f.graph.outputs().to_vec();
            rewrite(&mut f.graph, f.attention);
            let node = f.graph.node(f.attention);
            assert_eq!(node.op_type, OP);
            assert_eq!(node.domain, crate::RUNTIME_DOMAIN);
            assert_eq!(Metadata::from_node(node).unwrap().source_opset, 23);
            assert_eq!(node.inputs[4], Some(f.past));
            assert_eq!(node.outputs[1], Some(f.present));
            assert_eq!(f.graph.outputs(), outputs);
            assert_eq!(f.graph.node(f.shape_past).inputs[0], Some(f.past));
            assert_eq!(f.graph.node(f.shape_present).inputs[0], Some(f.present));
            assert!(f.graph.try_node(f.past_load).is_none());
            assert!(
                f.graph
                    .nodes()
                    .iter()
                    .all(|(_, node)| node.op_type != "Cast")
            );
        }
    }

    #[test]
    fn storage_rewrite_retains_shared_real_float_consumers() {
        let mut f = fixture(DataType::Float16);
        let retained = f
            .graph
            .create_value(DataType::Float32, static_shape([1, 1, 3, 2]));
        f.graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(f.wide_past)],
            vec![retained],
        ));
        f.graph.add_output(retained);
        rewrite(&mut f.graph, f.attention);
        assert!(f.graph.try_node(f.past_load).is_some());
        assert_eq!(f.graph.node(f.shape_past).inputs[0], Some(f.past));
    }

    #[test]
    fn present_observers_include_direct_and_lexical_use_of_narrow_output() {
        let mut f = fixture(DataType::Float16);
        let observed = |graph: &Graph| {
            let session = MatchSession::new(graph).unwrap();
            let Recognition::Matched(region) =
                recognize(graph, &session, f.attention, KvComputePrecision::Storage).unwrap()
            else {
                panic!("fixture must match logical StorageAttention");
            };
            region.has_present_observers(graph, &session)
        };
        assert!(observed(&f.graph));
        f.graph.replace_input(f.shape_present, 0, Some(f.present));
        assert!(observed(&f.graph));

        let extent = f.graph.node(f.shape_present).outputs[0].unwrap();
        f.graph.set_outputs(
            f.graph
                .outputs()
                .iter()
                .copied()
                .filter(|&v| v != extent)
                .collect(),
        );
        f.graph.remove_node(f.shape_present);
        assert!(
            !observed(&f.graph),
            "publishing present as an output is not an observation"
        );

        f.graph
            .value_mut(f.present)
            .set_name(Some("captured_present".into()));
        let condition = f
            .graph
            .create_named_value("condition", DataType::Bool, vec![]);
        f.graph.add_input(condition);
        let extent = f.graph.create_value(DataType::Int64, static_shape([4]));
        let owner = f.graph.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![extent],
        ));
        f.graph.add_output(extent);
        for name in ["then_branch", "else_branch"] {
            let mut body = Graph::new();
            let cache = body.create_named_value(
                "captured_present",
                DataType::Float16,
                static_shape([1, 1, 4, 2]),
            );
            let shape = body.create_value(DataType::Int64, static_shape([4]));
            body.insert_node(Node::new(
                NodeId(0),
                "Shape",
                vec![Some(cache)],
                vec![shape],
            ));
            body.add_output(shape);
            f.graph.set_subgraph(owner, name, body);
        }
        assert!(!f.graph.has_uses(f.present));
        assert!(observed(&f.graph));
    }

    #[test]
    fn storage_rewrite_retains_widening_captured_by_if() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut f = fixture(dtype);
            let observed_shapes =
                [f.shape_past, f.shape_present].map(|id| f.graph.node(id).outputs[0].unwrap());
            f.graph.set_outputs(
                f.graph
                    .outputs()
                    .iter()
                    .copied()
                    .filter(|value| !observed_shapes.contains(value))
                    .collect(),
            );
            f.graph.remove_node(f.shape_past);
            f.graph.remove_node(f.shape_present);
            f.graph
                .value_mut(f.wide_past)
                .set_name(Some("captured_wide_past".into()));

            let condition = f
                .graph
                .create_named_value("condition", DataType::Bool, vec![]);
            f.graph.add_input(condition);
            let branch_shape = f.graph.value(f.wide_past).shape().to_vec();
            let output = f
                .graph
                .create_value(DataType::Float32, branch_shape.clone());
            let owner = f.graph.insert_node(Node::new(
                NodeId(0),
                "If",
                vec![Some(condition)],
                vec![output],
            ));
            f.graph.add_output(output);
            for name in ["then_branch", "else_branch"] {
                let mut body = Graph::new();
                let wide = body.create_named_value(
                    "captured_wide_past",
                    DataType::Float32,
                    branch_shape.clone(),
                );
                let returned = body.create_value(DataType::Float32, branch_shape.clone());
                body.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(wide)],
                    vec![returned],
                ));
                body.add_output(returned);
                f.graph.set_subgraph(owner, name, body);
            }
            assert_eq!(f.graph.consumers(f.wide_past), vec![f.attention]);
            assert!(
                MatchSession::new(&f.graph)
                    .unwrap()
                    .has_lexical_capture(f.wide_past)
            );
            rewrite(&mut f.graph, f.attention);
            assert_eq!(f.graph.node(f.attention).inputs[4], Some(f.past));
            assert!(f.graph.try_node(f.past_load).is_some());
            assert!(
                MatchSession::new(&f.graph)
                    .unwrap()
                    .has_lexical_capture(f.wide_past)
            );
        }
    }

    #[test]
    fn storage_rewrite_keeps_current_operand_rounding_and_redirects_size_queries() {
        let mut f = fixture(DataType::Float16);
        let wide = f.graph.node(f.attention).inputs[1].unwrap();
        let load = f.graph.value(wide).producer.unwrap();
        let rounded = f.graph.node(load).inputs[0].unwrap();
        let source = f
            .graph
            .create_value(DataType::Float32, f.graph.value(rounded).shape().to_vec());
        let mut inputs = f.graph.inputs().to_vec();
        inputs.retain(|value| *value != rounded);
        f.graph.set_inputs(inputs);
        f.graph.add_input(source);
        let mut rounding = Node::new(NodeId(0), "Cast", vec![Some(source)], vec![rounded]);
        rounding
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
        let rounding = f.graph.insert_node(rounding);
        f.graph.node_mut(f.shape_past).set_op_type("Size");
        let size = f.graph.node(f.shape_past).outputs[0].unwrap();
        f.graph
            .value_mut(size)
            .set_tensor_facts(DataType::Int64, vec![]);
        rewrite(&mut f.graph, f.attention);
        assert_eq!(f.graph.node(f.attention).inputs[1], Some(rounded));
        assert_eq!(f.graph.value(rounded).producer, Some(rounding));
        assert!(f.graph.try_node(load).is_none());
        assert_eq!(f.graph.node(f.shape_past).inputs[0], Some(f.past));
    }

    #[test]
    fn storage_rewrite_preserves_resolved_revision_and_defers_unknown_types() {
        let mut f = fixture(DataType::Float16);
        f.graph.set_opset_import("", 29);
        rewrite(&mut f.graph, f.attention);
        assert_eq!(
            Metadata::from_node(f.graph.node(f.attention))
                .unwrap()
                .source_opset,
            25
        );
        let mut f = fixture(DataType::Float16);
        f.graph.mark_value_type_unknown(f.wide_past);
        let session = MatchSession::new(&f.graph).unwrap();
        assert!(matches!(
            recognize(&f.graph, &session, f.attention, KvComputePrecision::Storage).unwrap(),
            Recognition::Declined(reason) if reason.contains("unresolved")
        ));
    }

    #[test]
    fn storage_rewrite_declines_published_float_cache_and_mismatched_storage() {
        let mut f = fixture(DataType::Float16);
        f.graph.add_output(f.wide_present);
        let session = MatchSession::new(&f.graph).unwrap();
        assert!(matches!(
            recognize(&f.graph, &session, f.attention, KvComputePrecision::Storage).unwrap(),
            Recognition::Declined(reason) if reason.contains("itself published")
        ));
        drop(session);
        let mut outputs = f.graph.outputs().to_vec();
        outputs.retain(|value| *value != f.wide_present);
        f.graph.set_outputs(outputs);
        f.graph.value_mut(f.past).set_dtype(DataType::BFloat16);
        let session = MatchSession::new(&f.graph).unwrap();
        assert!(matches!(
            recognize(&f.graph, &session, f.attention, KvComputePrecision::Storage).unwrap(),
            Recognition::Declined(reason) if reason.contains("storage dtypes differ")
        ));
    }

    #[test]
    fn temporary_precision_is_explicit_and_never_legalizes_bad_standard_types() {
        let mut f = fixture(DataType::Float32);
        let session = MatchSession::new(&f.graph).unwrap();
        assert!(matches!(
            recognize(&f.graph, &session, f.attention, KvComputePrecision::Storage).unwrap(),
            Recognition::Declined(reason) if reason.contains("existing Float32")
        ));
        let region = match recognize(&f.graph, &session, f.attention, KvComputePrecision::Float16)
            .unwrap()
        {
            Recognition::Matched(region) => region,
            _ => panic!("explicit temporary precision must accept Float32 history"),
        };
        drop(session);
        region.apply(&mut f.graph).unwrap();
        let node = f.graph.node(f.attention);
        assert_eq!(
            Metadata::from_node(node).unwrap().compute,
            KvComputePrecision::Float16
        );
        assert_eq!(
            f.graph.value(node.inputs[4].unwrap()).dtype(),
            DataType::Float32
        );

        let mut f = fixture(DataType::Float16);
        let key = f.graph.node(f.attention).inputs[1].unwrap();
        f.graph.value_mut(key).set_dtype(DataType::Float16);
        let session = MatchSession::new(&f.graph).unwrap();
        assert!(matches!(
            recognize(&f.graph, &session, f.attention, KvComputePrecision::Float16).unwrap(),
            Recognition::Declined(reason) if reason.contains("T1 relationship")
        ));
    }

    #[test]
    fn storage_attention_requires_source_revision_and_rejects_unknown_precision() {
        let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
        assert!(
            Metadata::from_node(&node)
                .unwrap_err()
                .contains(SOURCE_OPSET)
        );
        node.attributes
            .insert(SOURCE_OPSET.into(), Attribute::Int(23));
        for precision in [
            KvComputePrecision::Storage,
            KvComputePrecision::Float32,
            KvComputePrecision::Float16,
            KvComputePrecision::BFloat16,
        ] {
            node.attributes
                .insert(KV_COMPUTE_DTYPE.into(), precision.attribute());
            let metadata = Metadata::from_node(&node).unwrap();
            assert_eq!(metadata.source_opset, 23);
            assert_eq!(metadata.compute, precision);
        }
        node.attributes
            .insert(KV_COMPUTE_DTYPE.into(), Attribute::String("float16".into()));
        assert!(
            Metadata::from_node(&node)
                .unwrap_err()
                .contains("retained-state dtype")
        );
    }
}
