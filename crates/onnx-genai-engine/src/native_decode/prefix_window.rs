//! Structural proof for the explicit Mobius prefix-window Attention boundary.

use super::{NativePastMap, paged_gqa::RetainedRows};
use anyhow::{Context, Result, ensure};
use onnx_genai_metadata::{DecoderAbi, KvOwnership, StateAliasing, StateUpdate};
use onnx_runtime_ir::{DataType, Dim, Graph, Node, ValueId, WeightRef};
use onnx_runtime_session::{HostTensorAllocator, Tensor};

pub(super) struct PrefixWindowProof {
    pub prefix: usize,
    pub window: usize,
}

pub(super) struct Binding {
    kv: [String; 2],
    history: String,
    pub positions: String,
    proof: PrefixWindowProof,
}

impl Binding {
    pub fn resolve(graph: &Graph, abi: &DecoderAbi) -> Option<Self> {
        graph
            .nodes()
            .values()
            .filter(|n| {
                n.domain().is_empty()
                    && n.op_type == "Attention"
                    && n.inputs().get(3).is_some_and(Option::is_some)
            })
            .find_map(|node| {
                let proof = match prove(graph, abi, node) {
                    Ok(proof) => proof,
                    Err(reason) => {
                        tracing::debug!(%reason, "retaining dense Native Attention");
                        return None;
                    }
                };
                let kv = [
                    abi.kv_inputs.as_ref()?[0].clone(),
                    abi.kv_inputs.as_ref()?[1].clone(),
                ];
                let history = abi.state_pairs.as_ref()?[0].input.clone();
                Some(Self {
                    kv,
                    history,
                    positions: abi.position_ids_input.clone()?,
                    proof,
                })
            })
    }

    pub fn contains(&self, port: &str) -> bool {
        self.history == port || self.kv.iter().any(|name| name == port)
    }

    fn cut(&self, cursor: usize) -> RetainedRows {
        RetainedRows::at(cursor, self.proof.prefix, self.proof.window - 1)
    }

    pub fn validate_cut(&self, state: &NativePastMap, cursor: usize) -> Result<()> {
        let cut = self.cut(cursor);
        for port in &self.kv {
            ensure!(
                state
                    .get(port)
                    .map_or(cursor == 0, |t| t.shape.get(2) == Some(&cut.len())),
                "prefix-window '{port}' lacks the retained rows for cursor {cursor}; restore the matching checkpoint"
            );
        }
        if let Some(history) = state.get(&self.history) {
            self.validate_positions(history, cut.len(), |row| cut.position(row))?;
        } else {
            ensure!(
                cursor == 0,
                "prefix-window checkpoint has no coordinate history at cursor {cursor}"
            );
        }
        Ok(())
    }

    pub fn validate_positions(
        &self,
        tensor: &Tensor,
        rows: usize,
        position: impl Fn(usize) -> usize,
    ) -> Result<()> {
        let bytes = tensor.try_as_host_bytes()?;
        ensure!(
            tensor.dtype == DataType::Int32
                && tensor.shape == [1, rows]
                && rows.checked_mul(4) == Some(bytes.len())
                && bytes
                    .chunks_exact(4)
                    .enumerate()
                    .all(|(row, bytes)| i32::try_from(position(row))
                        .is_ok_and(|expected| bytes == expected.to_le_bytes())),
            "prefix-window coordinate history disagrees with the absolute causal cut; supply sequential absolute positions or restore the matching checkpoint"
        );
        Ok(())
    }

    pub fn stage(
        &self,
        allocator: &HostTensorAllocator,
        port: &str,
        tensor: &Tensor,
        cursor: usize,
        end: usize,
    ) -> Result<Tensor> {
        let before = self.cut(cursor);
        let after = self.cut(end);
        let incoming = end - cursor;
        let source_rows = before.len() + incoming;
        let logical = |row| {
            if row < before.len() {
                before.position(row)
            } else {
                cursor + (row - before.len())
            }
        };
        let source = |row| {
            let position = after.position(row);
            if position >= cursor {
                Ok(before.len() + (position - cursor))
            } else {
                before.slot(position).context(
                    "prefix-window output references an evicted row; restore the matching cut",
                )
            }
        };
        let mut shape = tensor.shape.clone();
        let (axis, heads, row_bytes) = if port == self.history {
            self.validate_positions(tensor, source_rows, logical)?;
            (1, 1, 4)
        } else {
            let [1, heads, rows, width] = shape.as_slice() else {
                anyhow::bail!("prefix-window present K/V '{port}' must be batch-one rank-four");
            };
            ensure!(
                tensor.dtype == DataType::Float32 && *rows == source_rows,
                "prefix-window present K/V '{port}' does not cover the aligned retained rows and append"
            );
            (
                2,
                *heads,
                width
                    .checked_mul(4)
                    .context("prefix-window K/V row byte length overflows")?,
            )
        };
        let bytes = tensor.try_as_host_bytes()?;
        shape[axis] = after.len();
        ensure!(
            heads
                .checked_mul(source_rows)
                .and_then(|n| n.checked_mul(row_bytes))
                == Some(bytes.len()),
            "prefix-window '{port}' output backing does not match its declared retained shape"
        );
        Ok(allocator.fill(tensor.dtype, shape, |out| {
            for head in 0..heads {
                for row in 0..after.len() {
                    let src = (head * source_rows + source(row)?) * row_bytes;
                    let dst = (head * after.len() + row) * row_bytes;
                    out[dst..dst + row_bytes].copy_from_slice(&bytes[src..src + row_bytes]);
                }
            }
            Ok(())
        })?)
    }
}

fn op<'a>(graph: &'a Graph, output: ValueId, kind: &str, arity: usize) -> Result<&'a Node> {
    let node = graph.node(
        graph
            .value(output)
            .producer()
            .context("expected a produced mask edge")?,
    );
    ensure!(
        node.domain().is_empty()
            && node.op_type == kind
            && node.inputs().len() == arity
            && node.inputs().iter().all(Option::is_some)
            && node.outputs() == [Some(output)]
            && !node.has_runtime_artifact()
            && node.overload.is_empty(),
        "expected standard {kind} in prefix-window mask, found {}::{}",
        node.domain(),
        node.op_type
    );
    Ok(node)
}

fn literal(
    graph: &Graph,
    value: ValueId,
    shape: &[usize],
    expected: Option<&[i64]>,
) -> Result<Vec<i64>> {
    ensure!(
        graph.is_constant_initializer(value),
        "prefix-window mask control must be a non-overridable initializer"
    );
    let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&value) else {
        anyhow::bail!("prefix-window mask control must be inline; retain dense attention");
    };
    ensure!(
        tensor.dtype == DataType::Int64
            && tensor.dims == shape
            && tensor.checked_expected_bytes() == Some(tensor.data.len()),
        "prefix-window mask control must have the expected int64 shape {shape:?}"
    );
    let values: Vec<_> = tensor
        .data
        .chunks_exact(8)
        .map(|word| i64::from_le_bytes(word.try_into().expect("eight-byte chunk")))
        .collect();
    ensure!(
        expected.is_none_or(|expected| values == expected),
        "prefix-window mask axes differ from the supported layout"
    );
    Ok(values)
}

fn input(node: &Node, index: usize) -> ValueId {
    node.inputs()[index].expect("checked node arity and presence")
}

pub(super) fn prove(
    graph: &Graph,
    abi: &DecoderAbi,
    attention: &Node,
) -> Result<PrefixWindowProof> {
    let [Some(q), Some(k), Some(v), Some(mask), Some(pk), Some(pv)] = attention.inputs()
    else {
        anyhow::bail!("prefix-window Attention requires six explicit Q/K/V/mask/past operands");
    };
    let [Some(_), Some(ck), Some(cv)] = attention.outputs() else {
        anyhow::bail!("prefix-window Attention requires explicit context and present K/V outputs");
    };
    ensure!(
        attention.domain().is_empty()
            && attention.op_type == "Attention"
            && attention.attr("is_causal").and_then(|a| a.as_int()) == Some(0)
            && !attention.has_runtime_artifact()
            && attention.overload.is_empty(),
        "prefix-window Attention must use only explicit mask causality"
    );
    let name = |id| graph.value(id).name.as_deref();
    let captures = graph.captured_inputs_by_node();
    let uncaptured = |id| !captures.values().any(|values| values.contains(&id));
    let owned_input = |id| {
        graph.inputs().contains(&id)
            && !graph.outputs().contains(&id)
            && !graph.is_initializer(id)
            && uncaptured(id)
    };
    let owned_output = |id| {
        graph.outputs().contains(&id)
            && !graph.inputs().contains(&id)
            && !graph.has_uses(id)
            && uncaptured(id)
    };
    let names =
        |ports: [ValueId; 2]| -> Option<[&str; 2]> { Some([name(ports[0])?, name(ports[1])?]) };
    let past = names([*pk, *pv]).context("prefix-window past K/V must be named")?;
    let present = names([*ck, *cv]).context("prefix-window present K/V must be named")?;
    ensure!(
        pk != pv
            && ck != cv
            && abi.kv_ownership == Some(KvOwnership::Owned)
            && abi.kv_inputs.as_deref().is_some_and(|p| p == past)
            && abi.kv_outputs.as_deref().is_some_and(|p| p == present)
            && abi.state_groups.iter().any(|g| g.sequence_axis == Some(2)
                && g.aliasing == StateAliasing::Forbidden
                && g.update == Some(StateUpdate::Append)
                && g.ports.len() == 2
                && past.into_iter().zip(present).all(|(input, output)| g
                    .ports
                    .iter()
                    .any(|port| port.input == input && port.output == output))),
        "prefix-window Attention requires one explicitly owned, non-aliasing, append K/V pair"
    );
    for (index, (&from, &to)) in [pk, pv].into_iter().zip([ck, cv]).enumerate() {
        ensure!(
            owned_input(from)
                && owned_output(to)
                && graph.uses(from) == [(attention.id(), 4 + index as u32)],
            "prefix-window K/V ports are shared, captured or not graph-owned"
        );
    }

    let and = op(graph, *mask, "And", 2)?;
    let union = op(graph, input(and, 0), "Or", 2)?;
    let causal = op(graph, input(and, 1), "LessOrEqual", 2)?;
    let prefix_test = op(graph, input(union, 0), "Less", 2)?;
    let local = op(graph, input(union, 1), "Greater", 2)?;
    let lower = op(graph, input(local, 1), "Sub", 2)?;
    let key_matrix = input(causal, 0);
    let query_matrix = input(causal, 1);
    ensure!(
        input(prefix_test, 0) == key_matrix
            && input(local, 0) == key_matrix
            && input(lower, 0) == query_matrix,
        "prefix, window and causality must use the same coordinate edges"
    );
    let positive = |value| -> Result<usize> {
        usize::try_from(literal(graph, value, &[], None)?[0])
            .ok()
            .filter(|n| *n > 0)
            .context("prefix and window lengths must be positive")
    };
    let (prefix, window) = (positive(input(prefix_test, 1))?, positive(input(lower, 1))?);
    let coordinates = |matrix, axes: &[i64]| -> Result<(ValueId, &Node)> {
        let unsqueeze = op(graph, matrix, "Unsqueeze", 2)?;
        literal(graph, input(unsqueeze, 1), &[axes.len()], Some(axes))?;
        let cast = op(graph, input(unsqueeze, 0), "Cast", 1)?;
        ensure!(
            cast.attr("to").and_then(|a| a.as_int()) == Some(7),
            "prefix-window coordinates must widen to int64"
        );
        Ok((input(cast, 0), cast))
    };
    let (history_out, history_cast) = coordinates(key_matrix, &[1, 2])?;
    let (query_pos, query_cast) = coordinates(query_matrix, &[1, 3])?;
    let append = op(graph, history_out, "Concat", 2)?;
    ensure!(
        append.attr("axis").and_then(|a| a.as_int()) == Some(1)
            && input(append, 1) == query_pos
            && graph.inputs().contains(&query_pos)
            && name(query_pos).is_some()
            && name(query_pos) == abi.position_ids_input.as_deref(),
        "prefix-window history must append the declared current position input on axis 1"
    );
    let history_in = input(append, 0);
    let (history_input, history_output) = (name(history_in), name(history_out));
    ensure!(
        owned_input(history_in)
            && graph.outputs().contains(&history_out)
            && !graph.inputs().contains(&history_out)
            && uncaptured(history_out)
            && graph.uses(history_in) == [(append.id(), 0)]
            && graph.uses(history_out) == [(history_cast.id(), 0)]
            && abi
                .state_pairs
                .as_deref()
                .is_some_and(|pairs| pairs.len() == 1
                    && history_input == Some(pairs[0].input.as_str())
                    && history_output == Some(pairs[0].output.as_str())),
        "prefix-window coordinate history must be a declared exclusive append edge; keep shared history dense"
    );
    let key_layout = op(graph, key_matrix, "Unsqueeze", 2)?;
    let query_layout = op(graph, query_matrix, "Unsqueeze", 2)?;
    for (edge, users) in [
        (input(key_layout, 0), vec![(key_layout.id(), 0)]),
        (input(query_layout, 0), vec![(query_layout.id(), 0)]),
        (
            key_matrix,
            vec![(causal.id(), 0), (local.id(), 0), (prefix_test.id(), 0)],
        ),
        (query_matrix, vec![(causal.id(), 1), (lower.id(), 0)]),
        (input(local, 1), vec![(local.id(), 1)]),
        (input(union, 0), vec![(union.id(), 0)]),
        (input(union, 1), vec![(union.id(), 1)]),
        (input(and, 0), vec![(and.id(), 0)]),
        (input(and, 1), vec![(and.id(), 1)]),
        (*mask, vec![(attention.id(), 3)]),
    ] {
        let actual = graph.uses(edge);
        ensure!(
            actual.len() == users.len()
                && users.iter().all(|user| actual.contains(user))
                && !graph.outputs().contains(&edge)
                && uncaptured(edge),
            "prefix-window mask has shared, exposed or captured coordinate edges; keep shared history dense"
        );
    }
    ensure!(
        query_cast.id() != history_cast.id(),
        "prefix-window query and history must be independent edges"
    );

    let shape = |id| graph.value(id).shape();
    let [
        batch @ (Dim::Static(1) | Dim::Symbolic(_)),
        forward,
        Dim::Static(query_width),
    ] = shape(*q)
    else {
        anyhow::bail!(
            "prefix-window Attention requires rank-three query with batch one or a declared batch symbol"
        );
    };
    let [
        cache_batch,
        Dim::Static(kv_heads),
        past_rows,
        Dim::Static(width),
    ] = shape(*pk)
    else {
        anyhow::bail!("prefix-window past K/V must use head-major storage");
    };
    let heads = |attr| {
        attention
            .attr(attr)
            .and_then(|a| a.as_int())
            .and_then(|n| usize::try_from(n).ok())
    };
    let query_heads = heads("q_num_heads")
        .context("prefix-window Attention requires explicit query head count")?;
    let kv_width = kv_heads
        .checked_mul(*width)
        .context("prefix-window K/V width overflows")?;
    ensure!(
        *kv_heads > 0
            && *width > 0
            && query_heads > 0
            && heads("kv_num_heads") == Some(*kv_heads)
            && query_heads.is_multiple_of(*kv_heads)
            && query_heads.checked_mul(*width) == Some(*query_width)
            && *forward != Dim::Static(0)
            && batch == cache_batch
            && shape(*pk) == shape(*pv)
            && shape(*k) == shape(*v)
            && shape(*k) == [*batch, *forward, Dim::Static(kv_width)]
            && [q, k, v, pk, pv]
                .into_iter()
                .all(|&id| graph.value(id).dtype() == DataType::Float32)
            && shape(query_pos) == [*batch, *forward]
            && shape(history_in) == [*batch, *past_rows]
            && [query_pos, history_in]
                .into_iter()
                .all(|id| graph.value(id).dtype() == DataType::Int32),
        "prefix-window history and K/V row extents must agree in f32 Attention"
    );
    Ok(PrefixWindowProof { prefix, window })
}
