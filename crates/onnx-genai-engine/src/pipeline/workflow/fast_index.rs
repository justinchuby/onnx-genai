//! Load-time precomputed metadata for zero-overhead generic workflow execution.
//!
//! Every property here is a pure function of `(WorkflowSpec, CompiledWorkflow)`
//! computed once when a [`WorkflowPlan`] is frozen. Hoisting these analyses out
//! of the per-step interpreter loop eliminates repeated full-graph AST walks,
//! map cloning, string formatting, and linear state-plan scans on every token.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use onnx_genai_metadata::lowering::CompiledWorkflow;
use onnx_genai_metadata::state_plan::StateFinalWriter;
use onnx_genai_metadata::{
    StateAliasing, StatePortAccess, StateUpdate, WorkflowLoopCarry, WorkflowNode,
    WorkflowOutputRole, WorkflowSpec,
};

use super::values::{collect_workflow_value_uses, for_each_workflow_emit};

/// Shared empty symbol set to avoid per-invoke `HashSet::new()` allocations.
pub(crate) static EMPTY_SYMBOL_SET: LazyLock<HashSet<String>> = LazyLock::new(HashSet::new);

/// Precomputed per-carry ownership and liveness decisions for one loop body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledCarryFlags {
    pub(crate) unique_next_when_all_active: bool,
    pub(crate) input_shared_in_body: bool,
    pub(crate) drop_stale_body_output_when_all_active: bool,
    pub(crate) can_move_output_when_all_active: bool,
    pub(crate) drop_body_input_before_move: bool,
    pub(crate) has_service_group: bool,
}

/// Precomputed loop-level facts for one `WorkflowNode::Loop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledLoopAnalysis {
    pub(crate) emits_generation_tokens: bool,
    pub(crate) carries: Vec<CompiledCarryFlags>,
}

/// Precomputed per-component facts used on every `Invoke`.
#[derive(Debug, Clone)]
pub(crate) struct CompiledComponentMeta {
    pub(crate) stage_key: String,
    pub(crate) shared_aliased_ports: HashMap<String, String>,
    pub(crate) shared_aliased_inputs: HashSet<String>,
    pub(crate) has_multi_cell_ports: bool,
    pub(crate) output_ownership_companions: std::collections::BTreeSet<String>,
    /// Output port -> axis indices whose declared state cell has `Growing` or
    /// `Bounded` recurrence. Only those specific `(port, axis)` pairs may
    /// advance beyond the component's input symbol binding on an invocation.
    pub(crate) dynamic_output_axes: HashMap<String, Vec<usize>>,
}

/// Frozen, `Send + Sync` fast-path index stored inside `Arc<WorkflowPlan>`.
#[derive(Debug, Clone)]
pub(crate) struct WorkflowFastIndex {
    loops: HashMap<usize, CompiledLoopAnalysis>,
    final_state_writer_bindings: HashSet<String>,
    has_indexed_scatter: bool,
    indexed_scatter_components: HashSet<String>,
    components: HashMap<String, CompiledComponentMeta>,
}

impl WorkflowFastIndex {
    pub(crate) fn build(workflow: &WorkflowSpec, compiled: &CompiledWorkflow) -> Self {
        let mut loops = HashMap::new();
        collect_loops(compiled.graph(), compiled.graph(), workflow, &mut loops);

        let final_state_writer_bindings = compiled
            .state_plan()
            .cells()
            .filter_map(|(_, state)| match state.final_writer.as_ref() {
                Some(StateFinalWriter::Writer(writer)) => Some(writer.binding.clone()),
                _ => None,
            })
            .collect();

        let mut indexed_scatter_components = HashSet::new();
        if let Some(serving) = workflow.serving.as_ref() {
            for group in serving.state_service.groups.values() {
                if let Some(StateUpdate::IndexedScatter {
                    write_indices_ports,
                    ..
                }) = &group.update
                {
                    indexed_scatter_components.extend(write_indices_ports.keys().cloned());
                }
            }
        }
        let has_indexed_scatter = !indexed_scatter_components.is_empty();

        let mut carry_output_axes: HashMap<String, Vec<usize>> = HashMap::new();
        collect_loop_carry_dynamic_outputs(compiled.graph(), workflow, &mut carry_output_axes);

        let mut components = HashMap::with_capacity(workflow.components.len());
        for (name, declaration) in &workflow.components {
            let mut shared_aliased_ports = HashMap::new();
            let mut output_port_claim_counts: HashMap<&str, usize> = HashMap::new();
            let mut input_port_claim_counts: HashMap<&str, usize> = HashMap::new();
            let mut dynamic_output_axes: HashMap<String, Vec<usize>> = HashMap::new();
            if let Some(serving) = workflow.serving.as_ref() {
                for group in serving.state_service.groups.values() {
                    if let Some(aliases) = group.ports.get(name) {
                        for (cell_name, alias) in aliases {
                            *input_port_claim_counts
                                .entry(alias.input.as_str())
                                .or_default() += 1;
                            if let Some(output) = &alias.output {
                                *output_port_claim_counts.entry(output.as_str()).or_default() += 1;
                                if let Some(state) = workflow.state.get(cell_name)
                                    && let onnx_genai_metadata::ShapeRecurrence::Growing {
                                        axis,
                                        ..
                                    }
                                    | onnx_genai_metadata::ShapeRecurrence::Bounded {
                                        axis,
                                        ..
                                    } = &state.recurrence
                                {
                                    let axes =
                                        dynamic_output_axes.entry(output.clone()).or_default();
                                    if !axes.contains(axis) {
                                        axes.push(*axis);
                                    }
                                }
                            }
                        }
                    }
                }
                for group in serving.state_service.groups.values() {
                    if group.aliasing == StateAliasing::Forbidden {
                        continue;
                    }
                    if let Some(aliases) = group.ports.get(name) {
                        for alias in aliases.values() {
                            // A shared component invoked across multiple passes
                            // (e.g. a looped-transformer recurrent block) binds
                            // distinct state cells to the same port name; never
                            // skip refreshing its input buffer across passes.
                            if alias.access == StatePortAccess::ReadWrite
                                && let Some(output) = &alias.output
                                && input_port_claim_counts.get(alias.input.as_str()).copied()
                                    == Some(1)
                                && output_port_claim_counts.get(output.as_str()).copied() == Some(1)
                            {
                                shared_aliased_ports.insert(output.clone(), alias.input.clone());
                            }
                        }
                    }
                }
            }
            collect_component_dynamic_output_axes(
                compiled.graph(),
                name,
                &carry_output_axes,
                &mut dynamic_output_axes,
            );
            let has_multi_cell_ports = input_port_claim_counts.values().any(|&count| count > 1)
                || output_port_claim_counts.values().any(|&count| count > 1);
            let shared_aliased_inputs = shared_aliased_ports.values().cloned().collect();
            let output_ownership_companions =
                super::super::batching::component_output_ownership_companions(declaration);
            components.insert(
                name.clone(),
                CompiledComponentMeta {
                    stage_key: format!("component:{name}"),
                    shared_aliased_ports,
                    shared_aliased_inputs,
                    has_multi_cell_ports,
                    output_ownership_companions,
                    dynamic_output_axes,
                },
            );
        }

        Self {
            loops,
            final_state_writer_bindings,
            has_indexed_scatter,
            indexed_scatter_components,
            components,
        }
    }

    #[inline]
    pub(crate) fn loop_analysis(&self, body: &WorkflowNode) -> Option<&CompiledLoopAnalysis> {
        self.loops.get(&(body as *const WorkflowNode as usize))
    }

    #[inline]
    pub(crate) fn is_final_state_writer(&self, binding: &str) -> bool {
        self.final_state_writer_bindings.contains(binding)
    }

    #[inline]
    pub(crate) fn has_indexed_scatter(&self) -> bool {
        self.has_indexed_scatter
    }

    #[inline]
    pub(crate) fn component_has_indexed_scatter(&self, component: &str) -> bool {
        self.has_indexed_scatter && self.indexed_scatter_components.contains(component)
    }

    #[inline]
    pub(crate) fn component(&self, component: &str) -> Option<&CompiledComponentMeta> {
        self.components.get(component)
    }
}

/// Insert `value` into `values`, reusing the existing `String` key allocation
/// whenever `key` already exists in the map.
#[inline]
pub(crate) fn upsert_tensor_value(
    values: &mut super::super::PipelineTensors,
    key: &str,
    value: onnx_genai_model_io::Value,
) {
    if let Some(slot) = values.get_mut(key) {
        *slot = value;
    } else {
        values.insert(key.to_owned(), value);
    }
}

/// Analyze one loop body once (used at load time and as a fallback if a caller
/// drives an ad-hoc loop outside `compiled_workflow`).
pub(crate) fn analyze_loop(
    root: &WorkflowNode,
    workflow: &WorkflowSpec,
    body: &WorkflowNode,
    carried: &[WorkflowLoopCarry],
) -> CompiledLoopAnalysis {
    let mut emits_generation_tokens = false;
    for_each_workflow_emit(body, &mut |node| {
        if let WorkflowNode::Emit { output, .. } = node
            && workflow
                .outputs
                .get(output)
                .is_some_and(|declared| declared.role == WorkflowOutputRole::Tokens)
        {
            emits_generation_tokens = true;
        }
    });

    if carried.is_empty() {
        return CompiledLoopAnalysis {
            emits_generation_tokens,
            carries: Vec::new(),
        };
    }

    let mut body_uses: HashMap<String, usize> = HashMap::new();
    let mut body_defines = HashSet::new();
    let mut outside_uses = HashSet::new();
    let mut has_opaque_island = false;

    collect_workflow_value_uses(body, &mut body_uses);
    collect_always_defined(body, &mut body_defines, &mut has_opaque_island);
    collect_uses_outside_body(
        root,
        workflow,
        body,
        &mut outside_uses,
        &mut has_opaque_island,
    );

    let mut next_counts: HashMap<&str, usize> = HashMap::with_capacity(carried.len());
    let mut input_counts: HashMap<&str, usize> = HashMap::with_capacity(carried.len());
    let mut output_counts: HashMap<&str, usize> = HashMap::with_capacity(carried.len());
    for carry in carried {
        *next_counts.entry(carry.next.as_str()).or_default() += 1;
        *input_counts.entry(carry.body_input.as_str()).or_default() += 1;
        *output_counts.entry(carry.body_output.as_str()).or_default() += 1;
    }

    let carries = carried
        .iter()
        .map(|carry| {
            let has_service_group = workflow
                .state
                .get(&carry.cell)
                .is_some_and(|s| s.service_group.is_some());
            let unique_next_when_all_active = !has_opaque_island
                && next_counts.get(carry.next.as_str()).copied() == Some(1)
                && !body_uses.contains_key(carry.next.as_str())
                && !outside_uses.contains(carry.next.as_str());
            let input_reads = body_uses
                .get(carry.body_input.as_str())
                .copied()
                .unwrap_or(0);
            let input_shared_in_body = has_opaque_island
                || input_reads > 1
                || input_counts.get(carry.body_input.as_str()).copied() != Some(1)
                || (carry.body_input != carry.next && body_uses.contains_key(carry.next.as_str()));
            let body_defines_output = body_defines.contains(carry.body_output.as_str());
            let unique_output = output_counts.get(carry.body_output.as_str()).copied() == Some(1);
            let outside_reads_output = outside_uses.contains(carry.body_output.as_str());
            let drop_stale_body_output_when_all_active = !has_opaque_island
                && body_defines_output
                && carry.body_output != carry.body_input
                && carry.body_output != carry.next
                && unique_output
                && !body_uses.contains_key(carry.body_output.as_str())
                && !outside_reads_output;
            let can_move_output_when_all_active =
                !has_opaque_island && body_defines_output && unique_output && !outside_reads_output;
            let drop_body_input_before_move = carry.body_input != carry.next
                && carry.body_input != carry.body_output
                && input_counts.get(carry.body_input.as_str()).copied() == Some(1)
                && !outside_uses.contains(carry.body_input.as_str());
            CompiledCarryFlags {
                unique_next_when_all_active,
                input_shared_in_body,
                drop_stale_body_output_when_all_active,
                can_move_output_when_all_active,
                drop_body_input_before_move,
                has_service_group,
            }
        })
        .collect();

    CompiledLoopAnalysis {
        emits_generation_tokens,
        carries,
    }
}

fn collect_loops(
    root: &WorkflowNode,
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    out: &mut HashMap<usize, CompiledLoopAnalysis>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for child in nodes {
                collect_loops(root, child, workflow, out);
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            carried,
            ..
        } => {
            let key = body.as_ref() as *const WorkflowNode as usize;
            out.insert(key, analyze_loop(root, workflow, body, carried));
            collect_loops(root, setup, workflow, out);
            collect_loops(root, body, workflow, out);
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for case in cases.values() {
                collect_loops(root, case, workflow, out);
            }
            if let Some(default) = default {
                collect_loops(root, default, workflow, out);
            }
        }
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Emit { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

fn collect_always_defined(
    node: &WorkflowNode,
    defined: &mut HashSet<String>,
    has_opaque_island: &mut bool,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for step in nodes {
                collect_always_defined(step, defined, has_opaque_island);
            }
        }
        WorkflowNode::Invoke { outputs, .. } => {
            for value in outputs.values() {
                defined.insert(value.clone());
            }
        }
        WorkflowNode::Branch { outputs, .. } => {
            for value in outputs.keys() {
                defined.insert(value.clone());
            }
        }
        WorkflowNode::Transfer { output, .. } => {
            defined.insert(output.clone());
        }
        WorkflowNode::Loop { setup, .. } => {
            collect_always_defined(setup, defined, has_opaque_island);
        }
        WorkflowNode::Emit { .. } => {}
        WorkflowNode::ExecutionIsland { .. } => {
            *has_opaque_island = true;
        }
    }
}

fn collect_uses_outside_body(
    root: &WorkflowNode,
    workflow: &WorkflowSpec,
    body: &WorkflowNode,
    uses: &mut HashSet<String>,
    has_opaque_island: &mut bool,
) {
    fn walk(
        node: &WorkflowNode,
        skip: *const WorkflowNode,
        uses: &mut HashSet<String>,
        has_opaque_island: &mut bool,
    ) {
        if std::ptr::eq(node, skip) {
            return;
        }
        match node {
            WorkflowNode::Sequence { nodes } => {
                for step in nodes {
                    walk(step, skip, uses, has_opaque_island);
                }
            }
            WorkflowNode::Invoke { inputs, .. } => {
                for value in inputs.values() {
                    uses.insert(value.clone());
                }
            }
            WorkflowNode::Emit {
                value,
                when,
                valid_length,
                ..
            } => {
                uses.insert(value.clone());
                if let Some(when) = when {
                    uses.insert(when.clone());
                }
                if let Some(valid_length) = valid_length {
                    uses.insert(valid_length.clone());
                }
            }
            WorkflowNode::Loop {
                setup,
                body: inner_body,
                continue_when,
                max_iterations,
                carried,
                ..
            } => {
                uses.insert(continue_when.clone());
                uses.insert(max_iterations.clone());
                if !std::ptr::eq(inner_body.as_ref(), skip) {
                    for carry in carried {
                        uses.insert(carry.current.clone());
                        uses.insert(carry.body_output.clone());
                    }
                }
                walk(setup, skip, uses, has_opaque_island);
                walk(inner_body, skip, uses, has_opaque_island);
            }
            WorkflowNode::Branch {
                predicate,
                cases,
                default,
                outputs,
                ..
            } => {
                uses.insert(predicate.clone());
                for phi in outputs.values() {
                    for value in phi.cases.values() {
                        uses.insert(value.clone());
                    }
                    if let Some(default) = &phi.default {
                        uses.insert(default.clone());
                    }
                }
                for branch in cases.values() {
                    walk(branch, skip, uses, has_opaque_island);
                }
                if let Some(default) = default {
                    walk(default, skip, uses, has_opaque_island);
                }
            }
            WorkflowNode::Transfer { input, .. } => {
                uses.insert(input.clone());
            }
            WorkflowNode::ExecutionIsland { .. } => {
                *has_opaque_island = true;
            }
        }
    }

    for output in workflow.outputs.keys() {
        uses.insert(output.clone());
    }
    walk(root, body as *const WorkflowNode, uses, has_opaque_island);
}

fn collect_loop_carry_dynamic_outputs(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
    out: &mut HashMap<String, Vec<usize>>,
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for child in nodes {
                collect_loop_carry_dynamic_outputs(child, workflow, out);
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            carried,
            ..
        } => {
            for carry in carried {
                if let Some(state) = workflow.state.get(&carry.cell)
                    && let onnx_genai_metadata::ShapeRecurrence::Growing { axis, .. }
                    | onnx_genai_metadata::ShapeRecurrence::Bounded { axis, .. } =
                        &state.recurrence
                {
                    let axes = out.entry(carry.body_output.clone()).or_default();
                    if !axes.contains(axis) {
                        axes.push(*axis);
                    }
                }
            }
            collect_loop_carry_dynamic_outputs(setup, workflow, out);
            collect_loop_carry_dynamic_outputs(body, workflow, out);
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for branch in cases.values() {
                collect_loop_carry_dynamic_outputs(branch, workflow, out);
            }
            if let Some(default) = default {
                collect_loop_carry_dynamic_outputs(default, workflow, out);
            }
        }
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Emit { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

fn collect_component_dynamic_output_axes(
    node: &WorkflowNode,
    target_component: &str,
    carry_output_axes: &HashMap<String, Vec<usize>>,
    out: &mut HashMap<String, Vec<usize>>,
) {
    if carry_output_axes.is_empty() {
        return;
    }
    match node {
        WorkflowNode::Sequence { nodes } => {
            for child in nodes {
                collect_component_dynamic_output_axes(
                    child,
                    target_component,
                    carry_output_axes,
                    out,
                );
            }
        }
        WorkflowNode::Invoke {
            component, outputs, ..
        } if component == target_component => {
            for (port, binding) in outputs {
                if let Some(axes) = carry_output_axes.get(binding) {
                    let entry = out.entry(port.clone()).or_default();
                    for &axis in axes {
                        if !entry.contains(&axis) {
                            entry.push(axis);
                        }
                    }
                }
            }
        }
        WorkflowNode::Loop { setup, body, .. } => {
            collect_component_dynamic_output_axes(setup, target_component, carry_output_axes, out);
            collect_component_dynamic_output_axes(body, target_component, carry_output_axes, out);
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for branch in cases.values() {
                collect_component_dynamic_output_axes(
                    branch,
                    target_component,
                    carry_output_axes,
                    out,
                );
            }
            if let Some(default) = default {
                collect_component_dynamic_output_axes(
                    default,
                    target_component,
                    carry_output_axes,
                    out,
                );
            }
        }
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Emit { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::PipelineTensors;
    use onnx_genai_metadata::lowering::compile_workflow;
    use onnx_genai_metadata::parse_metadata;
    use onnx_genai_model_io::Value;

    #[test]
    fn fast_index_precomputes_loop_carry_and_compact_state_group_metadata() {
        let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    manifest: {}
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      request.max_iterations:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: max_iterations }
        source: { kind: request }
        required: false
        default: 16
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
      package.state_seed:
        contract: { dtype: float16, shape: [batch, heads, sequence, head_dim], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0.0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      decoder:
        implementation: { kind: onnx, artifact: decoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids, logits: logits }
      token_policy:
        implementation: { kind: binding }
        contract: { id: onnx-genai.token-policy, version: "1.0" }
        ports:
          inputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            token: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
            active: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            done: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            accepted_len: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
    state:
      active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        scope: invocation
        initializer: package.active
        recurrence: { kind: invariant }
      done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        scope: invocation
        initializer: package.done
        recurrence: { kind: invariant }
      accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        scope: invocation
        initializer: package.accepted_len
        recurrence: { kind: invariant }
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          full_kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            aliasing: permitted
            port_templates:
              decoder:
                - input: "past_key_values.{layer}.key"
                  output: "present.{layer}.key"
                  role: key
                  contract: { dtype: float16, shape: [batch, heads, sequence, head_dim], batch_layout: { kind: request_aligned, axis: 0 } }
                  initializer: package.state_seed
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 0, count: 2 }
    steps:
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        carried:
          - { cell: active, next: body.active }
          - { cell: done, next: body.done }
          - { cell: accepted_len, next: body.accepted_len }
        carried_groups: [full_kv]
        steps:
          - kind: invoke
            component: decoder
            inputs: { input_ids: request.input_ids }
            outputs: { logits: step.logits }
            state_groups: [full_kv]
          - kind: invoke
            component: token_policy
            inputs: { logits: step.logits }
            outputs: { token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
"#;
        let doc = parse_metadata(yaml, Some("yaml")).expect("compact workflow parses and expands");
        let workflow = &doc.pipeline.as_ref().expect("pipeline present").workflow;
        let compiled = compile_workflow(workflow.view()).expect("workflow compiles");
        let index = WorkflowFastIndex::build(workflow, &compiled);

        assert!(!index.has_indexed_scatter());
        assert!(!index.component_has_indexed_scatter("decoder"));

        let decoder_meta = index
            .component("decoder")
            .expect("decoder component indexed");
        assert_eq!(decoder_meta.stage_key, "component:decoder");
        assert_eq!(
            decoder_meta
                .shared_aliased_ports
                .get("present.0.key")
                .map(String::as_str),
            Some("past_key_values.0.key")
        );
        assert_eq!(
            decoder_meta
                .shared_aliased_ports
                .get("present.1.key")
                .map(String::as_str),
            Some("past_key_values.1.key")
        );
        assert!(
            decoder_meta
                .shared_aliased_inputs
                .contains("past_key_values.0.key")
        );
        assert!(
            decoder_meta
                .shared_aliased_inputs
                .contains("past_key_values.1.key")
        );

        // Locate the compiled Loop body and verify cached analysis matches direct analysis.
        let WorkflowNode::Sequence { nodes } = compiled.graph() else {
            panic!("expected root sequence");
        };
        let WorkflowNode::Loop { body, carried, .. } = &nodes[0] else {
            panic!("expected compiled loop");
        };
        assert_eq!(carried.len(), 5, "3 explicit + 2 carried_groups cells");
        let cached = index
            .loop_analysis(body)
            .expect("loop body must be pre-indexed by heap address");
        assert!(cached.emits_generation_tokens);
        assert_eq!(cached.carries.len(), 5);
        let service_carries: Vec<_> = cached
            .carries
            .iter()
            .filter(|c| c.has_service_group)
            .collect();
        assert_eq!(service_carries.len(), 2);
        for carry_flags in service_carries {
            assert!(carry_flags.can_move_output_when_all_active);
            assert!(!carry_flags.input_shared_in_body);
        }
    }

    #[test]
    fn upsert_tensor_value_reuses_existing_key_slot_in_place() -> anyhow::Result<()> {
        let mut values = PipelineTensors::new();
        let initial = Value::from_slice_i64(&[1], &[1])?;
        upsert_tensor_value(&mut values, "step_token", initial);
        let original_key_ptr = values.keys().next().expect("key inserted").as_ptr();

        let replacement = Value::from_slice_i64(&[2], &[1])?;
        upsert_tensor_value(&mut values, "step_token", replacement);
        let updated_key_ptr = values.keys().next().expect("key still present").as_ptr();

        assert_eq!(original_key_ptr, updated_key_ptr);
        assert_eq!(values["step_token"].to_vec_i64()?, vec![2]);
        Ok(())
    }
}
