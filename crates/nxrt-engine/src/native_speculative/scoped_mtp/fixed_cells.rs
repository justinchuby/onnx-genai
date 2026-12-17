//! Immutable, explicitly bound fixed cells; growing KV stays with CacheOwner.
use crate::pipeline::WorkflowStateValue;
use crate::{ProcessorAllocationRole, ProcessorAllocationScope};
use anyhow::Context;
use nxrt_metadata::{ShapeRecurrence, TensorDimension};
use nxrt_model_io::DataType;
use nxrt_model_io::Value;
use nxrt_ort::MtpDecodeSession;
use std::rc::Rc;

#[derive(Clone, Copy)]
pub(super) enum CellRole {
    Auxiliary,
    Conditioning(nxrt_metadata::MtpConditioningInitialization),
}
#[derive(Clone, Copy)]
pub(super) enum ConditioningPhase {
    Absent,
    Cold,
    Aligned,
}
#[derive(Clone, Copy)]
enum StateEvent {
    ColdInitialization,
    Forward,
}
pub(super) struct CellSpec {
    pub(super) role: CellRole,
    pub(super) name: String,
    pub(super) input: String,
    pub(super) output: String,
    pub(super) shape: Vec<i64>,
    pub(super) dtype: DataType,
}
struct IndexedSpec {
    name: String,
    buffer: usize,
    axis: usize,
    indices: usize,
    lengths: usize,
    capacity: i64,
}
pub(super) struct Schema {
    pub(super) specs: Vec<CellSpec>,
    indexed: Vec<IndexedSpec>,
    capacity_inputs: Vec<(String, WorkflowStateValue)>,
}
pub(super) struct State {
    pub(super) phase: ConditioningPhase,
    pub(super) schema: Rc<Schema>,
    pub(super) values: Vec<WorkflowStateValue>,
}
#[derive(Clone)]
pub(super) struct FixedCellState(pub(super) Rc<State>);
impl FixedCellState {
    pub(super) fn retained_bytes(&self) -> anyhow::Result<u64> {
        self.0
            .values
            .iter()
            .chain(self.0.schema.capacity_inputs.iter().map(|(_, value)| value))
            .try_fold(0_u64, |bytes, value| {
                bytes
                    .checked_add(value.retained_bytes()?)
                    .context("MTP fixed-cell retained payload overflows")
            })
    }
}
pub(super) struct FixedCells {
    pub(super) schema: Rc<Schema>,
    current: FixedCellState,
    initial: FixedCellState,
    pub(super) scope: ProcessorAllocationScope,
}
pub(super) struct PendingCells {
    event: StateEvent,
    pub(super) schema: Rc<Schema>,
    pub(super) values: Vec<Option<WorkflowStateValue>>,
    pub(super) scope: ProcessorAllocationScope,
}
pub(super) fn own_state(
    phase: ConditioningPhase,
    schema: Rc<Schema>,
    values: Vec<WorkflowStateValue>,
) -> anyhow::Result<FixedCellState> {
    validate_indexed_values(&schema, &values, false)?;
    Ok(FixedCellState(Rc::new(State {
        phase,
        schema,
        values,
    })))
}

fn integer_control(value: &Value, name: &str, row: bool) -> anyhow::Result<i64> {
    anyhow::ensure!(
        (!row && (value.shape().is_empty() || value.shape() == [1]))
            || (row && value.shape() == [1]),
        "MTP indexed control '{name}' must be {} integer value, got shape {:?}",
        if row { "one per-row" } else { "one scalar" },
        value.shape()
    );
    let bytes = value
        .as_raw_bytes()
        .with_context(|| format!("read actual Host MTP indexed control '{name}'"))?;
    Ok(match value.dtype() {
        DataType::Int64 => i64::from_ne_bytes(bytes.try_into().with_context(|| {
            format!(
                "MTP indexed control '{name}' int64 payload length differs from its scalar shape"
            )
        })?),
        DataType::Int32 => i64::from(i32::from_ne_bytes(bytes.try_into().with_context(|| {
            format!(
                "MTP indexed control '{name}' int32 payload length differs from its scalar shape"
            )
        })?)),
        dtype => anyhow::bail!(
            "MTP indexed control '{name}' requires int32/int64, got {dtype:?}; preserve the declared integer source"
        ),
    })
}
fn validate_indexed_values(
    schema: &Schema,
    values: &[WorkflowStateValue],
    forward: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        values.len() == schema.specs.len(),
        "MTP indexed state lost its complete buffer/control inventory"
    );
    for group in &schema.indexed {
        let buffer = &values[group.buffer];
        let indices = integer_control(
            &values[group.indices],
            &schema.specs[group.indices].name,
            true,
        )?;
        let lengths = integer_control(
            &values[group.lengths],
            &schema.specs[group.lengths].name,
            true,
        )?;
        anyhow::ensure!(
            buffer.shape().get(group.axis) == Some(&group.capacity)
                && (0..=group.capacity).contains(&lengths)
                && (0..=group.capacity).contains(&indices)
                && (!forward || indices < group.capacity),
            "MTP indexed group '{}' has destination {indices}, logical length {lengths}, capacity {}; {}. Reset/restore a complete legal buffer and cursor participant before retrying",
            group.name,
            group.capacity,
            if forward {
                "the actual next destination must lie inside its fixed buffer before a head forward"
            } else {
                "checkpoint/import controls must lie within their loaded fixed extent"
            }
        );
    }
    Ok(())
}

impl FixedCells {
    pub(super) fn is_initial(&self) -> bool {
        Rc::ptr_eq(&self.current.0, &self.initial.0)
    }
    pub(super) fn initial(&self) -> FixedCellState {
        self.initial.clone()
    }
    pub(super) fn new(
        session: &MtpDecodeSession<'_>,
        config: &crate::config::ResolvedMtpConfig,
        scope: ProcessorAllocationScope,
    ) -> anyhow::Result<Option<Self>> {
        if config.recurrent_cells.is_empty() {
            return Ok(None);
        }
        let mut specs = Vec::new();
        specs.try_reserve_exact(config.recurrent_cells.len())?;
        let mut seeds = Vec::new();
        seeds.try_reserve_exact(config.recurrent_cells.len())?;
        // Seeds are temporary Values below, separately admitted before materialization.
        for cell in &config.recurrent_cells {
            match (&cell.storage.update, cell.storage.sequence_axis) {
                (None | Some(nxrt_metadata::StateUpdate::Append), Some(axis)) => {
                    anyhow::ensure!(
                        session.owns_cache_binding(&cell.binding.input, &cell.binding.output, axis),
                        "MTP state '{}' declared append storage does not match its exact loaded cache binding/axis; restore the complete declared participant",
                        cell.binding.state
                    );
                    continue;
                }
                (Some(nxrt_metadata::StateUpdate::Replace), None) => {
                    anyhow::ensure!(
                        matches!(cell.state.recurrence, ShapeRecurrence::Invariant),
                        "MTP state '{}' replacement changes its SSA geometry; provide its complete dynamic-cell participant before enabling this profile",
                        cell.binding.state
                    );
                }
                (Some(nxrt_metadata::StateUpdate::IndexedScatter { .. }), Some(axis)) => {
                    anyhow::ensure!(
                        cell.storage.indexed.is_some()
                            && matches!(cell.state.recurrence, ShapeRecurrence::Invariant)
                            && session.batch_size() == 1
                            && axis > 0,
                        "MTP indexed state '{}' requires its resolved fixed single-row Host participant; dynamic or multirow indexed storage is not supported",
                        cell.binding.state
                    );
                }
                _ => anyhow::bail!(
                    "MTP state '{}' declared storage update/axis has no complete Native owner yet; implement its exact dynamic participant before enabling this profile",
                    cell.binding.state
                ),
            }
            let role = if cell.binding.input == config.mtp_hidden_input {
                let policy = match &config.proposal_state {
                    nxrt_metadata::MtpProposalState::AcceptedPrefix {
                        conditioning: Some(policy),
                        ..
                    } if policy.state == cell.binding.state => policy,
                    _ => anyhow::bail!(
                        "MTP conditioning state '{}' has no explicit cold/reset target-seed policy; reject ambiguous double ownership",
                        cell.binding.state
                    ),
                };
                anyhow::ensure!(
                    cell.binding.output
                        == *config
                            .mtp_state_output
                            .as_ref()
                            .unwrap_or(&config.mtp_hidden_output),
                    "MTP conditioning state must own the declared carry output"
                );
                CellRole::Conditioning(policy.initialization)
            } else {
                CellRole::Auxiliary
            };
            let port = session
                .input_metadata()
                .iter()
                .find(|p| p.name == cell.binding.input)
                .with_context(|| {
                    format!(
                        "MTP fixed state '{}' input '{}' is absent from its loaded graph",
                        cell.binding.state, cell.binding.input
                    )
                })?;
            let output = session
                .output_metadata()
                .iter()
                .find(|p| p.name == cell.binding.output)
                .with_context(|| {
                    format!(
                        "MTP fixed state '{}' output '{}' is absent from its loaded graph",
                        cell.binding.state, cell.binding.output
                    )
                })?;
            anyhow::ensure!(
                port.dtype == output.dtype
                    && port.shape.len() == cell.state.contract.shape.len()
                    && output.shape.len() == port.shape.len(),
                "MTP fixed state '{}' input/output dtype or rank differs from its declared contract",
                cell.binding.state
            );
            let conditioning = matches!(role, CellRole::Conditioning(_));
            let mut shape = if conditioning {
                session.conditioning_shape(1)?
            } else {
                let mut shape = Vec::new();
                shape.try_reserve_exact(port.shape.len())?;
                shape
            };
            anyhow::ensure!(
                !conditioning || shape.len() == port.shape.len(),
                "MTP conditioning schema rank differs from its explicit runtime layout"
            );
            for (axis, dimension) in cell.state.contract.shape.iter().enumerate() {
                let extent = match dimension {
                    TensorDimension::Fixed(n) => *n,
                    TensorDimension::Symbol(_) | TensorDimension::Any if conditioning => {
                        shape[axis]
                    }
                    TensorDimension::Symbol(_) | TensorDimension::Any
                        if cell.state.contract.batch_layout.request_axis() == Some(axis) =>
                    {
                        session
                            .batch_size()
                            .checked_mul(i64::try_from(
                                cell.state.contract.batch_layout.request_expansion_factor(),
                            )?)
                            .context("MTP fixed-cell declared request expansion overflows")?
                    }
                    TensorDimension::Symbol(_) | TensorDimension::Any => port.shape[axis],
                };
                anyhow::ensure!(
                    extent >= 0
                        && (!conditioning || extent == shape[axis])
                        && (port.shape[axis] < 0 || port.shape[axis] == extent)
                        && (output.shape[axis] < 0 || output.shape[axis] == extent),
                    "MTP fixed state '{}' axis {axis} has no consistent concrete initializer extent; bind it explicitly instead of guessing singleton dimensions",
                    cell.binding.state
                );
                if conditioning {
                    shape[axis] = extent;
                } else {
                    shape.push(extent);
                }
            }
            anyhow::ensure!(
                matches!(
                    cell.initializer.source,
                    nxrt_metadata::WorkflowInputSource::Literal
                ),
                "MTP fixed state '{}' initializer '{}' is not a literal source; resolve its actual session input participant before enabling this profile instead of silently substituting a default",
                cell.binding.state,
                cell.state.initializer
            );
            let literal = cell.initializer.default.as_ref().with_context(|| format!("MTP fixed state '{}' initializer '{}' has no literal seed; provide its declared runtime initializer participant", cell.binding.state, cell.state.initializer))?;
            let elements = shape.iter().try_fold(1usize, |n, &d| {
                n.checked_mul(usize::try_from(d)?)
                    .context("MTP fixed-cell initializer element count overflows")
            })?;
            let payload = elements
                .checked_mul(port.dtype.byte_size())
                .context("MTP fixed-cell initializer bytes overflow")?;
            let temporary = payload
                .checked_mul(2)
                .context("MTP fixed-cell initializer workspace overflows")?;
            let scratch = scope
                .reserve_external(u64::try_from(temporary)?, ProcessorAllocationRole::Scratch)?;
            let value = crate::pipeline::workflow_literal_value_with_shape(
                literal,
                &cell.initializer.contract,
                &shape,
            )?;
            anyhow::ensure!(
                value.dtype() == port.dtype,
                "MTP fixed state '{}' literal dtype differs from its loaded graph port",
                cell.binding.state
            );
            let seed = WorkflowStateValue::capture(&value, &scope)?;
            drop(value);
            drop(scratch);
            specs.push(CellSpec {
                role,
                name: cell.binding.state.clone(),
                input: cell.binding.input.clone(),
                output: cell.binding.output.clone(),
                shape,
                dtype: port.dtype,
            });
            seeds.push(seed);
        }
        if specs.is_empty() {
            return Ok(None);
        }
        let mut indexed = Vec::new();
        let mut capacity_inputs: Vec<(String, WorkflowStateValue)> = Vec::new();
        for cell in &config.recurrent_cells {
            let Some(binding) = &cell.storage.indexed else {
                continue;
            };
            let Some(nxrt_metadata::StateUpdate::IndexedScatter { write_indices, .. }) =
                &cell.storage.update
            else {
                anyhow::bail!(
                    "MTP indexed group '{}' lost its declared update",
                    binding.group
                );
            };
            let slot = |name: &str| {
                specs
                    .iter()
                    .position(|spec| spec.name == name)
                    .with_context(|| {
                        format!(
                            "MTP indexed group '{}' control/buffer '{name}' has no retained cell",
                            binding.group
                        )
                    })
            };
            let buffer = slot(&cell.binding.state)?;
            let indices = slot(write_indices)?;
            let lengths = slot(&binding.logical_lengths)?;
            let capacity_shape = binding.capacity.contract.shape.iter().map(|dim| match dim {
                TensorDimension::Fixed(value) => Ok(*value),
                _ => anyhow::bail!("MTP indexed group '{}' capacity '{}' needs one fixed scalar literal, not dynamic geometry", binding.group, binding.capacity_name),
            }).collect::<anyhow::Result<Vec<_>>>()?;
            let literal = binding.capacity.default.as_ref().with_context(|| {
                format!(
                    "MTP indexed group '{}' capacity '{}' has no literal payload",
                    binding.group, binding.capacity_name
                )
            })?;
            let capacity_value = crate::pipeline::workflow_literal_value_with_shape(
                literal,
                &binding.capacity.contract,
                &capacity_shape,
            )?;
            let capacity = integer_control(&capacity_value, &binding.capacity_name, false)?;
            let axis = cell
                .storage
                .sequence_axis
                .context("resolved indexed buffer lost sequence_axis")?;
            anyhow::ensure!(
                capacity > 0
                    && specs[buffer].shape.first() == Some(&1)
                    && specs[buffer].shape.get(axis) == Some(&capacity),
                "MTP indexed group '{}' capacity {capacity} differs from fixed single-row buffer '{}' axis {axis}; declare its actual extent",
                binding.group,
                cell.binding.state
            );
            for port in &binding.capacity_ports {
                anyhow::ensure!(
                    !specs.iter().any(|spec| &spec.input == port)
                        && !session.supplies_invocation_input(port),
                    "MTP indexed group '{}' capacity port '{port}' shadows an existing input owner",
                    binding.group
                );
                let loaded = session.input_metadata().iter().find(|input| &input.name == port)
                    .with_context(|| format!("MTP indexed group '{}' capacity Invoke port '{port}' is absent from its loaded head", binding.group))?;
                anyhow::ensure!(
                    loaded.dtype == capacity_value.dtype()
                        && loaded.shape.len() == capacity_value.shape().len()
                        && loaded
                            .shape
                            .iter()
                            .zip(capacity_value.shape())
                            .all(|(&declared, &actual)| declared < 0 || declared == actual),
                    "MTP indexed group '{}' capacity port '{port}' shape/dtype differs from its actual source",
                    binding.group
                );
                if let Some((_, old)) = capacity_inputs.iter().find(|(name, _)| name == port) {
                    anyhow::ensure!(
                        old.dtype() == capacity_value.dtype()
                            && old.shape() == capacity_value.shape()
                            && old.as_raw_bytes()? == capacity_value.as_raw_bytes()?,
                        "MTP indexed capacity port '{port}' has conflicting immutable sources; declare one actual owner"
                    );
                } else {
                    capacity_inputs.push((
                        port.clone(),
                        WorkflowStateValue::capture(&capacity_value, &scope)?,
                    ));
                }
            }
            indexed.push(IndexedSpec {
                name: binding.group.clone(),
                buffer,
                axis,
                indices,
                lengths,
                capacity,
            });
        }
        let schema = Rc::new(Schema {
            specs,
            indexed,
            capacity_inputs,
        });
        let mut pending = Self::prepare(&schema, &scope, StateEvent::ColdInitialization)?;
        for (slot, seed) in pending.values.iter_mut().zip(seeds) {
            *slot = Some(seed);
        }
        let current = pending.finish()?;
        Ok(Some(Self {
            schema,
            initial: current.clone(),
            current,
            scope,
        }))
    }
    fn prepare(
        schema: &Rc<Schema>,
        scope: &ProcessorAllocationScope,
        event: StateEvent,
    ) -> anyhow::Result<PendingCells> {
        let mut values = Vec::new();
        values.try_reserve_exact(schema.specs.len())?;
        values.resize_with(schema.specs.len(), || None);
        Ok(PendingCells {
            event,
            schema: schema.clone(),
            values,
            scope: scope.clone(),
        })
    }
    pub(super) fn prepare_next(&self) -> anyhow::Result<PendingCells> {
        Self::prepare(&self.schema, &self.scope, StateEvent::Forward)
    }
    pub(super) fn same_scope(&self, scope: &ProcessorAllocationScope) -> bool {
        self.scope.same_scope(scope)
    }
    pub(super) fn inputs(&self) -> anyhow::Result<Vec<(&str, &Value)>> {
        validate_indexed_values(&self.schema, &self.current.0.values, true)?;
        let count = self
            .schema
            .specs
            .iter()
            .filter(|s| matches!(s.role, CellRole::Auxiliary))
            .count()
            + self.schema.capacity_inputs.len();
        let mut inputs = Vec::new();
        inputs.try_reserve_exact(count)?;
        for (spec, value) in self.schema.specs.iter().zip(&self.current.0.values) {
            if matches!(spec.role, CellRole::Auxiliary) {
                inputs.push((spec.input.as_str(), &**value));
            }
        }
        inputs.extend(
            self.schema
                .capacity_inputs
                .iter()
                .map(|(name, value)| (name.as_str(), &**value)),
        );
        Ok(inputs)
    }
    pub(super) fn aligned_conditioning(&self) -> Option<&Value> {
        if !matches!(self.current.0.phase, ConditioningPhase::Aligned) {
            return None;
        }
        self.schema
            .specs
            .iter()
            .zip(&self.current.0.values)
            .find_map(|(spec, value)| {
                matches!(
                    spec.role,
                    CellRole::Conditioning(
                        nxrt_metadata::MtpConditioningInitialization::TargetHiddenOnColdOrReset
                    )
                )
                .then_some(&**value)
            })
    }
    pub(super) fn reset(&mut self) -> anyhow::Result<()> {
        self.restore(self.initial.clone())
    }
    pub(super) fn capture(&self) -> FixedCellState {
        self.current.clone()
    }
    pub(super) fn validate(&self, state: &FixedCellState) -> anyhow::Result<()> {
        anyhow::ensure!(
            Rc::ptr_eq(&self.schema, &state.0.schema),
            "MTP fixed-cell boundary belongs to another loaded owner; restore its original participant"
        );
        validate_indexed_values(&self.schema, &state.0.values, false)?;
        Ok(())
    }
    pub(super) fn validate_cold(&self, state: &FixedCellState) -> anyhow::Result<()> {
        self.validate(state)?;
        for group in &self.schema.indexed {
            for slot in [group.buffer, group.indices, group.lengths] {
                anyhow::ensure!(
                    state.0.values[slot].as_raw_bytes()?
                        == self.initial.0.values[slot].as_raw_bytes()?,
                    "MTP indexed group '{}' cold import changes initial state '{}'; restore the complete actual advanced participant/history instead of a forged cold cursor",
                    group.name,
                    self.schema.specs[slot].name
                );
            }
        }
        Ok(())
    }
    pub(super) fn restore(&mut self, state: FixedCellState) -> anyhow::Result<()> {
        self.validate(&state)?;
        self.current = state;
        Ok(())
    }
    pub(super) fn install(&mut self, state: FixedCellState) -> anyhow::Result<()> {
        self.restore(state)
    }
}
impl PendingCells {
    pub(super) fn capture_output(
        &mut self,
        name: &str,
        value: nxrt_ort::MtpTensorView<'_>,
    ) -> anyhow::Result<()> {
        let Some(index) = self.schema.specs.iter().position(|s| s.output == name) else {
            return Ok(());
        };
        let spec = &self.schema.specs[index];
        anyhow::ensure!(
            self.values[index].is_none(),
            "MTP fixed state '{}' output was produced twice; reject the ambiguous graph inventory",
            spec.name
        );
        anyhow::ensure!(
            value.dtype() == spec.dtype && value.shape() == spec.shape,
            "MTP fixed state '{}' output shape/dtype violated its invariant contract",
            spec.name
        );
        self.values[index] = Some(WorkflowStateValue::read_host(
            &mut value.as_raw_bytes()?,
            value.shape(),
            value.dtype(),
            &self.scope,
        )?);
        Ok(())
    }
    pub(super) fn finish(self) -> anyhow::Result<FixedCellState> {
        let event = self.event;
        let schema = self.schema;
        let mut pending = self.values;
        let mut values = Vec::new();
        values.try_reserve_exact(pending.len())?;
        for (index, value) in pending.drain(..).enumerate() {
            values.push(value.with_context(|| format!("MTP fixed state '{}' output was not produced; reject the incomplete participant", schema.specs[index].name))?);
        }
        drop(pending);
        let phase = if schema
            .specs
            .iter()
            .any(|s| matches!(s.role, CellRole::Conditioning(_)))
        {
            match event {
                StateEvent::ColdInitialization => ConditioningPhase::Cold,
                StateEvent::Forward => ConditioningPhase::Aligned,
            }
        } else {
            ConditioningPhase::Absent
        };
        own_state(phase, schema, values)
    }
}

#[cfg(test)]
impl FixedCellState {
    pub(super) fn raw_payloads(&self) -> anyhow::Result<Vec<Vec<u8>>> {
        self.0
            .values
            .iter()
            .map(|value| Ok(value.as_raw_bytes()?.to_vec()))
            .collect()
    }
}
