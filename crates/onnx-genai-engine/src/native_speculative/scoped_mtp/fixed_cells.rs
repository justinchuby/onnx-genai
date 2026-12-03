//! Immutable, explicitly bound fixed cells; growing KV stays with CacheOwner.
use super::funded_owner::FundedRc;
use crate::pipeline::WorkflowStateValue;
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::Context;
use onnx_genai_metadata::{ShapeRecurrence, TensorDimension};
use onnx_genai_ort::{DataType, MtpDecodeSession, Value};
use std::{mem::size_of, rc::Rc};

#[derive(Clone, Copy)]
pub(super) enum CellRole {
    Auxiliary,
    Conditioning(onnx_genai_metadata::MtpConditioningInitialization),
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
pub(super) struct Schema {
    pub(super) specs: Vec<CellSpec>,
    pub(super) _metadata: Rc<ProcessorExternalAdmission>,
}
pub(super) struct State {
    pub(super) phase: ConditioningPhase,
    pub(super) schema: FundedRc<Schema>,
    pub(super) values: Vec<WorkflowStateValue>,
    pub(super) _metadata: Rc<ProcessorExternalAdmission>,
}
#[derive(Clone)]
pub(super) struct FixedCellState(pub(super) FundedRc<State>);
impl FixedCellState {
    pub(super) fn retained_bytes(&self) -> anyhow::Result<u64> {
        self.0.values.iter().try_fold(
            self.0
                ._metadata
                .bytes()
                .checked_add(self.0.schema._metadata.bytes())
                .context("MTP cell schema charge overflows")?,
            |bytes, value| {
                bytes
                    .checked_add(value.retained_bytes()?)
                    .context("MTP fixed-cell retained charge overflows")
            },
        )
    }
}
pub(super) struct FixedCells {
    pub(super) schema: FundedRc<Schema>,
    current: FixedCellState,
    initial: FixedCellState,
    pub(super) scope: ProcessorAllocationScope,
}
pub(super) struct PendingCells {
    event: StateEvent,
    pub(super) schema: FundedRc<Schema>,
    pub(super) values: Vec<Option<WorkflowStateValue>>,
    pub(super) scope: ProcessorAllocationScope,
    metadata: ProcessorExternalAdmission,
}
pub(super) fn state_bound(n: usize) -> anyhow::Result<u64> {
    let bytes = n
        .checked_mul(size_of::<WorkflowStateValue>() + size_of::<Option<WorkflowStateValue>>())
        .and_then(|v| {
            v.checked_add(size_of::<State>() + size_of::<PendingCells>() + 2 * size_of::<usize>())
        })
        .context(
            "MTP fixed-cell state descriptor bound overflows; reduce declared cell inventory",
        )?;
    Ok(u64::try_from(bytes)?)
}
pub(super) fn retained_state_bytes(capacity: usize) -> anyhow::Result<u64> {
    let header = (2 * size_of::<usize>())
        .checked_next_multiple_of(std::mem::align_of::<State>())
        .context("MTP fixed-cell owner alignment overflows")?;
    let bytes = capacity.checked_mul(size_of::<WorkflowStateValue>())
        .and_then(|bytes| bytes.checked_add(size_of::<State>()))
        .and_then(|bytes| bytes.checked_add(header))
        .context("MTP fixed-cell retained descriptor bound overflows; reduce the canonical state inventory")?;
    Ok(u64::try_from(bytes)?)
}
// Credit is the first argument: values/schema drop before their descriptor
// admission on every capacity-audit error, as well as in the final State owner.
pub(super) fn own_state(
    mut metadata: ProcessorExternalAdmission,
    phase: ConditioningPhase,
    schema: FundedRc<Schema>,
    values: Vec<WorkflowStateValue>,
) -> anyhow::Result<FixedCellState> {
    let actual = retained_state_bytes(values.capacity())?;
    anyhow::ensure!(
        actual <= metadata.bytes(),
        "MTP fixed-cell retained capacity {actual} exceeds its prepared {} bytes; correct the descriptor inventory before publishing the state",
        metadata.bytes()
    );
    metadata.shrink_to(actual);
    Ok(FixedCellState({
        let owner_credit = Rc::new(metadata);
        FundedRc::new(
            owner_credit.clone(),
            State {
                phase,
                schema,
                values,
                _metadata: owner_credit,
            },
        )?
    }))
}

impl FixedCells {
    pub(super) fn is_initial(&self) -> bool {
        FundedRc::ptr_eq(&self.current.0, &self.initial.0)
    }
    pub(super) fn initial(&self) -> FixedCellState {
        self.initial.clone()
    }
    pub(super) fn new(
        session: &MtpDecodeSession<'_>,
        config: &crate::config::ResolvedMtpConfig,
        scope: ProcessorAllocationScope,
    ) -> anyhow::Result<Option<Self>> {
        let mut bytes = size_of::<Schema>() + 2 * size_of::<usize>();
        for cell in &config.recurrent_cells {
            bytes = bytes
                .checked_add(size_of::<CellSpec>())
                .and_then(|n| n.checked_add(cell.binding.state.len()))
                .and_then(|n| n.checked_add(cell.binding.input.len()))
                .and_then(|n| n.checked_add(cell.binding.output.len()))
                .and_then(|n| {
                    n.checked_add(
                        cell.state
                            .contract
                            .shape
                            .len()
                            .checked_mul(size_of::<i64>())?,
                    )
                })
                .context("MTP fixed-cell schema descriptors overflow; reduce cell inventory")?;
        }
        if config.recurrent_cells.is_empty() {
            return Ok(None);
        }
        let mut metadata = scope
            .reserve_external(
                u64::try_from(bytes)?,
                ProcessorAllocationRole::SemanticState,
            )
            .context(
                "admit MTP fixed-cell original schema before copying its port/shape descriptors",
            )?;
        let mut specs = Vec::new();
        specs.try_reserve_exact(config.recurrent_cells.len())?;
        let _seed_descriptors = scope.reserve_external(
            state_bound(config.recurrent_cells.len())?,
            ProcessorAllocationRole::Scratch,
        )?;
        let mut seeds = Vec::new();
        seeds.try_reserve_exact(config.recurrent_cells.len())?;
        anyhow::ensure!(
            seeds.capacity() <= config.recurrent_cells.len(),
            "MTP seed cell capacity exceeds its admission"
        );
        // Seeds are temporary Values below, separately admitted before materialization.
        for cell in &config.recurrent_cells {
            match (&cell.storage.update, cell.storage.sequence_axis) {
                (None | Some(onnx_genai_metadata::StateUpdate::Append), Some(axis)) => {
                    anyhow::ensure!(
                        session.owns_cache_binding(&cell.binding.input, &cell.binding.output, axis),
                        "MTP state '{}' declared append storage does not match its exact loaded cache binding/axis; restore the complete declared participant",
                        cell.binding.state
                    );
                    continue;
                }
                (Some(onnx_genai_metadata::StateUpdate::Replace), None) => {
                    anyhow::ensure!(
                        matches!(cell.state.recurrence, ShapeRecurrence::Invariant),
                        "MTP state '{}' replacement changes its SSA geometry; provide its complete dynamic-cell participant before enabling this profile",
                        cell.binding.state
                    );
                }
                _ => anyhow::bail!(
                    "MTP state '{}' declared storage update/axis has no complete Native owner yet; implement its exact indexed/dynamic participant before enabling this profile",
                    cell.binding.state
                ),
            }
            let role = if cell.binding.input == config.mtp_hidden_input {
                let policy = match &config.proposal_state {
                    onnx_genai_metadata::MtpProposalState::AcceptedPrefix {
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
                    onnx_genai_metadata::WorkflowInputSource::Literal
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
                .checked_mul(port.dtype.size_of())
                .context("MTP fixed-cell initializer bytes overflow")?;
            let temporary = payload
                .checked_mul(2)
                .and_then(|n| n.checked_add(shape.len().checked_mul(2 * size_of::<i64>())?))
                .and_then(|n| n.checked_add(2 * size_of::<Value>() + 16))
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
        let actual = size_of::<Schema>()
            + 2 * size_of::<usize>()
            + specs.capacity() * size_of::<CellSpec>()
            + specs
                .iter()
                .map(|s| {
                    s.name.capacity()
                        + s.input.capacity()
                        + s.output.capacity()
                        + s.shape.capacity() * size_of::<i64>()
                })
                .sum::<usize>();
        anyhow::ensure!(
            u64::try_from(actual)? <= metadata.bytes(),
            "MTP fixed-cell schema actual capacity exceeds its admission; retry exact-capacity storage"
        );
        metadata.shrink_to(u64::try_from(actual)?);
        let schema = {
            let owner_credit = Rc::new(metadata);
            FundedRc::new(
                owner_credit.clone(),
                Schema {
                    specs,
                    _metadata: owner_credit,
                },
            )?
        };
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
        schema: &FundedRc<Schema>,
        scope: &ProcessorAllocationScope,
        event: StateEvent,
    ) -> anyhow::Result<PendingCells> {
        let metadata = scope.reserve_external(
            state_bound(schema.specs.len())?,
            ProcessorAllocationRole::SemanticState,
        )?;
        let mut values = Vec::new();
        values.try_reserve_exact(schema.specs.len())?;
        values.resize_with(schema.specs.len(), || None);
        anyhow::ensure!(
            values.capacity() <= schema.specs.len(),
            "MTP pending cell capacity exceeds its prepared admission"
        );
        Ok(PendingCells {
            event,
            schema: schema.clone(),
            values,
            scope: scope.clone(),
            metadata,
        })
    }
    pub(super) fn prepare_next(&self) -> anyhow::Result<PendingCells> {
        Self::prepare(&self.schema, &self.scope, StateEvent::Forward)
    }
    pub(super) fn binding_bytes(&self) -> anyhow::Result<u64> {
        Ok(u64::try_from(
            self.schema
                .specs
                .len()
                .checked_mul(size_of::<(&str, &Value)>())
                .context("MTP fixed-cell binding workspace overflows")?,
        )?)
    }
    pub(super) fn same_scope(&self, scope: &ProcessorAllocationScope) -> bool {
        self.scope.same_scope(scope)
    }
    pub(super) fn inputs(&self) -> anyhow::Result<Vec<(&str, &Value)>> {
        let count = self
            .schema
            .specs
            .iter()
            .filter(|s| matches!(s.role, CellRole::Auxiliary))
            .count();
        let mut inputs = Vec::new();
        inputs.try_reserve_exact(count)?;
        for (spec, value) in self.schema.specs.iter().zip(&self.current.0.values) {
            if matches!(spec.role, CellRole::Auxiliary) {
                inputs.push((spec.input.as_str(), &**value));
            }
        }
        Ok(inputs)
    }
    pub(super) fn aligned_conditioning(&self) -> Option<&Value> {
        if !matches!(self.current.0.phase, ConditioningPhase::Aligned) {
            return None;
        }
        self.schema.specs.iter().zip(&self.current.0.values).find_map(|(spec, value)|
            matches!(spec.role, CellRole::Conditioning(onnx_genai_metadata::MtpConditioningInitialization::TargetHiddenOnColdOrReset)).then_some(&**value))
    }
    pub(super) fn reset(&mut self) -> anyhow::Result<()> {
        self.restore(self.initial.clone())
    }
    pub(super) fn capture(&self) -> FixedCellState {
        self.current.clone()
    }
    pub(super) fn validate(&self, state: &FixedCellState) -> anyhow::Result<()> {
        anyhow::ensure!(
            FundedRc::ptr_eq(&self.schema, &state.0.schema),
            "MTP fixed-cell boundary belongs to another loaded owner; restore its original participant"
        );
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
        value: onnx_genai_ort::MtpTensorView<'_>,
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
        let metadata = self.metadata;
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
        own_state(metadata, phase, schema, values)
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
