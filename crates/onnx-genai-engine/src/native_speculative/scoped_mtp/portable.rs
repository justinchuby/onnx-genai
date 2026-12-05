//! Versioned, quiescent MTP participant inside NXRTNC01. All payloads rebuild
//! owned values under the receiving runner; executor pointers are never encoded.
use super::*;
use crate::native_decode::{NativePastPortableLayout, NativeStateFileLimits};
use crate::pipeline::{NativeGraphPortableLayout, WorkflowStateValue};
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use std::{
    io::{Read, Write},
    rc::Rc,
    sync::Arc,
};

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ScalarType {
    Float32,
    Float16,
    BFloat16,
    Float8E4M3,
    Float8E5M2,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Bool,
}
impl ScalarType {
    fn from_loaded(dtype: onnx_genai_model_io::DataType) -> anyhow::Result<Self> {
        Ok(match dtype {
            onnx_genai_model_io::DataType::Float32 => Self::Float32,
            onnx_genai_model_io::DataType::Float16 => Self::Float16,
            onnx_genai_model_io::DataType::BFloat16 => Self::BFloat16,
            onnx_genai_model_io::DataType::Float8E4M3FN => Self::Float8E4M3,
            onnx_genai_model_io::DataType::Float8E5M2 => Self::Float8E5M2,
            onnx_genai_model_io::DataType::Int8 => Self::Int8,
            onnx_genai_model_io::DataType::Int16 => Self::Int16,
            onnx_genai_model_io::DataType::Int32 => Self::Int32,
            onnx_genai_model_io::DataType::Int64 => Self::Int64,
            onnx_genai_model_io::DataType::Uint8 => Self::Uint8,
            onnx_genai_model_io::DataType::Uint16 => Self::Uint16,
            onnx_genai_model_io::DataType::Uint32 => Self::Uint32,
            onnx_genai_model_io::DataType::Uint64 => Self::Uint64,
            onnx_genai_model_io::DataType::Bool => Self::Bool,
            other => anyhow::bail!(
                "Native MTP portable scalar type does not support {other:?}; retain a supported fixed-width workflow tensor or convert it explicitly before capture"
            ),
        })
    }
    fn loaded(self) -> onnx_genai_model_io::DataType {
        match self {
            Self::Float32 => onnx_genai_model_io::DataType::Float32,
            Self::Float16 => onnx_genai_model_io::DataType::Float16,
            Self::BFloat16 => onnx_genai_model_io::DataType::BFloat16,
            Self::Float8E4M3 => onnx_genai_model_io::DataType::Float8E4M3FN,
            Self::Float8E5M2 => onnx_genai_model_io::DataType::Float8E5M2,
            Self::Int8 => onnx_genai_model_io::DataType::Int8,
            Self::Int16 => onnx_genai_model_io::DataType::Int16,
            Self::Int32 => onnx_genai_model_io::DataType::Int32,
            Self::Int64 => onnx_genai_model_io::DataType::Int64,
            Self::Uint8 => onnx_genai_model_io::DataType::Uint8,
            Self::Uint16 => onnx_genai_model_io::DataType::Uint16,
            Self::Uint32 => onnx_genai_model_io::DataType::Uint32,
            Self::Uint64 => onnx_genai_model_io::DataType::Uint64,
            Self::Bool => onnx_genai_model_io::DataType::Bool,
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorLayout {
    name: String,
    dtype: ScalarType,
    shape: Vec<i64>,
    bytes: u64,
}
impl TensorLayout {
    fn dtype(&self) -> onnx_genai_model_io::DataType {
        self.dtype.loaded()
    }
    fn validate(&self) -> anyhow::Result<()> {
        let count = self.shape.iter().enumerate().try_fold(1usize, |count, (axis, &dim)| {
            let extent = usize::try_from(dim).with_context(|| format!(
                "Native MTP portable tensor '{}' axis {axis} has invalid extent {dim}; restore nonnegative concrete dimensions", self.name
            ))?;
            count.checked_mul(extent).with_context(|| format!(
                "Native MTP portable tensor '{}' shape overflows at axis {axis}; restore a bounded tensor layout", self.name
            ))
        })?;
        anyhow::ensure!(
            u64::try_from(
                count
                    .checked_mul(self.dtype().byte_size())
                    .context("Native MTP portable tensor bytes overflow")?
            )? == self.bytes,
            "Native MTP tensor '{}' shape/dtype/byte count disagree; reject the complete frame",
            self.name
        );
        Ok(())
    }
}
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Absent,
    Cold,
    Aligned,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FixedLayout {
    phase: Phase,
    values: Vec<TensorLayout>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CarryLayout {
    state: usize,
    logits: usize,
    prediction: TokenId,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum AlignmentLayout {
    Cold,
    Aligned {
        input_origin: usize,
        history: usize,
        target: NativePastPortableLayout,
    },
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimeLayout {
    accepted_private: bool,
    kernel_lifetime: onnx_genai_metadata::MtpKernelStateLifetime,
    cache_len: usize,
    cache: Vec<TensorLayout>,
    fixed: Option<FixedLayout>,
    carry: Option<CarryLayout>,
    alignment: AlignmentLayout,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativeMtpPortableLayout {
    version: u32,
    binding: [u8; 32],
    graph: NativeGraphPortableLayout,
    runtime: Option<Box<RuntimeLayout>>,
    #[serde(skip)]
    descriptors: Option<MemoryLease>,
}
pub(crate) struct ValidatedNativeMtpPortableLayout<'a> {
    owner: NativeScopedMtpProposer,
    target: &'a NativeDecodeSession,
    layout: NativeMtpPortableLayout,
    limits: NativeStateFileLimits,
}
fn add(a: u64, b: u64) -> anyhow::Result<u64> {
    a.checked_add(b)
        .context("Native MTP complete portable payload overflows; shorten its retained prefix")
}
fn scalar_bytes(n: usize) -> anyhow::Result<u64> {
    u64::try_from(n)?
        .checked_mul(4)
        .context("Native MTP scalar payload overflows")
}
fn reserve(memory: &dyn MemoryGovernor, bytes: u64) -> anyhow::Result<MemoryLease> {
    memory.reserve(onnx_runtime_memory_api::Tier::Host,bytes,crate::engine::Holder::NativeSessionSnapshot.role(),crate::engine::Holder::NativeSessionSnapshot.id())
        .context("admit complete Native MTP portable descriptors before allocating; release Host headroom")
}
fn phase(value: fixed_cells::ConditioningPhase) -> Phase {
    match value {
        fixed_cells::ConditioningPhase::Absent => Phase::Absent,
        fixed_cells::ConditioningPhase::Cold => Phase::Cold,
        fixed_cells::ConditioningPhase::Aligned => Phase::Aligned,
    }
}
impl NativeMtpPortableLayout {
    // Export reserves this actual Box layout before allocation. Import's fixed
    // metadata allowance covers it before serde constructs any owned layout.
    pub(crate) const fn runtime_storage_bytes() -> usize {
        std::mem::size_of::<RuntimeLayout>()
    }

    pub(crate) fn payload_bytes(&self) -> anyhow::Result<u64> {
        let mut bytes = self.graph.payload_bytes()?;
        if let Some(runtime) = &self.runtime {
            for tensor in runtime
                .cache
                .iter()
                .chain(runtime.fixed.iter().flat_map(|fixed| fixed.values.iter()))
            {
                bytes = add(bytes, tensor.bytes)?;
            }
            if let Some(carry) = &runtime.carry {
                bytes = add(bytes, scalar_bytes(carry.state)?)?;
                bytes = add(bytes, scalar_bytes(carry.logits)?)?;
            }
            if let AlignmentLayout::Aligned {
                history, target, ..
            } = &runtime.alignment
            {
                bytes = add(bytes, scalar_bytes(*history)?)?;
                bytes = add(bytes, target.payload_bytes()?)?;
            }
        }
        Ok(bytes)
    }
    pub(crate) fn validate_history(&self, history: &[TokenId]) -> anyhow::Result<()> {
        if let Some(RuntimeLayout {
            alignment: AlignmentLayout::Aligned { history: count, .. },
            ..
        }) = self.runtime.as_deref()
        {
            anyhow::ensure!(
                *count <= history.len(),
                "Native MTP anchor cursor exceeds logical history; restore the complete original target/proposer frame"
            );
        }
        Ok(())
    }
}
impl state::NativeMtpState {
    pub(crate) fn portable_layout(
        &self,
        model: &crate::engine::MtpModel,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativeMtpPortableLayout> {
        limits.validate()?;
        model.validate_native_state(self)?;
        let head = model.native_graph()?;
        // Exact descriptor inventory before copying names/shapes. Raw payloads
        // remain in their original owners and are streamed separately.
        let mut bound = std::mem::size_of::<NativeMtpPortableLayout>()
            + NativeMtpPortableLayout::runtime_storage_bytes();
        if let Self::Complete(boundary) = self {
            anyhow::ensure!(
                boundary.state.attempt.is_none(),
                "Native MTP portable checkpoint requires a committed driver; abort or commit its pending proposal first"
            );
            for (name, value) in boundary.state.cache.snapshot().tensors() {
                bound = bound
                    .checked_add(
                        std::mem::size_of::<TensorLayout>()
                            + name.len()
                            + std::mem::size_of_val(value.shape()),
                    )
                    .context("MTP cache manifest descriptors overflow")?;
            }
            if let Some(cells) = &boundary.state.cells {
                for spec in &cells.0.schema.specs {
                    bound = bound
                        .checked_add(
                            std::mem::size_of::<TensorLayout>()
                                + spec.name.len()
                                + std::mem::size_of_val(spec.shape.as_slice()),
                        )
                        .context("MTP fixed-cell manifest descriptors overflow")?;
                }
            }
        }
        let descriptors = Some(reserve(memory, u64::try_from(bound)?)?);
        let graph = self.graph().portable_layout(head, limits, memory)?;
        let runtime = if let Self::Complete(boundary) = self {
            let state = &boundary.state;
            let owner = model.native_physical_owner()?;
            let physical = owner
                .0
                .try_borrow()
                .context("Native MTP export overlaps its executing driver")?;
            let mut cache = Vec::new();
            cache.try_reserve_exact(state.cache.snapshot().tensors().count())?;
            for (name, value) in state.cache.snapshot().tensors() {
                cache.push(TensorLayout {
                    name: name.into(),
                    dtype: ScalarType::from_loaded(value.dtype())?,
                    shape: value.shape().to_vec(),
                    bytes: u64::try_from(value.as_raw_bytes()?.len())?,
                });
            }
            cache.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            let fixed = state
                .cells
                .as_ref()
                .map(|cells| -> anyhow::Result<FixedLayout> {
                    let mut values = Vec::new();
                    values.try_reserve_exact(cells.0.values.len())?;
                    for (spec, value) in cells.0.schema.specs.iter().zip(&cells.0.values) {
                        values.push(TensorLayout {
                            name: spec.name.clone(),
                            dtype: ScalarType::from_loaded(spec.dtype)?,
                            shape: spec.shape.clone(),
                            bytes: u64::try_from(value.as_raw_bytes()?.len())?,
                        });
                    }
                    Ok(FixedLayout {
                        phase: phase(cells.0.phase),
                        values,
                    })
                })
                .transpose()?;
            let carry = state.carry.as_ref().map(|carry| CarryLayout {
                state: carry.state.len(),
                logits: carry.logits.len(),
                prediction: carry.prediction,
            });
            let alignment = match &state.alignment {
                MtpAlignment::Cold => AlignmentLayout::Cold,
                MtpAlignment::Aligned {
                    input_origin,
                    target,
                } => AlignmentLayout::Aligned {
                    input_origin: *input_origin,
                    history: target.history().values().len(),
                    target: target.state().portable_layout(limits, memory)?,
                },
            };
            Some(Box::new(RuntimeLayout {
                accepted_private: physical.private_scope == crate::MtpCacheScope::AcceptedPrefix,
                kernel_lifetime: physical.lifetime,
                cache_len: state.cache.snapshot().len(),
                cache,
                fixed,
                carry,
                alignment,
            }))
        } else {
            None
        };
        let layout = NativeMtpPortableLayout {
            version: 1,
            binding: model.portable_binding_identity()?,
            graph,
            runtime,
            descriptors,
        };
        anyhow::ensure!(
            layout.payload_bytes()? <= limits.max_bytes,
            "Native MTP complete portable payload exceeds max_bytes; shorten its prefix or increase explicit limits"
        );
        Ok(layout)
    }
    pub(crate) fn write_portable_payload(
        &self,
        layout: &NativeMtpPortableLayout,
        writer: &mut impl Write,
    ) -> anyhow::Result<u64> {
        anyhow::ensure!(
            layout.version == 1,
            "Native MTP portable version differs from the writer; regenerate its complete layout"
        );
        self.graph().write_portable_payload(&layout.graph, writer)?;
        match (self, &layout.runtime) {
            (Self::PrivateInitial(_), None) => {}
            (Self::Complete(boundary), Some(runtime)) => {
                let state = &boundary.state;
                anyhow::ensure!(
                    state.attempt.is_none()
                        && runtime.cache_len == state.cache.snapshot().len()
                        && runtime.cache.len() == state.cache.snapshot().tensors().count(),
                    "Native MTP portable layout differs from captured cache/proposal boundary"
                );
                for tensor in &runtime.cache {
                    let (_, value) = state
                        .cache
                        .snapshot()
                        .tensors()
                        .find(|(name, _)| *name == tensor.name)
                        .context("Native MTP portable cache layout names an absent tensor")?;
                    anyhow::ensure!(
                        ScalarType::from_loaded(value.dtype())? == tensor.dtype
                            && value.shape() == tensor.shape
                            && u64::try_from(value.as_raw_bytes()?.len())? == tensor.bytes,
                        "Native MTP portable cache layout differs from its exact captured tensor"
                    );
                    writer
                        .write_all(value.as_raw_bytes()?)
                        .context("write complete Native MTP owned head KV")?;
                }
                match (&state.cells, &runtime.fixed) {
                    (None, None) => {}
                    (Some(cells), Some(fixed)) => {
                        anyhow::ensure!(
                            fixed.phase == phase(cells.0.phase)
                                && fixed.values.len() == cells.0.values.len(),
                            "Native MTP fixed-cell layout differs from its captured phase/inventory"
                        );
                        for ((spec, value), tensor) in cells
                            .0
                            .schema
                            .specs
                            .iter()
                            .zip(&cells.0.values)
                            .zip(&fixed.values)
                        {
                            anyhow::ensure!(
                                spec.name == tensor.name
                                    && spec.shape == tensor.shape
                                    && ScalarType::from_loaded(spec.dtype)? == tensor.dtype,
                                "Native MTP fixed-cell layout differs from its actual canonical schema"
                            );
                            writer
                                .write_all(value.as_raw_bytes()?)
                                .context("write Native MTP complete fixed-cell value")?;
                        }
                    }
                    _ => anyhow::bail!(
                        "Native MTP fixed-cell portable inventory differs from its captured participant"
                    ),
                }
                match (&state.carry, &runtime.carry) {
                    (None, None) => {}
                    (Some(carry), Some(spec)) => {
                        anyhow::ensure!(
                            carry.state.len() == spec.state
                                && carry.logits.len() == spec.logits
                                && carry.prediction == spec.prediction,
                            "Native MTP portable carry differs from captured logits/state/selection"
                        );
                        for row in [&carry.state, &carry.logits] {
                            for value in row.as_slice() {
                                writer
                                    .write_all(&value.to_le_bytes())
                                    .context("write Native MTP immutable carry/logits")?;
                            }
                        }
                    }
                    _ => anyhow::bail!(
                        "Native MTP portable carry presence differs from captured state"
                    ),
                }
                match (&state.alignment, &runtime.alignment) {
                    (MtpAlignment::Cold, AlignmentLayout::Cold) => {}
                    (
                        MtpAlignment::Aligned {
                            input_origin,
                            target,
                        },
                        AlignmentLayout::Aligned {
                            input_origin: expected,
                            history,
                            target: spec,
                        },
                    ) => {
                        anyhow::ensure!(
                            input_origin == expected && target.history().values().len() == *history,
                            "Native MTP portable replay provenance differs from its actual global input origin/history"
                        );
                        for token in target.history().values() {
                            writer
                                .write_all(&token.to_le_bytes())
                                .context("write Native MTP replay anchor history")?;
                        }
                        target.state().write_portable_payload(spec, writer)?;
                    }
                    _ => anyhow::bail!(
                        "Native MTP portable replay alignment differs from its captured participant"
                    ),
                }
            }
            _ => anyhow::bail!(
                "Native MTP portable runtime inventory differs from captured initialization state"
            ),
        }
        layout.payload_bytes()
    }
}
fn validate_runtime(
    physical: &NativeMtpPhysical,
    runtime: &RuntimeLayout,
    limits: NativeStateFileLimits,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        physical.phase == NativeMtpPhase::Quiescent,
        "Native MTP portable preflight overlaps a prepared proposal; commit or abort its cancellation owner first"
    );
    anyhow::ensure!(
        runtime.accepted_private
            == (physical.private_scope == crate::MtpCacheScope::AcceptedPrefix)
            && runtime.kernel_lifetime == physical.lifetime,
        "Native MTP portable private/kernel lifetime differs from its loaded metadata; restore the original participant without rewriting omitted lifetime semantics"
    );
    anyhow::ensure!(
        runtime.cache_len <= limits.max_tokens,
        "Native MTP portable cache exceeds max_tokens"
    );
    physical.inner.with_native_decode_ref(|session| {
        let expected=if runtime.cache_len==0 {0}else{session.cache_inputs().count()};
        anyhow::ensure!(runtime.cache.len()==expected&&runtime.cache.windows(2).all(|pair|pair[0].name<pair[1].name),
            "Native MTP portable cache inventory omits, duplicates or adds a loaded tensor");
        for tensor in &runtime.cache {
            tensor.validate()?;
            let (_,dtype,shape,axis)=session.cache_inputs().find(|(name,_,_,_)|*name==tensor.name).context("Native MTP portable cache names an undeclared loaded input")?;
            anyhow::ensure!(tensor.dtype()==dtype&&tensor.shape.len()==shape.len(),"Native MTP portable cache dtype/rank differs from its actual loaded input");
            for (index,(&actual,&declared)) in tensor.shape.iter().zip(shape).enumerate(){
                let expected=if index==axis {i64::try_from(runtime.cache_len).with_context(||format!("Native MTP portable cache cursor {} for '{}' exceeds int64 tensor geometry; restore a bounded prefix",runtime.cache_len,tensor.name))?}else if declared>=0 {declared}else if index==0 {session.batch_size()}else{anyhow::bail!("Native MTP cache non-sequence axis {index} lacks an explicit resolved geometry; do not guess it during import")};
                anyhow::ensure!(actual==expected,"Native MTP portable cache '{}' axis {index} differs from the declared actual binding",tensor.name);
            }
        }
        if let Some(carry)=&runtime.carry {anyhow::ensure!(carry.state==session.signature().hidden_size.checked_mul(session.hc_mult()).context("Native MTP carry geometry overflows")?&&carry.logits==physical.inner.native_vocab_size()&&usize::try_from(carry.prediction)?<carry.logits,
            "Native MTP portable carry/logits/selection differs from loaded head geometry");}
        Ok(())
    })?;
    match (&physical.cells, &runtime.fixed) {
        (None, None) => {}
        (Some(cells), Some(fixed)) => {
            anyhow::ensure!(
                fixed.values.len() == cells.schema.specs.len(),
                "Native MTP portable fixed-cell inventory differs from its loaded participant"
            );
            let has_conditioning = cells
                .schema
                .specs
                .iter()
                .any(|spec| matches!(spec.role, fixed_cells::CellRole::Conditioning(_)));
            anyhow::ensure!(
                has_conditioning == (fixed.phase != Phase::Absent),
                "Native MTP portable conditioning phase names an absent or missing typed owner"
            );
            for (spec, tensor) in cells.schema.specs.iter().zip(&fixed.values) {
                tensor.validate()?;
                anyhow::ensure!(
                    tensor.name == spec.name
                        && tensor.dtype == ScalarType::from_loaded(spec.dtype)?
                        && tensor.shape == spec.shape,
                    "Native MTP portable fixed-cell '{}' schema differs from loaded canonical state",
                    tensor.name
                );
            }
        }
        _ => anyhow::bail!(
            "Native MTP portable fixed-cell inventory adds or removes a loaded participant"
        ),
    }
    match &runtime.alignment {
        AlignmentLayout::Cold => anyhow::ensure!(
            runtime.cache_len == 0
                && runtime.carry.is_none()
                && runtime
                    .fixed
                    .as_ref()
                    .is_none_or(|fixed| fixed.phase != Phase::Aligned),
            "Native MTP cold portable checkpoint has advanced private state; restore its complete replay anchor"
        ),
        AlignmentLayout::Aligned {
            input_origin,
            history,
            target,
        } => {
            anyhow::ensure!(
                *input_origin <= *history
                    && *history <= limits.max_tokens
                    && target.materialized_tokens() == *history,
                "Native MTP portable global origin/history/target anchor cursors disagree"
            );
            let steps = history - input_origin;
            if let Some(fixed) = &runtime.fixed {
                let expected = if runtime.accepted_private && steps > 0 {
                    Phase::Aligned
                } else {
                    Phase::Cold
                };
                anyhow::ensure!(
                    fixed.phase == Phase::Absent || fixed.phase == expected,
                    "Native MTP portable conditioning phase disagrees with its retained accepted-input provenance; restore the complete original phase instead of reseeding an advanced owner"
                );
            }
            physical.inner.with_native_decode_ref(|session|{
                let grows=session.mode()==onnx_genai_ort::MtpDraftKvMode::GrowCache;
                let expected=if runtime.accepted_private&&grows {steps}else{0};
                anyhow::ensure!(runtime.cache_len==expected&&runtime.carry.is_some()==(runtime.accepted_private&&steps>0),"Native MTP private KV/carry cursor differs from its declared strategy and actual global input provenance");
                Ok(())
            })?;
        }
    }
    Ok(())
}
pub(crate) fn validate<'a>(
    model: &'a crate::engine::MtpModel,
    target: &'a NativeDecodeSession,
    layout: NativeMtpPortableLayout,
    limits: NativeStateFileLimits,
    memory: &dyn MemoryGovernor,
) -> anyhow::Result<ValidatedNativeMtpPortableLayout<'a>> {
    limits.validate()?;
    model.native_target_contract()?.validate(target)?;
    anyhow::ensure!(
        layout.version == 1
            && layout.binding == model.portable_binding_identity()?
            && layout.payload_bytes()? <= limits.max_bytes,
        "Native MTP portable version, loaded graph/projection/state-binding identity or payload differs from its complete bounded contract; restore the original loaded package"
    );
    let owner = model.native_physical_owner()?;
    {
        let physical = owner.0.try_borrow().context(
            "Native MTP portable preflight overlaps an executing driver; finish or abort it first",
        )?;
        anyhow::ensure!(
            physical.phase == NativeMtpPhase::Quiescent,
            "Native MTP portable preflight overlaps a prepared proposal; commit or abort its cancellation owner first"
        );
        anyhow::ensure!(
            physical.cache.scope().host_authority_id()
                == memory.authority_id(onnx_runtime_memory_api::Tier::Host),
            "Native MTP portable preflight uses another Host authority; validate through the receiving Engine scope before reading any payload"
        );
    }
    // Bind funding before the canonical/parsed layout backing so every
    // preflight failure drops names/shapes before refunding their admission.
    let descriptors = layout.descriptors;
    let NativeMtpPortableLayout {
        version,
        binding,
        graph,
        runtime,
        ..
    } = layout;
    let graph = model
        .native_graph()?
        .validate_portable_layout(graph, limits, memory)?
        .into_layout();
    let runtime = if let Some(mut runtime) = runtime {
        {
            let physical = owner
                .0
                .try_borrow()
                .context("Native MTP portable preflight overlaps an executing driver")?;
            validate_runtime(&physical, &runtime, limits)?;
        }
        runtime.alignment = match runtime.alignment {
            AlignmentLayout::Cold => AlignmentLayout::Cold,
            AlignmentLayout::Aligned {
                input_origin,
                history,
                target: anchor,
            } => AlignmentLayout::Aligned {
                input_origin,
                history,
                target: target
                    .validate_portable_layout(anchor, limits, memory)?
                    .into_layout(),
            },
        };
        Some(runtime)
    } else {
        None
    };
    Ok(ValidatedNativeMtpPortableLayout {
        owner,
        target,
        layout: NativeMtpPortableLayout {
            version,
            binding,
            graph,
            runtime,
            descriptors,
        },
        limits,
    })
}
pub(super) struct ImportedAnchor {
    state: crate::native_decode::NativePastSnapshot,
    origin: Arc<()>,
    identity: Option<[u8; 32]>,
}
impl ImportedAnchor {
    pub(super) fn into_state(
        self,
        target: &NativeDecodeSession,
    ) -> anyhow::Result<crate::native_decode::NativePastSnapshot> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.origin, target.physical_output_origin())
                && self.identity == target.state_identity,
            "Native MTP imported anchor belongs to another actual target; validate its full participant before reading"
        );
        Ok(self.state)
    }
}
fn read_f32(
    reader: &mut impl Read,
    scope: &crate::ProcessorAllocationScope,
    count: usize,
    publication: crate::native_file_publication::NativeFileReadLease,
) -> anyhow::Result<crate::native_file_publication::NativeFilePayload<crate::ProcessorArray<f32>>> {
    let mut values = crate::native_file_publication::NativeFilePayload::new(
        scope.allocate::<f32>(count, crate::ProcessorAllocationRole::SemanticState)?,
        Some(publication),
    );
    for value in values.as_mut_slice() {
        let mut bytes = [0; 4];
        reader
            .read_exact(&mut bytes)
            .context("read complete Native MTP scalar payload; restore an untruncated frame")?;
        *value = f32::from_le_bytes(bytes);
    }
    Ok(values)
}
pub(crate) fn read(
    model: &crate::engine::MtpModel,
    target: &NativeDecodeSession,
    proof: ValidatedNativeMtpPortableLayout<'_>,
    reader: &mut impl Read,
    memory: &dyn MemoryGovernor,
    raw: Arc<MemoryLease>,
    publication: crate::native_file_publication::NativeFileReadLease,
) -> anyhow::Result<state::NativeMtpState> {
    // Bind funding and staged proof in this order. On an early
    // foreign-proof failure, parsed layout backing dies before raw admission.
    let metadata_funding = raw;
    let staged_proof = proof;
    anyhow::ensure!(
        std::ptr::eq(target, staged_proof.target),
        "Native MTP target-anchor proof belongs to another actual decoder; validate the receiving complete frame before reading"
    );
    let actual = model.native_physical_owner()?;
    anyhow::ensure!(
        Rc::ptr_eq(&staged_proof.owner.0, &actual.0),
        "Native MTP read proof belongs to another physical runner; reject before payload reads"
    );
    // Repeat complete typed preflight under the current receiving owner. No
    // RefCell guard is held across target validation, decoding or graph reads.
    let proof = validate(
        model,
        target,
        staged_proof.layout,
        staged_proof.limits,
        memory,
    )?;
    let _descriptors = proof.layout.descriptors;
    let NativeMtpPortableLayout { graph, runtime, .. } = proof.layout;
    let graph_proof =
        model
            .native_graph()?
            .validate_portable_layout(graph, proof.limits, memory)?;
    let Some(runtime) = runtime else {
        return Ok(state::NativeMtpState::private_initial(
            model.native_graph()?.read_portable_payload(
                graph_proof,
                reader,
                memory,
                metadata_funding,
                publication,
            )?,
        ));
    };
    let owner = proof.owner;
    let physical = owner
        .0
        .try_borrow()
        .context("Native MTP portable read overlaps an executing driver")?;
    let scope = physical.cache.scope().clone();
    publication.verify_scope(&scope)?;
    anyhow::ensure!(
        scope.host_authority_id() == memory.authority_id(onnx_runtime_memory_api::Tier::Host),
        "Native MTP portable payload uses another Host authority; import through its owning Engine scope"
    );
    let RuntimeLayout {
        cache_len,
        cache,
        fixed,
        carry,
        alignment,
        ..
    } = *runtime;
    let is_cold = matches!(&alignment, AlignmentLayout::Cold);
    let (anchor_fields, anchor_proof) = match alignment {
        AlignmentLayout::Cold => (None, None),
        AlignmentLayout::Aligned {
            input_origin,
            history,
            target: layout,
        } => (
            Some((input_origin, history)),
            Some(target.validate_portable_layout(layout, proof.limits, memory)?),
        ),
    };
    // All graph, KV, cell, carry and target layouts have now been validated.
    let graph = model.native_graph()?.read_portable_payload(
        graph_proof,
        reader,
        memory,
        Arc::clone(&metadata_funding),
        publication.clone(),
    )?;
    let mut tensors = std::collections::HashMap::new();
    tensors.try_reserve(cache.len())?;
    for tensor in &cache {
        let value = WorkflowStateValue::read_ort_host_with_publication(
            reader,
            &tensor.shape,
            tensor.dtype(),
            &scope,
            Some(publication.clone()),
        )?;
        // The formal MtpDecodeSession::import_past interface requires Arc<Value>
        // to share immutable snapshots. This does not make Value thread-safe.
        #[expect(
            clippy::arc_with_non_send_sync,
            reason = "formal MTP snapshot import shares Arc<Value>; Value intentionally remains !Send and !Sync"
        )]
        let value = Arc::new(value);
        tensors.insert(tensor.name.clone(), value);
    }
    let snapshot = physical
        .inner
        .with_native_decode_ref(|session| Ok(session.import_past(cache_len, tensors)?))?;
    let cache = physical.cache.imported(snapshot)?;
    let cells = match (physical.cells.as_ref(), fixed) {
        (None, None) => None,
        (Some(cells), Some(fixed)) => {
            let mut values = Vec::new();
            values.try_reserve_exact(fixed.values.len())?;
            for tensor in &fixed.values {
                values.push(WorkflowStateValue::read_host_with_publication(
                    reader,
                    &tensor.shape,
                    tensor.dtype(),
                    &scope,
                    publication.clone(),
                )?);
            }
            let phase = match fixed.phase {
                Phase::Absent => fixed_cells::ConditioningPhase::Absent,
                Phase::Cold => fixed_cells::ConditioningPhase::Cold,
                Phase::Aligned => fixed_cells::ConditioningPhase::Aligned,
            };
            Some(fixed_cells::own_state(phase, cells.schema.clone(), values)?)
        }
        _ => anyhow::bail!("validated Native MTP fixed-cell inventory changed during read"),
    };
    // Full numeric indexed controls are validated by own_state above. A cold
    // claim must also retain the actual loaded cold buffer/cursor bytes; shape
    // checks alone cannot prove the declared no-forward boundary.
    if is_cold && let (Some(owner), Some(saved)) = (physical.cells.as_ref(), cells.as_ref()) {
        owner.validate_cold(saved)?;
    }
    let carry = if let Some(spec) = carry {
        let state = read_f32(reader, &scope, spec.state, publication.clone())?;
        let logits = read_f32(reader, &scope, spec.logits, publication.clone())?;
        anyhow::ensure!(
            crate::speculative::argmax(logits.as_slice())
                == Some(usize::try_from(spec.prediction)?),
            "Native MTP imported prediction differs from its actual immutable logits; reject the complete frame"
        );
        Some(Rc::new(managed_forward::ManagedMtpCarry {
            state,
            logits,
            prediction: spec.prediction,
        }))
    } else {
        None
    };
    drop(physical);
    let alignment = match (anchor_fields, anchor_proof) {
        (None, None) => MtpAlignment::Cold,
        (Some((input_origin, count)), Some(anchor_proof)) => {
            let history = target_anchor::FrozenMtpHistory::read_imported(
                reader,
                target.semantic_payload_scope()?,
                count,
                publication.clone(),
            )?;
            let state = target.read_portable_payload(
                anchor_proof,
                reader,
                memory,
                Arc::clone(&metadata_funding),
                publication.clone(),
            )?;
            MtpAlignment::Aligned {
                input_origin,
                target: target_anchor::MtpTargetAnchor::imported(
                    target,
                    ImportedAnchor {
                        state,
                        origin: Arc::clone(target.physical_output_origin()),
                        identity: target.state_identity,
                    },
                    history,
                )?,
            }
        }
        _ => {
            anyhow::bail!("Native MTP imported replay proof lost its canonical anchor participant")
        }
    };
    let state = NativeMtpUndo {
        graph,
        cache,
        cells,
        carry,
        alignment,
        attempt: None,
    };
    owner
        .0
        .try_borrow()
        .context("Native MTP read validation overlaps an executing driver")?
        .validate_boundary(&state)?;
    Ok(state::NativeMtpState::Complete(Rc::new(state::Boundary {
        state,
    })))
}

#[cfg(test)]
mod dtype_admission_tests {
    use super::ScalarType;
    #[test]
    fn unsupported_canonical_dtype_cannot_enter_portable_scalar_layout() {
        for dtype in [
            onnx_runtime_ir::DataType::String,
            onnx_runtime_ir::DataType::Float64,
            onnx_runtime_ir::DataType::Uint4,
        ] {
            let error = ScalarType::from_loaded(dtype)
                .err()
                .expect("unsupported portable scalar");
            let text = error.to_string();
            assert!(
                text.contains("Native MTP portable scalar type")
                    && text.contains(&format!("{dtype:?}"))
                    && text.contains("convert"),
                "{text}"
            );
        }
    }
}
