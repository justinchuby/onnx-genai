//! Complete EAGLE payload inside the owning Engine's single portable frame.
use super::*;
use crate::native_decode::NativeStateFileLimits;
use crate::pipeline::NativeGraphPortableLayout;
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CacheDtype {
    Float32,
    Float16,
    Bfloat16,
}
impl CacheDtype {
    fn from_loaded(dtype: onnx_genai_ort::DataType) -> anyhow::Result<Self> {
        Ok(match dtype {
            onnx_genai_ort::DataType::Float32 => Self::Float32,
            onnx_genai_ort::DataType::Float16 => Self::Float16,
            onnx_genai_ort::DataType::BFloat16 => Self::Bfloat16,
            other => anyhow::bail!(
                "Native EAGLE cache dtype {other:?} has no admitted portable CPU codec; export a supported floating cache"
            ),
        })
    }
    fn loaded(&self) -> onnx_genai_ort::DataType {
        match self {
            Self::Float32 => onnx_genai_ort::DataType::Float32,
            Self::Float16 => onnx_genai_ort::DataType::Float16,
            Self::Bfloat16 => onnx_genai_ort::DataType::BFloat16,
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheTensorLayout {
    name: String,
    dtype: CacheDtype,
    shape: Vec<usize>,
    bytes: u64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativeEaglePortableLayout {
    artifact: [u8; 32],
    graph: NativeGraphPortableLayout,
    history: usize,
    anchor: usize,
    cache_len: usize,
    cache: Vec<CacheTensorLayout>,
    fused: Option<usize>,
    recycled: Option<usize>,
    logits: Option<usize>,
    #[serde(skip)]
    descriptor_lease: Option<MemoryLease>,
}
pub(crate) struct ValidatedNativeEaglePortableLayout {
    origin: Arc<()>,
    layout: NativeEaglePortableLayout,
    limits: NativeStateFileLimits,
}
fn add(a: u64, b: u64) -> anyhow::Result<u64> {
    a.checked_add(b).context(
        "Native EAGLE complete portable payload size overflows; reduce its retained prefix",
    )
}
fn scalar_bytes(count: usize) -> anyhow::Result<u64> {
    u64::try_from(count)?
        .checked_mul(4)
        .context("Native EAGLE portable scalar count overflows; reduce its retained prefix")
}
fn reserve(memory: &dyn MemoryGovernor, bytes: u64) -> anyhow::Result<MemoryLease> {
    memory.reserve(onnx_runtime_memory_api::Tier::Host,bytes,crate::engine::Holder::NativeSessionSnapshot.role(),crate::engine::Holder::NativeSessionSnapshot.id()).context("admit Native EAGLE portable metadata before allocation; release Host headroom or reduce explicit frame limits")
}
impl NativeEaglePortableLayout {
    pub(crate) fn materialized_tokens(&self) -> usize {
        self.history
    }
    pub(crate) fn payload_bytes(&self) -> anyhow::Result<u64> {
        let mut bytes = self.graph.payload_bytes()?;
        for entry in &self.cache {
            bytes = add(bytes, entry.bytes)?;
        }
        for count in [
            self.history,
            self.anchor,
            self.fused.unwrap_or(0),
            self.recycled.unwrap_or(0),
            self.logits.unwrap_or(0),
        ] {
            bytes = add(bytes, scalar_bytes(count)?)?;
        }
        Ok(bytes)
    }
}
impl NativeEagleState {
    pub(crate) fn portable_layout(
        &self,
        model: &NativeEagleExecutor,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativeEaglePortableLayout> {
        limits.validate()?;
        let physical = model.lock()?;
        physical.validate(self)?;
        check_authority(&physical, memory)?;
        let artifact=physical.artifact.context("Native EAGLE portable export requires fixed-at-load graph/embedding/token-map/feature identity; reload with native_state_files=Required")?;
        let count = self.0.cache.tensors().count();
        let mut descriptor = std::mem::size_of::<NativeEaglePortableLayout>()
            .checked_add(
                count
                    .checked_mul(std::mem::size_of::<CacheTensorLayout>())
                    .context("Native EAGLE cache layout slots overflow")?,
            )
            .context("Native EAGLE layout metadata size overflows")?;
        for (name, value) in self.0.cache.tensors() {
            descriptor = descriptor
                .checked_add(name.len())
                .and_then(|n| n.checked_add(value.shape().len() * std::mem::size_of::<usize>()))
                .context("Native EAGLE cache name/shape metadata overflows")?;
        }
        anyhow::ensure!(
            u64::try_from(descriptor)? <= limits.max_manifest_bytes,
            "Native EAGLE metadata exceeds max_manifest_bytes {}; raise the explicit bound or reduce its cache",
            limits.max_manifest_bytes
        );
        let metadata = reserve(memory, u64::try_from(descriptor)?)?;
        let mut cache = Vec::new();
        cache
            .try_reserve_exact(count)
            .context("reserve admitted Native EAGLE cache layout slots")?;
        for (name, value) in self.0.cache.tensors() {
            let mut shape = Vec::new();
            shape
                .try_reserve_exact(value.shape().len())
                .context("reserve admitted Native EAGLE cache dimensions")?;
            for &dim in value.shape() {
                shape.push(usize::try_from(dim).context("Native EAGLE materialized cache has a negative dimension; restore a complete valid capsule")?);
            }
            cache.push(CacheTensorLayout {
                name: name.into(),
                dtype: CacheDtype::from_loaded(value.dtype())?,
                shape,
                bytes: u64::try_from(value.as_raw_bytes()?.len())?,
            });
        }
        cache.sort_by(|a, b| a.name.cmp(&b.name));
        let layout = NativeEaglePortableLayout {
            artifact,
            graph: self
                .0
                .graph
                .portable_layout(&physical.head, limits, memory)?,
            history: self.0.history.len(),
            anchor: self.0.anchor.len(),
            cache_len: self.0.cache.len(),
            cache,
            fused: self.0.fused.as_ref().map(|x| x.len()),
            recycled: self.0.recycled.as_ref().map(|x| x.len()),
            logits: self.0.logits.as_ref().map(|x| x.len()),
            descriptor_lease: Some(metadata),
        };
        validate_header(&physical, &layout, limits)?;
        Ok(layout)
    }
    pub(crate) fn write_portable_payload(
        &self,
        layout: &NativeEaglePortableLayout,
        writer: &mut impl Write,
    ) -> anyhow::Result<u64> {
        anyhow::ensure!(
            self.0.artifact == Some(layout.artifact)
                && self.0.history.len() == layout.history
                && self.0.anchor.len() == layout.anchor
                && self.0.cache.len() == layout.cache_len
                && self.0.fused.as_ref().map(|x| x.len()) == layout.fused
                && self.0.recycled.as_ref().map(|x| x.len()) == layout.recycled
                && self.0.logits.as_ref().map(|x| x.len()) == layout.logits
                && self.0.cache.tensors().count() == layout.cache.len(),
            "Native EAGLE portable layout differs from its captured complete boundary; regenerate the layout from this exact capsule"
        );
        for entry in &layout.cache {
            let value = self.0.cache.tensor(&entry.name).with_context(|| {
                format!(
                    "Native EAGLE captured cache omits '{}'; capture an intact boundary",
                    entry.name
                )
            })?;
            anyhow::ensure!(
                value.dtype() == entry.dtype.loaded()
                    && value.shape().len() == entry.shape.len()
                    && value
                        .shape()
                        .iter()
                        .zip(&entry.shape)
                        .all(|(&actual, &expected)| usize::try_from(actual).ok() == Some(expected))
                    && u64::try_from(value.as_raw_bytes()?.len())? == entry.bytes,
                "Native EAGLE cache '{}' layout differs from its captured dtype/shape/bytes; regenerate the complete layout",
                entry.name
            );
        }
        self.0.graph.write_portable_payload(&layout.graph, writer)?;
        for entry in &layout.cache {
            writer
                .write_all(
                    self.0
                        .cache
                        .tensor(&entry.name)
                        .context("validated Native EAGLE cache tensor disappeared")?
                        .as_raw_bytes()?,
                )
                .with_context(|| format!("write complete Native EAGLE cache '{}'", entry.name))?;
        }
        for tokens in [&self.0.history, &self.0.anchor] {
            for &token in tokens.as_slice() {
                writer
                    .write_all(&token.to_le_bytes())
                    .context("write Native EAGLE materialized history/anchor tokens")?;
            }
        }
        for row in [&self.0.fused, &self.0.recycled, &self.0.logits]
            .into_iter()
            .flatten()
        {
            for value in row.as_slice() {
                writer
                    .write_all(&value.to_le_bytes())
                    .context("write Native EAGLE fused/recycled/logit values")?;
            }
        }
        layout.payload_bytes()
    }
}
fn check_authority(physical: &EaglePhysical, memory: &dyn MemoryGovernor) -> anyhow::Result<()> {
    let actual = physical.scope.host_authority_id();
    let supplied = memory.authority_id(onnx_runtime_memory_api::Tier::Host);
    anyhow::ensure!(
        actual == supplied,
        "Native EAGLE portable metadata authority {supplied:?} differs from its actual Host owner {actual:?}; use the owning Engine allocation domain"
    );
    Ok(())
}
fn validate_header(
    physical: &EaglePhysical,
    layout: &NativeEaglePortableLayout,
    limits: NativeStateFileLimits,
) -> anyhow::Result<()> {
    limits.validate()?;
    anyhow::ensure!(
        physical.artifact == Some(layout.artifact),
        "Native EAGLE graph/embedding/token-map/feature/KV-mode identity differs from the loaded model; restore its original complete package"
    );
    anyhow::ensure!(
        layout.anchor <= layout.history
            && layout.history <= limits.max_tokens
            && layout.payload_bytes()? <= limits.max_bytes,
        "Native EAGLE portable anchor/history/payload exceeds its complete bounded contract; restore an intact smaller frame"
    );
    let active = layout.anchor != 0;
    let steps = layout.history - layout.anchor;
    let signature = physical.session.signature();
    let expected_cache = match physical.session.mode() {
        onnx_genai_ort::Eagle3DraftKvMode::GrowCache => steps,
        onnx_genai_ort::Eagle3DraftKvMode::HiddenThreaded => 0,
    };
    anyhow::ensure!(
        (active || layout.history == 0)
            && layout.cache_len == expected_cache
            && layout.fused == active.then_some(signature.fused_hidden_size)
            && layout.recycled == active.then_some(signature.hidden_size)
            && layout.logits == (steps != 0).then_some(signature.draft_vocab_size),
        "Native EAGLE portable cache/anchor/fused/recycled/logit counters differ from its actual head; restore the intact complete capsule"
    );
    let count = physical.session.cache_inputs().count();
    let expected_count = if layout.cache_len == 0 { 0 } else { count };
    anyhow::ensure!(
        layout.cache.len() == expected_count
            && layout
                .cache
                .windows(2)
                .all(|pair| pair[0].name < pair[1].name),
        "Native EAGLE portable cache inventory omits, duplicates or adds a declared tensor; restore the original complete cache"
    );
    for entry in &layout.cache {
        let (_,dtype,shape,axis)=physical.session.cache_inputs().find(|(name,_,_,_)|*name==entry.name).with_context(||format!("Native EAGLE portable cache '{}' is not a declared head input; use the original model",entry.name))?;
        anyhow::ensure!(
            entry.dtype.loaded() == dtype && entry.shape.len() == shape.len(),
            "Native EAGLE cache '{}' dtype/rank differs from its actual loaded input; restore an intact matching frame",
            entry.name
        );
        for (index, (&actual, &declared)) in entry.shape.iter().zip(shape).enumerate() {
            let expected = if index == axis {
                layout.cache_len
            } else if index == 0 {
                usize::try_from(physical.session.batch_size()).context(
                    "Native EAGLE loaded batch dimension is invalid; reload the actual head",
                )?
            } else {
                usize::try_from(declared).with_context(||format!("Native EAGLE cache '{}' has unresolved non-sequence dimension {index}; export its actual static geometry",entry.name))?
            };
            anyhow::ensure!(
                actual == expected,
                "Native EAGLE cache '{}' dimension {index} is {actual}, expected {expected}; restore its original cache layout",
                entry.name
            );
        }
        let elements = entry.shape.iter().try_fold(1u64, |n, &d| {
            n.checked_mul(d as u64)
                .context("Native EAGLE cache element count overflows")
        })?;
        anyhow::ensure!(
            elements.checked_mul(dtype.size_of() as u64) == Some(entry.bytes),
            "Native EAGLE cache '{}' byte count differs from its declared shape/dtype; restore an intact frame",
            entry.name
        );
    }
    Ok(())
}
impl NativeEagleExecutor {
    pub(crate) fn validate_portable_layout(
        &self,
        layout: NativeEaglePortableLayout,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<ValidatedNativeEaglePortableLayout> {
        let physical = self.lock()?;
        check_authority(&physical, memory)?;
        validate_header(&physical, &layout, limits)?;
        let NativeEaglePortableLayout {
            artifact,
            graph,
            history,
            anchor,
            cache_len,
            cache,
            fused,
            recycled,
            logits,
            descriptor_lease,
        } = layout;
        let graph = physical
            .head
            .validate_portable_layout(graph, limits, memory)?
            .into_layout();
        Ok(ValidatedNativeEaglePortableLayout {
            origin: physical.origin.clone(),
            layout: NativeEaglePortableLayout {
                artifact,
                graph,
                history,
                anchor,
                cache_len,
                cache,
                fused,
                recycled,
                logits,
                descriptor_lease,
            },
            limits,
        })
    }
    pub(crate) fn read_portable_payload(
        &self,
        validated: ValidatedNativeEaglePortableLayout,
        reader: &mut impl Read,
        memory: &dyn MemoryGovernor,
        raw_metadata: Arc<MemoryLease>,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<NativeEagleState> {
        let physical = self.lock()?;
        anyhow::ensure!(
            Arc::ptr_eq(&validated.origin, &physical.origin),
            "Native EAGLE portable proof belongs to another actual provider; validate against this loaded model before reading payload"
        );
        check_authority(&physical, memory)?;
        publication.verify_scope(&physical.scope)?;
        validate_header(&physical, &validated.layout, validated.limits)?;
        let NativeEaglePortableLayout {
            artifact,
            graph,
            history,
            anchor,
            cache_len,
            cache,
            fused,
            recycled,
            logits,
            descriptor_lease,
        } = validated.layout;
        let mut inventory = EagleReadInventory {
            cache,
            metadata: Rc::new(EaglePortableMetadata {
                _generated: descriptor_lease,
                _raw: raw_metadata.clone(),
            }),
        };
        let proof = physical
            .head
            .validate_portable_layout(graph, validated.limits, memory)?;
        // All buffers are actual owning-scope allocations, never estimated or
        // paid from a standalone substitute governor. Nothing live is written.
        let descriptors = physical.scope.reserve_external(
            physical.boundary_descriptors,
            ProcessorAllocationRole::SemanticState,
        )?;
        let map_grant = physical.scope.reserve_external(
            physical.cache_descriptors,
            ProcessorAllocationRole::SemanticState,
        )?;
        let mut history_values = crate::processor_memory::PendingProcessorArray::new(
            physical
                .scope
                .allocate::<TokenId>(history, ProcessorAllocationRole::SemanticState)?,
        );
        let mut anchor_values = crate::processor_memory::PendingProcessorArray::new(
            physical
                .scope
                .allocate::<TokenId>(anchor, ProcessorAllocationRole::SemanticState)?,
        );
        let mut fused_values = fused
            .map(|n| {
                physical
                    .scope
                    .allocate::<f32>(n, ProcessorAllocationRole::SemanticState)
                    .map(crate::processor_memory::PendingProcessorArray::new)
            })
            .transpose()?;
        let mut recycled_values = recycled
            .map(|n| {
                physical
                    .scope
                    .allocate::<f32>(n, ProcessorAllocationRole::SemanticState)
                    .map(crate::processor_memory::PendingProcessorArray::new)
            })
            .transpose()?;
        let mut logits_values = logits
            .map(|n| {
                physical
                    .scope
                    .allocate::<f32>(n, ProcessorAllocationRole::SemanticState)
                    .map(crate::processor_memory::PendingProcessorArray::new)
            })
            .transpose()?;
        let graph = physical.head.read_portable_payload(
            proof,
            reader,
            memory,
            raw_metadata.clone(),
            publication.clone(),
        )?;
        let staging_bytes = inventory
            .cache
            .len()
            .checked_mul(std::mem::size_of::<(String, onnx_genai_ort::Value)>())
            .context(
                "Native EAGLE import staging slots overflow; restore a smaller cache inventory",
            )?;
        let _staging = physical.scope.reserve_external(
            u64::try_from(staging_bytes)?,
            ProcessorAllocationRole::Scratch,
        )?;
        let mut tensors = Vec::new();
        tensors
            .try_reserve_exact(inventory.cache.len())
            .context("reserve pre-admitted Native EAGLE imported cache slots")?;
        for entry in &mut inventory.cache {
            let value = physical
                .head
                .read_owned_host_tensor(
                    entry.dtype.loaded(),
                    std::mem::take(&mut entry.shape),
                    reader,
                    publication.clone(),
                )
                .with_context(|| {
                    format!(
                        "read complete Native EAGLE cache '{}' without truncation",
                        entry.name
                    )
                })?;
            tensors.push((std::mem::take(&mut entry.name), value));
        }
        let snapshot = physical.session.import_past_snapshot(cache_len, tensors)?;
        // The cache envelope immediately owns its original metadata grant.
        let owner = EagleRc::new(
            map_grant,
            EagleCacheMapOwner {
                backing: snapshot.clone(),
                _portable_metadata: Some(inventory.metadata.clone()),
            },
        )?;
        let cache = OwnedEagleCache { snapshot, owner };
        let mut scalar = [0u8; 4];
        for values in [&mut history_values, &mut anchor_values] {
            for token in values.as_mut_slice() {
                reader.read_exact(&mut scalar).context("read Native EAGLE history/anchor token payload; restore an intact complete frame")?;
                *token = TokenId::from_le_bytes(scalar);
            }
        }
        for values in [&mut fused_values, &mut recycled_values, &mut logits_values]
            .into_iter()
            .flatten()
        {
            for value in values.as_mut_slice() {
                reader.read_exact(&mut scalar).context("read Native EAGLE fused/recycled/logit payload; restore an intact complete frame")?;
                *value = f32::from_le_bytes(scalar);
            }
        }
        anyhow::ensure!(
            history_values
                .as_slice()
                .starts_with(anchor_values.as_slice()),
            "Native EAGLE imported anchor is not a prefix of its actual materialized history; restore the matching complete target/proposer frame"
        );
        let state = NativeEagleState(EagleRc::new(
            descriptors,
            EagleBoundary {
                origin: physical.origin.clone(),
                artifact: Some(artifact),
                graph,
                cache,
                history: TokenIds::from_read_array(
                    history_values.publish(),
                    publication.clone(),
                    &physical.scope,
                )?,
                anchor: TokenIds::from_read_array(
                    anchor_values.publish(),
                    publication.clone(),
                    &physical.scope,
                )?,
                fused: fused_values
                    .map(|x| {
                        crate::native_file_publication::NativeFileShared::imported(
                            x.publish(),
                            publication.clone(),
                            &physical.scope,
                        )
                    })
                    .transpose()?,
                recycled: recycled_values
                    .map(|x| {
                        crate::native_file_publication::NativeFileShared::imported(
                            x.publish(),
                            publication.clone(),
                            &physical.scope,
                        )
                    })
                    .transpose()?,
                logits: logits_values
                    .map(|x| {
                        crate::native_file_publication::NativeFileShared::imported(
                            x.publish(),
                            publication.clone(),
                            &physical.scope,
                        )
                    })
                    .transpose()?,
                _portable_metadata: Some(inventory.metadata.clone()),
            },
        )?);
        physical.validate(&state)?;
        Ok(state)
    }
}
pub(super) struct EaglePortableMetadata {
    _generated: Option<MemoryLease>,
    _raw: Arc<MemoryLease>,
}

// All early read failures release inventory backing before its original grant.
struct EagleReadInventory {
    cache: Vec<CacheTensorLayout>,
    metadata: Rc<EaglePortableMetadata>,
}
